"""Query capture and POST /feedback through the real app (specs/rag-feedback-loop AC 1, 4, 5)."""

import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import deps
from src.api.main import create_app
from src.config.settings import get_settings
from src.rag.vectorstore import VectorStoreBackend
from src.utils import feedback_store
from src.utils.feedback_store import (
    OUTCOME_ANSWERED,
    OUTCOME_ERROR,
    OUTCOME_NO_SOURCE,
    get_feedback_store,
)
from src.utils.metrics import get_metrics_collector

QUESTION = "what is alpha"
WAIT = 5.0
PROVENANCE = {"model_name": "hkunlp/instructor-large", "type": "instructor", "embedding_strategy": "standard"}


def make_app():
    app = create_app()

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    app.router.lifespan_context = noop_lifespan
    return app


def documents(texts):
    return [Document(page_content=t * 3, metadata={"id": t, "source": f"{t}.txt"}) for t in texts]


@pytest.fixture
def backend():
    backend = MagicMock(spec=VectorStoreBackend)
    backend.get_embedding_provenance.return_value = PROVENANCE
    backend.hybrid_search.side_effect = lambda **kw: documents(["alpha", "beta"])
    return backend


@pytest.fixture
def llm():
    llm = MagicMock()
    llm.invoke.return_value = "an answer"
    del llm.stream
    return llm


@pytest.fixture
def client(backend, llm):
    deps._backend = backend
    deps._llm = llm
    deps._reranker = None
    deps._embedding = MagicMock()
    with TestClient(make_app(), raise_server_exceptions=False) as c:
        yield c
    deps._backend = deps._llm = deps._embedding = None


def configure(**feedback):
    """Rewrite the feedback override written by ``feedback_enabled``."""
    import os

    path = Path(os.environ["DOT_CONFIG_PATH"])
    data = yaml.safe_load(path.read_text())
    data["feedback"].update(feedback)
    path.write_text(yaml.safe_dump(data))


def stream_events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]


def rows(store):
    return store._run(lambda conn: [dict(r) for r in conn.execute("SELECT * FROM queries ORDER BY created_at")])


# ----------------------------------------------------------------------
# AC 1 capture on /chat and /chat/stream
# ----------------------------------------------------------------------


def test_chat_returns_the_id_of_the_stored_row(feedback_enabled, client):
    data = client.post("/chat", json={"question": QUESTION}).json()
    row = get_feedback_store().get_query(data["query_id"])
    assert row["outcome"] == OUTCOME_ANSWERED
    assert row["endpoint"] == "chat"
    assert row["question"] == QUESTION
    assert row["answer"] == "an answer"
    assert row["finalized_at"] is not None and row["latency_ms"] is not None
    assert [s["file"] for s in row["sources"]] == ["alpha.txt", "beta.txt"]
    assert row["sources"][0]["excerpt"] == "alphaalphaalpha"
    assert row["collection_name"] == get_settings().vectorstore.collection_name
    provenance = row["provenance"]
    assert provenance["collection_embedding"]["status"] == "observed"
    assert provenance["collection_embedding"]["value"] == PROVENANCE
    assert provenance["query_embedding"]["model_name"] == get_settings().embedding.model_name
    assert provenance["prompts"] == {"qa": "1.0"}


def test_stream_carries_the_id_of_the_stored_row(feedback_enabled, client):
    text = client.post("/chat/stream", json={"question": QUESTION}).text
    sources = next(e for e in stream_events(text) if e["type"] == "sources")
    store = get_feedback_store()
    assert store.wait_idle(WAIT)
    row = store.get_query(sources["query_id"])
    assert (row["endpoint"], row["outcome"], row["answer"]) == ("chat_stream", OUTCOME_ANSWERED, "an answer")


def test_no_documents_is_no_source(feedback_enabled, client, backend):
    backend.hybrid_search.side_effect = lambda **kw: []
    data = client.post("/chat", json={"question": QUESTION}).json()
    row = get_feedback_store().get_query(data["query_id"])
    assert (row["outcome"], row["sources"]) == (OUTCOME_NO_SOURCE, [])


def test_chat_failure_is_recorded_with_its_code(feedback_enabled, client, llm):
    llm.invoke.side_effect = RuntimeError("boom")
    response = client.post("/chat", json={"question": QUESTION})
    assert (response.status_code, response.json()["code"]) == (500, "engine_error")
    [row] = rows(get_feedback_store())
    assert (row["outcome"], row["error_code"]) == (OUTCOME_ERROR, "engine_error")


def test_stream_setup_failure_is_one_finalized_error_row(feedback_enabled, client, backend):
    backend.hybrid_search.side_effect = RuntimeError("store down")
    assert client.post("/chat/stream", json={"question": QUESTION}).status_code == 500
    [row] = rows(get_feedback_store())
    assert (row["outcome"], row["error_code"]) == (OUTCOME_ERROR, "engine_error")
    assert row["finalized_at"] is not None


def test_requests_rejected_before_the_query_runs_are_not_recorded(feedback_enabled, client):
    assert client.post("/chat", json={"question": QUESTION, "top_k": 10_000}).status_code == 422
    assert rows(get_feedback_store()) == []


@pytest.mark.parametrize("extra, recorded", [({"document_id": "alpha.txt"}, "alpha.txt"), ({}, None)])
def test_document_id_is_recorded(feedback_enabled, client, extra, recorded):
    data = client.post("/chat", json={"question": QUESTION, **extra}).json()
    assert get_feedback_store().get_query(data["query_id"])["provenance"]["document_id"] == recorded


def test_history_is_recorded_when_used(feedback_enabled, client):
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    data = client.post("/chat", json={"question": QUESTION, "history": history}).json()
    row = get_feedback_store().get_query(data["query_id"])
    assert row["history_used"] is True
    assert row["history"] == history
    assert set(row["provenance"]["prompts"]) == {"qa", "history"}


def test_store_switches_drop_answer_and_history(feedback_enabled, client):
    configure(store_answer=False, store_history=False)
    history = [{"role": "user", "content": "earlier"}]
    data = client.post("/chat", json={"question": QUESTION, "history": history}).json()
    row = get_feedback_store().get_query(data["query_id"])
    assert (row["answer"], row["history"], row["history_used"]) == (None, None, True)


def test_insert_failure_returns_the_answer_without_an_id(feedback_enabled, client, monkeypatch):
    store = get_feedback_store()
    monkeypatch.setattr(store, "insert_query", MagicMock(side_effect=sqlite3.OperationalError("locked")))
    before = get_metrics_collector().get_stats()["feedback_write_errors"]
    response = client.post("/chat", json={"question": QUESTION})
    assert response.status_code == 200
    assert response.json()["answer"] == "an answer"
    assert response.json()["query_id"] is None
    assert get_metrics_collector().get_stats()["feedback_write_errors"] == before + 1


def unopenable(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    configure(db_path=str(blocker / "feedback.sqlite3"))  # parent is a file: the store cannot open


def test_unopenable_store_never_fails_the_chat(feedback_enabled, client, tmp_path):
    unopenable(tmp_path)
    before = get_metrics_collector().get_stats()["feedback_write_errors"]
    response = client.post("/chat", json={"question": QUESTION})
    assert (response.status_code, response.json()["answer"], response.json()["query_id"]) == (200, "an answer", None)
    text = client.post("/chat/stream", json={"question": QUESTION}).text
    assert next(e for e in stream_events(text) if e["type"] == "sources")["query_id"] is None
    assert get_metrics_collector().get_stats()["feedback_write_errors"] == before + 2


def test_unopenable_store_makes_feedback_an_engine_error(feedback_enabled, client, tmp_path):
    unopenable(tmp_path)
    response = client.post("/feedback", json={"query_id": "q", "rating": "up"})
    assert (response.status_code, response.json()["code"]) == (500, "engine_error")


def test_capture_setup_failure_never_fails_the_chat(feedback_enabled, client, monkeypatch):
    monkeypatch.setattr("src.api.routes.chat.build_provenance", MagicMock(side_effect=RuntimeError("bad")))
    response = client.post("/chat", json={"question": QUESTION})
    assert (response.status_code, response.json()["query_id"]) == (200, None)


# ----------------------------------------------------------------------
# R2.1a provenance observation
# ----------------------------------------------------------------------


def test_observed_provenance_is_cached_with_its_observation_time(feedback_enabled, client, backend):
    first = client.post("/chat", json={"question": QUESTION}).json()["query_id"]
    second = client.post("/chat", json={"question": QUESTION}).json()["query_id"]
    store = get_feedback_store()
    a = store.get_query(first)["provenance"]["collection_embedding"]
    b = store.get_query(second)["provenance"]["collection_embedding"]
    assert (a["cached"], b["cached"]) == (False, True)
    assert b["observed_at"] == a["observed_at"]
    assert backend.get_embedding_provenance.call_count == 1


def test_zero_ttl_reads_provenance_every_time(feedback_enabled, client, backend):
    configure(provenance_cache_seconds=0)
    client.post("/chat", json={"question": QUESTION})
    client.post("/chat", json={"question": QUESTION})
    assert backend.get_embedding_provenance.call_count == 2


@pytest.mark.parametrize("failure", [None, RuntimeError("read failed")], ids=["none", "raises"])
def test_missing_provenance_is_unknown_and_not_cached(feedback_enabled, client, backend, failure):
    if failure is None:
        backend.get_embedding_provenance.return_value = None
    else:
        backend.get_embedding_provenance.side_effect = failure
    query_id = client.post("/chat", json={"question": QUESTION}).json()["query_id"]
    client.post("/chat", json={"question": QUESTION})
    observation = get_feedback_store().get_query(query_id)["provenance"]["collection_embedding"]
    assert (observation["status"], observation["value"], observation["cached"]) == ("unknown", None, False)
    assert backend.get_embedding_provenance.call_count == 2


# ----------------------------------------------------------------------
# AC 4 POST /feedback
# ----------------------------------------------------------------------


def test_feedback_is_stored_and_replaced(feedback_enabled, client):
    query_id = client.post("/chat", json={"question": QUESTION}).json()["query_id"]
    first = client.post("/feedback", json={"query_id": query_id, "rating": "up"})
    assert first.json() == {"query_id": query_id, "rating": "up", "code": "ok"}
    client.post("/feedback", json={"query_id": query_id, "rating": "down", "comment": "wrong page"})
    assert get_feedback_store().get_query(query_id)["feedback"]["rating"] == "down"
    assert get_feedback_store().get_query(query_id)["feedback"]["comment"] == "wrong page"


def test_feedback_for_an_unknown_query_is_404(feedback_enabled, client):
    response = client.post("/feedback", json={"query_id": "nope", "rating": "up"})
    assert (response.status_code, response.json()["code"]) == (404, "unknown_query")


def test_feedback_when_disabled_is_503_and_creates_no_store(client):
    response = client.post("/feedback", json={"query_id": "q", "rating": "up"})
    assert (response.status_code, response.json()["code"]) == (503, "feedback_disabled")
    assert feedback_store._store is None


def test_feedback_comment_is_bounded(feedback_enabled, client):
    configure(max_comment_chars=5)
    query_id = client.post("/chat", json={"question": QUESTION}).json()["query_id"]
    response = client.post("/feedback", json={"query_id": query_id, "rating": "down", "comment": "too long"})
    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


@pytest.mark.parametrize(
    "body", [{"query_id": "q", "rating": "meh"}, {"rating": "up"}, {"query_id": "", "rating": "up"}]
)
def test_invalid_feedback_body_is_invalid_request(feedback_enabled, client, body):
    response = client.post("/feedback", json=body)
    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_feedback_store_failure_is_engine_error(feedback_enabled, client, monkeypatch):
    monkeypatch.setattr(get_feedback_store(), "set_feedback", MagicMock(side_effect=sqlite3.OperationalError("x")))
    response = client.post("/feedback", json={"query_id": "q", "rating": "up"})
    assert (response.status_code, response.json()["code"]) == (500, "engine_error")


def test_feedback_requires_a_user_token_when_auth_is_on(feedback_enabled, client):
    settings = get_settings()
    settings.auth = settings.auth.model_copy(update={"enabled": True, "user_token": "u", "admin_token": "a"})
    with patch("src.api.middleware.auth.get_settings", return_value=settings):
        assert client.post("/feedback", json={"query_id": "q", "rating": "up"}).status_code == 403
        authed = client.post("/feedback", json={"query_id": "q", "rating": "up"}, headers={"Authorization": "Bearer u"})
    assert authed.json()["code"] == "unknown_query"


# ----------------------------------------------------------------------
# AC 5 capture off
# ----------------------------------------------------------------------


def test_capture_off_returns_null_ids_and_creates_no_file(client):
    default_db = Path(get_settings().feedback.db_path)
    existed = default_db.exists()
    assert client.post("/chat", json={"question": QUESTION}).json()["query_id"] is None
    text = client.post("/chat/stream", json={"question": QUESTION}).text
    assert next(e for e in stream_events(text) if e["type"] == "sources")["query_id"] is None
    assert feedback_store._store is None
    assert default_db.exists() == existed


# ----------------------------------------------------------------------
# R5.1 startup purge, shutdown drain
# ----------------------------------------------------------------------


def test_lifespan_purges_at_startup_and_closes_the_store_at_shutdown(feedback_enabled):
    store = get_feedback_store()
    store.insert_query(
        {
            "query_id": "old",
            "created_at": "2000-01-01T00:00:00+00:00",
            "endpoint": "chat",
            "question": "q",
            "history_used": False,
            "outcome": OUTCOME_ANSWERED,
            "sources": [],
            "pipeline": {},
            "provenance": {},
        }
    )
    app = create_app()
    with (
        patch("src.api.main._create_embedding", return_value=MagicMock()),
        patch("src.api.main._create_backend") as create_backend,
        patch("src.api.main._create_reranker", return_value=None),
        patch("src.api.main._create_llm", return_value=MagicMock()),
    ):
        create_backend.return_value.list_collections.return_value = []
        with TestClient(app):
            assert get_feedback_store() is store
            assert store.get_query("old") is None
    assert feedback_store._store is None
    assert not store.enqueue_finalize("x", {"outcome": OUTCOME_ANSWERED})  # writer closed
    deps._backend = deps._llm = deps._embedding = None
    deps.set_startup_complete(False)
