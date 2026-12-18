"""HTTP-level tests for the engine contract additions (spec R2): history, top_k, min_score,
scores, /ready, error codes, /status fields and the versioned OpenAPI snapshot.

The app is the real one from ``create_app()`` with a no-op lifespan, so routers,
middleware and the error handler are wired exactly as in production.
"""

import http.client
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import contract, deps
from src.api.errors import INTERNAL_ERROR_DETAIL, EngineHTTPException, classify_chat_error
from src.api.main import _validate_retrieval_config, create_app
from src.api.middleware.upload import validate_upload
from src.config.settings import get_settings
from src.rag.embeddings import EmbeddingFailure, GuardedEmbeddings
from src.rag.vectorstore import VectorStoreBackend
from tests.test_source_scores import RAW, make_reranker, sigmoid

QUESTION = "what is the main topic"
NO_DOCS_ANSWER = "No relevant documents found for your question."
SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "engine_contract"
UPDATE_SNAPSHOT_ENV = "UPDATE_ENGINE_CONTRACT_SNAPSHOT"


def make_app():
    app = create_app()

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    app.router.lifespan_context = noop_lifespan
    return app


def documents(texts):
    return [Document(page_content=t, metadata={"id": t, "source": f"{t}.txt"}) for t in texts]


@pytest.fixture
def backend():
    backend = MagicMock(spec=VectorStoreBackend)
    backend.count.return_value = 3
    backend.get_embedding_provenance.return_value = None
    backend.hybrid_search.side_effect = lambda **kw: documents(["beta", "alpha", "delta"])
    backend.find_by_source.return_value = []
    backend.collection_exists.return_value = True
    return backend


@pytest.fixture
def llm():
    llm = MagicMock()
    llm.invoke.return_value = "an answer"
    del llm.stream  # generator falls back to invoke
    return llm


@pytest.fixture
def client(backend, llm):
    deps._backend = backend
    deps._llm = llm
    deps._reranker = None
    deps._embedding = MagicMock()
    deps.set_startup_complete(False)
    with TestClient(make_app(), raise_server_exceptions=False) as c:
        yield c
    deps._backend = None
    deps._llm = None
    deps._reranker = None
    deps._embedding = None
    deps.set_startup_complete(False)


def sse_events(body: str) -> list:
    events = []
    for line in body.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line.removeprefix("data: ")))
    return events


def settings_with(**sections):
    settings = get_settings()
    for section, values in sections.items():
        setattr(settings, section, getattr(settings, section).model_copy(update=values))
    return settings


# ----------------------------------------------------------------------
# R2.1 history
# ----------------------------------------------------------------------

HISTORY = [{"role": "user", "content": "earlier question"}, {"role": "assistant", "content": "earlier answer"}]
FORMATTED = "User: earlier question\nAssistant: earlier answer"


class RecordingOrchestrator:
    def __init__(self):
        self.calls = []

    def run(self, question, **kwargs):
        self.calls.append(kwargs)
        return {"answer": "a", "sources": [], "metadata": {}}

    def run_stream(self, question, **kwargs):
        self.calls.append(kwargs)
        return None, iter([]), lambda: [], {}


@pytest.fixture
def recorded(client):
    orchestrator = RecordingOrchestrator()
    factory_calls = []

    def fake_get_orchestrator(collection_name, template_type, use_history, top_k, document_id):
        factory_calls.append({"use_history": use_history, "top_k": top_k, "document_id": document_id})
        return orchestrator

    with patch("src.api.routes.chat.get_orchestrator", side_effect=fake_get_orchestrator):
        yield client, factory_calls, orchestrator


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
@pytest.mark.parametrize(
    "use_history, history, expected_variant, expected_history",
    [
        ("omit", "omit", False, ""),
        ("omit", HISTORY, True, FORMATTED),
        (True, "omit", True, ""),
        (True, HISTORY, True, FORMATTED),
        (False, "omit", False, ""),
        (False, [], False, ""),
    ],
)
def test_history_table(recorded, route, use_history, history, expected_variant, expected_history):
    client, factory_calls, orchestrator = recorded
    body = {"question": QUESTION}
    if use_history != "omit":
        body["use_history"] = use_history
    if history != "omit":
        body["history"] = history

    assert client.post(route, json=body).status_code == 200
    assert factory_calls == [{"use_history": expected_variant, "top_k": None, "document_id": None}]
    assert orchestrator.calls[0]["history"] == expected_history


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_explicit_false_with_history_is_conflicting(recorded, route):
    client, factory_calls, _ = recorded
    resp = client.post(route, json={"question": QUESTION, "use_history": False, "history": HISTORY})
    assert resp.status_code == 422
    assert resp.json()["code"] == contract.CODE_CONFLICTING_HISTORY
    assert factory_calls == []


@pytest.mark.parametrize("turn", [{"role": "system", "content": "x"}, {"role": "user", "content": ""}])
def test_invalid_history_turns_are_rejected(client, turn):
    assert client.post("/chat", json={"question": QUESTION, "history": [turn]}).status_code == 422


def test_history_reaches_the_llm_prompt(client, llm):
    assert client.post("/chat", json={"question": QUESTION, "history": HISTORY}).status_code == 200
    prompt = llm.invoke.call_args.args[0]
    assert FORMATTED in prompt


def test_history_is_bounded_by_config(recorded):
    client, _, orchestrator = recorded
    with patch("src.api.routes.chat.get_settings", return_value=settings_with(history={"max_turns": 1})):
        client.post("/chat", json={"question": QUESTION, "history": HISTORY})
    assert orchestrator.calls[0]["history"] == "Assistant: earlier answer"


# ----------------------------------------------------------------------
# R2.2 top_k
# ----------------------------------------------------------------------


def test_top_k_sets_the_number_of_sources(client, backend):
    backend.hybrid_search.side_effect = lambda **kw: documents([f"d{i}" for i in range(10)])
    assert len(client.post("/chat", json={"question": QUESTION, "top_k": 2}).json()["sources"]) == 2
    default = get_settings().reranker.top_k
    assert len(client.post("/chat", json={"question": QUESTION}).json()["sources"]) == default


@pytest.mark.parametrize("top_k", [0, get_settings().retrieval.max_top_k + 1])
def test_top_k_out_of_bounds_is_rejected_with_a_code(client, top_k):
    resp = client.post("/chat", json={"question": QUESTION, "top_k": top_k})
    assert resp.status_code == 422
    assert resp.json()["code"] == contract.CODE_INVALID_REQUEST


def test_top_k_above_the_cap_keeps_its_detail(client):
    max_top_k = get_settings().retrieval.max_top_k
    resp = client.post("/chat", json={"question": QUESTION, "top_k": max_top_k + 1})
    assert resp.json() == {"detail": f"top_k must be at most {max_top_k}", "code": contract.CODE_INVALID_REQUEST}


# ----------------------------------------------------------------------
# document_id (specs/document-filter)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_document_id_reaches_the_search(client, backend, route):
    assert client.post(route, json={"question": QUESTION, "document_id": "alpha.txt"}).status_code == 200
    assert backend.hybrid_search.call_args.kwargs["source"] == "alpha.txt"


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_without_document_id_the_whole_collection_is_searched(client, backend, route):
    assert client.post(route, json={"question": QUESTION}).status_code == 200
    assert backend.hybrid_search.call_args.kwargs["source"] is None


@pytest.mark.parametrize("document_id", ["", "   "])
def test_blank_document_id_is_rejected(client, backend, document_id):
    resp = client.post("/chat", json={"question": QUESTION, "document_id": document_id})
    assert resp.status_code == 422
    assert resp.json()["code"] == contract.CODE_INVALID_REQUEST
    backend.hybrid_search.assert_not_called()


# ----------------------------------------------------------------------
# R2.3 min_score and R2.4 scores
# ----------------------------------------------------------------------


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_min_score_without_reranker_is_unavailable(client, route):
    resp = client.post(route, json={"question": QUESTION, "min_score": 0.5})
    assert resp.status_code == 422
    assert resp.json()["code"] == contract.CODE_MIN_SCORE_UNAVAILABLE


def test_min_score_filters_sources(client):
    deps._reranker = make_reranker()
    data = client.post("/chat", json={"question": QUESTION, "min_score": sigmoid(0.0)}).json()
    assert [s["file"] for s in data["sources"]] == ["alpha.txt", "delta.txt"]


def test_min_score_dropping_everything_answers_without_sources(client):
    deps._reranker = make_reranker()
    data = client.post("/chat", json={"question": QUESTION, "min_score": 0.999}).json()
    assert data == {"answer": NO_DOCS_ANSWER, "sources": [], "metadata": {}, "query_id": None}


def test_config_min_score_applies_when_the_request_omits_it(client):
    deps._reranker = make_reranker()
    with patch("src.api.routes.chat.get_settings", return_value=settings_with(retrieval={"min_score": sigmoid(0.0)})):
        data = client.post("/chat", json={"question": QUESTION}).json()
    assert [s["file"] for s in data["sources"]] == ["alpha.txt", "delta.txt"]


def test_startup_refuses_a_config_min_score_without_reranker():
    with pytest.raises(ValueError, match="retrieval.min_score"):
        _validate_retrieval_config(settings_with(retrieval={"min_score": 0.5}, reranker={"enabled": False}))
    _validate_retrieval_config(settings_with(retrieval={"min_score": 0.5}, reranker={"enabled": True}))
    _validate_retrieval_config(settings_with(retrieval={"min_score": None}, reranker={"enabled": False}))


def test_score_sources_on_chat_and_stream(client):
    deps._reranker = make_reranker()
    data = client.post("/chat", json={"question": QUESTION, "score_sources": True}).json()
    for source in data["sources"]:
        assert source["score"] == pytest.approx(sigmoid(RAW[source["file"].removesuffix(".txt")]))
        assert source["score_type"] == "reranker"

    body = client.post("/chat/stream", json={"question": QUESTION, "score_sources": True}).text
    (sources_event,) = [e for e in sse_events(body) if e["type"] == "sources"]
    assert all(s["score_type"] == "reranker" for s in sources_event["sources"])


def test_without_opt_in_scores_are_null(client):
    deps._reranker = make_reranker()
    data = client.post("/chat", json={"question": QUESTION}).json()
    assert data["sources"] and all(s["score"] is None and s["score_type"] is None for s in data["sources"])
    assert deps._reranker._model.calls == []


# ----------------------------------------------------------------------
# R2.5 readiness
# ----------------------------------------------------------------------


def test_ready_before_startup_completes(client):
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "code": "starting"}


@pytest.mark.parametrize("exists", [True, False])
def test_ready_reports_collection_existence(client, backend, exists):
    deps.set_startup_complete(True)
    backend.collection_exists.return_value = exists
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "collection_exists": exists}
    backend.collection_exists.assert_called_once_with(get_settings().vectorstore.collection_name)


@pytest.mark.parametrize("failing", ["ping", "collection_exists"])
def test_ready_when_the_store_fails(client, backend, failing):
    deps.set_startup_complete(True)
    getattr(backend, failing).side_effect = ConnectionError("down")
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "code": "vectorstore_unavailable"}


def test_ready_is_public_when_auth_is_enabled(client):
    deps.set_startup_complete(True)
    auth_settings = settings_with(auth={"enabled": True, "admin_token": "a", "user_token": "u"})
    with patch("src.api.middleware.auth.get_settings", return_value=auth_settings):
        assert client.get("/ready").status_code == 200
        assert client.post("/chat", json={"question": QUESTION}).status_code == 403  # protected route, no token


def test_lifespan_marks_startup_complete():
    app = create_app()
    with (
        patch("src.api.main._create_embedding", return_value=MagicMock()),
        patch("src.api.main._create_backend") as create_backend,
        patch("src.api.main._create_reranker", return_value=None),
        patch("src.api.main._create_llm", return_value=MagicMock()),
    ):
        backend = create_backend.return_value
        backend.list_collections.return_value = []
        backend.collection_exists.return_value = False
        with TestClient(app) as c:
            assert c.get("/ready").json() == {"status": "ready", "collection_exists": False}
    assert deps.is_startup_complete() is False
    deps._backend = deps._llm = deps._embedding = None


def test_chroma_ping_and_existence_never_create_a_collection(tmp_dir):
    from src.rag.chroma_backend import ChromaBackend

    backend = ChromaBackend(embedding=MagicMock(), persist_directory=tmp_dir)
    backend.ping()
    assert backend.collection_exists("missing") is False
    assert backend.list_collections() == []


def test_chroma_ping_failure_is_not_ready(client, tmp_dir):
    from src.rag.chroma_backend import ChromaBackend

    chroma = ChromaBackend(embedding=MagicMock(), persist_directory=tmp_dir)
    chroma._client = MagicMock()
    chroma._client.heartbeat.side_effect = RuntimeError("chroma down")
    deps._backend = chroma
    deps.set_startup_complete(True)
    assert client.get("/ready").status_code == 503
    chroma._client.get_or_create_collection.assert_not_called()
    chroma._client.create_collection.assert_not_called()


def _qdrant(client_mock):
    with patch("qdrant_client.QdrantClient", return_value=client_mock):
        from src.rag.qdrant_backend import QdrantBackend

        return QdrantBackend(embedding=MagicMock(), url="http://localhost:6333")


def test_qdrant_ping_and_existence_never_create_a_collection():
    qdrant_client = MagicMock()
    qdrant_client.collection_exists.return_value = False
    backend = _qdrant(qdrant_client)
    backend.ping()
    assert backend.collection_exists("missing") is False
    qdrant_client.get_collections.assert_called_once()
    qdrant_client.create_collection.assert_not_called()


def test_qdrant_ping_failure_is_not_ready(client):
    qdrant_client = MagicMock()
    qdrant_client.get_collections.side_effect = ConnectionError("qdrant down")
    deps._backend = _qdrant(qdrant_client)
    deps.set_startup_complete(True)
    assert client.get("/ready").json() == {"status": "not_ready", "code": "vectorstore_unavailable"}
    qdrant_client.create_collection.assert_not_called()


# ----------------------------------------------------------------------
# R2.6 error codes
# ----------------------------------------------------------------------


def upload(client, filename="notes.txt", content=b"some text", **form):
    return client.post("/ingest", files=[("files", (filename, content, "text/plain"))], data=form)


def test_ingest_success_carries_ok(client, backend):
    backend.store.return_value = ["id-1"]
    with patch("src.api.routes.ingest._load_and_split", return_value=documents(["chunk"])):
        resp = upload(client)
    assert resp.status_code == 200
    assert resp.json()["code"] == contract.CODE_OK
    assert resp.json()["document_count"] == 1


def test_duplicates_stay_http_200_with_their_list(client, backend):
    backend.find_by_source.return_value = ["old-1", "old-2"]
    resp = upload(client)
    assert resp.status_code == 200
    data = resp.json()
    assert data["code"] == contract.CODE_DUPLICATE_DOCUMENTS
    assert data["duplicates"] == [{"filename": "notes.txt", "existing_chunk_count": 2}]


def test_invalid_duplicate_strategy(client):
    resp = upload(client, duplicate_strategy="merge")
    assert resp.status_code == 400
    assert resp.json() == {
        "detail": "Invalid duplicate_strategy 'merge'. Must be one of: add, check, replace, skip",
        "code": contract.CODE_INVALID_DUPLICATE_STRATEGY,
    }


def test_unsupported_file_type(client):
    resp = upload(client, filename="tool.exe")
    allowed = get_settings().upload.allowed_extensions
    assert resp.status_code == 400
    assert resp.json() == {
        "detail": f"File type '.exe' is not allowed. Allowed: {allowed}",
        "code": contract.CODE_UNSUPPORTED_FILE_TYPE,
    }


def test_ingest_failure_is_ingest_failed(client):
    with patch("src.api.routes.ingest._load_and_split", side_effect=RuntimeError("parser crashed")):
        resp = upload(client)
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_INGEST_FAILED}


def _upload_file(filename, size=None):
    upload_file = MagicMock(spec=UploadFile)
    upload_file.filename = filename
    upload_file.size = size
    return upload_file


@pytest.mark.parametrize(
    "upload_file, status, detail, code",
    [
        (_upload_file(""), 400, "Filename is required", contract.CODE_MISSING_FILENAME),
        (_upload_file("../etc/passwd.txt"), 400, "Invalid filename", contract.CODE_INVALID_FILENAME),
        (
            _upload_file("big.txt", size=10**12),
            413,
            f"File exceeds maximum size of {get_settings().upload.max_file_size_mb} MB",
            contract.CODE_FILE_TOO_LARGE,
        ),
    ],
)
def test_upload_validation_codes(upload_file, status, detail, code):
    with pytest.raises(EngineHTTPException) as exc:
        validate_upload(upload_file)
    assert (exc.value.status_code, exc.value.detail, exc.value.code) == (status, detail, code)


def _timeout():
    return openai.APITimeoutError(request=httpx.Request("POST", "http://llm.invalid/v1/chat/completions"))


def test_chat_llm_timeout(client, llm):
    llm.invoke.side_effect = _timeout()
    resp = client.post("/chat", json={"question": QUESTION})
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_LLM_TIMEOUT}


def test_chat_embedding_failure(client, backend):
    backend.hybrid_search.side_effect = EmbeddingFailure("embedding failed: OSError")
    resp = client.post("/chat", json={"question": QUESTION})
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_EMBEDDING_FAILURE}


def test_chat_unknown_failure_is_engine_error(client, llm):
    llm.invoke.side_effect = RuntimeError("boom")
    resp = client.post("/chat", json={"question": QUESTION})
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_ENGINE_ERROR}


def test_stream_setup_failure_is_an_http_error_with_code(client, backend):
    backend.hybrid_search.side_effect = EmbeddingFailure("embedding failed: OSError")
    resp = client.post("/chat/stream", json={"question": QUESTION})
    assert resp.status_code == 500
    assert resp.json()["code"] == contract.CODE_EMBEDDING_FAILURE


@pytest.mark.parametrize(
    "error, code", [(_timeout(), contract.CODE_LLM_TIMEOUT), (RuntimeError("boom"), contract.CODE_ENGINE_ERROR)]
)
def test_stream_error_events_carry_codes(client, llm, error, code):
    llm.invoke.side_effect = error
    resp = client.post("/chat/stream", json={"question": QUESTION})
    assert resp.status_code == 200
    assert sse_events(resp.text)[-1] == {"type": "error", "detail": INTERNAL_ERROR_DETAIL, "code": code}


def test_classification_follows_explicit_causes_only():
    try:
        try:
            raise _timeout()
        except openai.APITimeoutError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        assert classify_chat_error(wrapped)[1] == contract.CODE_LLM_TIMEOUT

    try:
        try:
            raise _timeout()
        except openai.APITimeoutError:
            raise RuntimeError("unrelated failure while handling")
    except RuntimeError as unrelated:
        assert classify_chat_error(unrelated)[1] == contract.CODE_ENGINE_ERROR


def test_guarded_embeddings_raise_embedding_failure():
    inner = MagicMock()
    inner.embed_query.side_effect = OSError("model file missing")
    inner.embed_documents.return_value = [[0.1]]
    guarded = GuardedEmbeddings(inner)
    with pytest.raises(EmbeddingFailure) as exc:
        guarded.embed_query("q")
    assert isinstance(exc.value.__cause__, OSError)
    assert guarded.embed_documents(["t"]) == [[0.1]]


def test_adapters_hand_out_guarded_embeddings():
    with patch("langchain_huggingface.HuggingFaceEmbeddings") as hf:
        from src.rag.embeddings import HuggingFaceEmbeddingAdapter

        adapter = HuggingFaceEmbeddingAdapter(model_name="test-model")
    assert isinstance(adapter.get_langchain_embeddings(), GuardedEmbeddings)
    hf.return_value.embed_query.side_effect = RuntimeError("cuda error")
    with pytest.raises(EmbeddingFailure):
        adapter.embed_query("q")


# ----------------------------------------------------------------------
# Regression: requests without the new fields
# ----------------------------------------------------------------------


def test_request_without_new_fields_is_unchanged(recorded):
    client, factory_calls, orchestrator = recorded
    assert client.post("/chat", json={"question": QUESTION}).status_code == 200
    assert factory_calls == [{"use_history": False, "top_k": None, "document_id": None}]
    assert orchestrator.calls == [{"history": "", "score_sources": False, "min_score": None}]


def test_explicit_legacy_use_history_values_are_unchanged(recorded):
    client, factory_calls, _ = recorded
    client.post("/chat", json={"question": QUESTION, "use_history": True})
    client.post("/chat", json={"question": QUESTION, "use_history": False})
    assert [c["use_history"] for c in factory_calls] == [True, False]


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_no_llm_still_returns_503_with_its_detail_and_a_code(client, route):
    deps._llm = None
    resp = client.post(route, json={"question": QUESTION})
    assert resp.status_code == 503
    assert resp.json() == {
        "detail": "LLM not initialised. Call set_llm() at startup.",
        "code": contract.CODE_ENGINE_UNAVAILABLE,
    }


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_request_validation_on_contract_routes_carries_a_code(client, route):
    resp = client.post(route, json={"question": ""})
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == contract.CODE_INVALID_REQUEST
    assert isinstance(body["detail"], list) and body["detail"][0]["loc"] == ["body", "question"]


def test_request_validation_elsewhere_is_unchanged(client):
    resp = client.post("/study/summarize", json={"query": ""})
    assert resp.status_code == 422
    assert set(resp.json()) == {"detail"}


def test_unexpected_preparation_failure_is_engine_error(client):
    with patch("src.api.routes.chat.get_orchestrator", side_effect=ValueError("bad template")):
        resp = client.post("/chat", json={"question": QUESTION})
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_ENGINE_ERROR}


def test_ingest_backend_unavailable_is_ingest_failed(client):
    deps._backend = None
    resp = upload(client)
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_INGEST_FAILED}


def test_status_failure_is_a_coded_error(client, backend):
    backend.get_embedding_provenance.side_effect = RuntimeError("store down")
    resp = client.get("/status")
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_ENGINE_ERROR}


def test_stream_payloads_keep_their_wire_format(client):
    lines = [line for line in client.post("/chat/stream", json={"question": QUESTION}).text.splitlines() if line]
    assert lines[0] == 'data: {"type": "token", "content": "an answer"}'
    sources = json.loads(lines[1].removeprefix("data: "))
    assert list(sources["sources"][0]) == [
        "file",
        "page",
        "excerpt",
        "chunk_id",
        "search_type",
        "full_excerpt",
        "score",
        "score_type",
    ]
    assert lines[-1] == "data: [DONE]"


def test_empty_stream_payloads_keep_their_wire_format(client, backend):
    backend.hybrid_search.side_effect = lambda **kw: []
    lines = [line for line in client.post("/chat/stream", json={"question": QUESTION}).text.splitlines() if line]
    assert lines == [
        f'data: {{"type": "token", "content": "{NO_DOCS_ANSWER}"}}',
        'data: {"type": "sources", "sources": [], "query_id": null}',
        "data: [DONE]",
    ]


def test_stream_metadata_event_lists_only_the_features_used():
    from src.api.schemas import MetadataEvent, PipelineMetadata

    event = MetadataEvent(data=PipelineMetadata(hyde_used=True, retrieval_confidence=0.0))
    assert event.model_dump(exclude_none=True) == {
        "type": "metadata",
        "data": {"hyde_used": True, "retrieval_confidence": 0.0},
    }


def _late_chunking_chroma(tmp_dir, model):
    import chromadb

    from src.rag.chroma_backend import CHROMA_SETTINGS, ChromaBackend

    client = chromadb.PersistentClient(path=tmp_dir, settings=CHROMA_SETTINGS)
    client.create_collection(get_settings().vectorstore.collection_name).add(
        ids=["a"], documents=["text"], embeddings=[[0.1] * 4], metadatas=[{"source": "a.txt"}]
    )
    del client
    backend = ChromaBackend(
        embedding=MagicMock(),
        persist_directory=tmp_dir,
        allow_legacy_collections=True,
        hybrid_settings={"enabled": True, "rrf_k": 60},
    )
    backend._lc_models["lc-model"] = model
    return backend


def _late_chunking_qdrant(tmp_dir, model):
    qdrant_client = MagicMock()
    qdrant_client.collection_exists.return_value = True
    qdrant_client.get_collection.return_value.config.params.vectors = {"dense": MagicMock(size=4)}
    backend = _qdrant(qdrant_client)
    backend._hybrid_enabled = True
    backend._lc_models["lc-model"] = model
    return backend


LATE_CHUNKING_PROVENANCE = {"model_name": "lc-model", "type": "huggingface", "embedding_strategy": "late_chunking"}


@pytest.mark.parametrize("make_backend", [_late_chunking_chroma, _late_chunking_qdrant], ids=["chroma", "qdrant"])
@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_late_chunking_query_embedding_failure_is_embedding_failure(client, tmp_dir, make_backend, route):
    model = MagicMock()
    model.encode.side_effect = RuntimeError("late-chunking model crashed")
    backend = make_backend(tmp_dir, model)
    deps._backend = backend
    with patch.object(type(backend), "get_embedding_provenance", return_value=LATE_CHUNKING_PROVENANCE):
        resp = client.post(route, json={"question": QUESTION})
    assert resp.status_code == 500
    assert resp.json() == {"detail": INTERNAL_ERROR_DETAIL, "code": contract.CODE_EMBEDDING_FAILURE}
    model.encode.assert_called()


@pytest.mark.parametrize("make_backend", [_late_chunking_chroma, _late_chunking_qdrant], ids=["chroma", "qdrant"])
def test_late_chunking_model_load_failure_is_embedding_failure(tmp_dir, make_backend):
    backend = make_backend(tmp_dir, MagicMock())
    backend._lc_models.clear()
    with patch("sentence_transformers.SentenceTransformer", side_effect=OSError("weights missing")):
        with pytest.raises(EmbeddingFailure) as exc:
            backend._get_lc_query_embedding("lc-model", QUESTION)
    assert isinstance(exc.value.__cause__, OSError)


def test_error_code_schema_lists_every_contract_code():
    from typing import get_args

    from src.api.schemas import ErrorCode

    codes = {
        value
        for name, value in vars(contract).items()
        if name.startswith("CODE_")
        and value not in {contract.CODE_OK, contract.CODE_DUPLICATE_DOCUMENTS}
        and value not in {contract.CODE_STARTING, contract.CODE_VECTORSTORE_UNAVAILABLE}
    }
    assert set(get_args(ErrorCode)) == codes


# ----------------------------------------------------------------------
# R2.7 / R2.8 status and contract version
# ----------------------------------------------------------------------


def test_status_reports_llm_model_and_contract_version(client):
    data = client.get("/status").json()
    assert data["contract_version"] == contract.ENGINE_CONTRACT_VERSION
    assert data["llm_model"] == (get_settings().llm.model or contract.UNKNOWN_LLM_MODEL)


def test_status_reports_the_configured_llm_model(client):
    with patch("src.api.routes.status.get_settings", return_value=settings_with(llm={"model": "gpt-test"})):
        assert client.get("/status").json()["llm_model"] == "gpt-test"


def _refs(node, found: set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
            found.add(ref.rsplit("/", 1)[-1])
        for value in node.values():
            _refs(value, found)
    elif isinstance(node, list):
        for value in node:
            _refs(value, found)


def contract_schema() -> dict:
    """The contract: the OpenAPI operations of the contract paths, every component schema
    they reach, and the JSON schema of the /chat/stream events (not expressible in OpenAPI)."""
    from pydantic import TypeAdapter

    from src.api.schemas import StreamEvent

    spec = create_app().openapi()
    paths = {path: spec["paths"][path] for path in contract.CONTRACT_PATHS}
    schemas = spec["components"]["schemas"]
    names: set[str] = set()
    _refs(paths, names)
    pending = list(names)
    while pending:
        found: set[str] = set()
        _refs(schemas[pending.pop()], found)
        pending.extend(found - names)
        names |= found
    return {
        "paths": paths,
        "components": {name: schemas[name] for name in sorted(names)},
        "stream_events": TypeAdapter(StreamEvent).json_schema(),
    }


def test_contract_schema_matches_the_snapshot_for_its_version():
    snapshot = SNAPSHOT_DIR / f"v{contract.ENGINE_CONTRACT_VERSION}.json"
    current = json.dumps(contract_schema(), indent=2, sort_keys=True) + "\n"
    if not snapshot.exists() and os.environ.get(UPDATE_SNAPSHOT_ENV):
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(current)
    assert snapshot.exists(), (
        f"No contract snapshot for ENGINE_CONTRACT_VERSION={contract.ENGINE_CONTRACT_VERSION}. "
        f"Create it with {UPDATE_SNAPSHOT_ENV}=1 poetry run pytest {Path(__file__).name}"
    )
    assert snapshot.read_text() == current, (
        "The engine contract schema changed. Bump ENGINE_CONTRACT_VERSION in src/api/contract.py "
        f"and create the new snapshot with {UPDATE_SNAPSHOT_ENV}=1; existing snapshots are never rewritten."
    )


def test_contract_responses_do_not_use_python_reason_phrases():
    """Every response description is set explicitly, so the snapshot matches on every supported Python.

    FastAPI falls back to ``http.client.responses`` for an undescribed status, and Python 3.13
    renamed 413 and 422, so a snapshot built on one Python would fail on another.
    """
    phrases = set(http.client.responses.values())
    for path, operations in contract_schema()["paths"].items():
        for method, operation in operations.items():
            for status, response in operation["responses"].items():
                assert response["description"] not in phrases, (
                    f"{method.upper()} {path} {status}: give the declared response an explicit description"
                )


def test_contract_version_is_not_configurable():
    assert "contract_version" not in json.dumps(get_settings().model_dump())
