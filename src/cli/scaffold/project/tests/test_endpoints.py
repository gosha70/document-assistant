"""Health, readiness, /query, citations, request ids and the engine error mapping (R4.1–R4.6)."""

from __future__ import annotations

import httpx
import pytest

from rag_service.citations import ELLIPSIS, truncate
from rag_service.errors import map_engine_response, map_transport_error
from tests.conftest import audit_records, make_settings, running
from tests.fake_engine import SOURCE

QUESTION = {"question": "What does the scaffold generate?"}


def test_health(gateway):
    assert gateway.get("/health").json() == {"status": "ok"}


def test_ready(gateway, engine):
    resp = gateway.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready" and body["code"] is None and body["ingest_accepting"] is True
    assert body["audit_dropped"] == {"queue_full": 0, "write_failed": 0, "shutdown": 0}
    assert body["request_id"] == resp.headers["x-request-id"]


def test_ready_when_engine_not_ready(gateway, engine):
    engine.ready_status = 503
    resp = gateway.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["code"] == "engine_unavailable"


def test_ready_when_engine_contract_is_too_old(gateway, engine):
    engine.status_body = {"contract_version": 0, "llm_model": "x"}
    resp = gateway.get("/ready")
    assert resp.status_code == 503 and resp.json()["code"] == "engine_incompatible"
    engine.status_body = {"llm_model": "no version at all"}
    assert gateway.get("/ready").json()["code"] == "engine_incompatible"


def test_ready_during_shutdown(gateway):
    gateway.app.state.gateway.begin_shutdown()
    resp = gateway.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["code"] == "shutting_down" and resp.json()["ingest_accepting"] is False


def test_query_answer_and_citations(gateway, engine):
    resp = gateway.post("/query", json=QUESTION)
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "The scaffold generates a service."
    assert body["outcome"] == "ok"
    assert body["sources"] == [
        {
            "document_id": "guide.md",
            "chunk_id": "chunk-1",
            "page": 2,
            "score": 0.91,
            "score_type": "reranker",
            "snippet": SOURCE["excerpt"],
        }
    ]


def test_query_forwards_only_what_the_client_sent(gateway, engine):
    gateway.post("/query", json=QUESTION)
    assert engine.last("/chat")["json"] == {"question": QUESTION["question"], "score_sources": True}

    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    gateway.post("/query", json={**QUESTION, "history": history, "top_k": 3, "min_score": 0.2})
    sent = engine.last("/chat")["json"]
    assert sent == {**QUESTION, "history": history, "top_k": 3, "min_score": 0.2, "score_sources": True}
    assert "use_history" not in sent


def test_empty_retrieval_is_a_200_outcome(gateway, engine):
    engine.chat_body = {"answer": "No relevant documents found for your question.", "sources": [], "metadata": {}}
    body = gateway.post("/query", json=QUESTION).json()
    assert body["outcome"] == "empty_retrieval" and body["sources"] == []


def test_snippets_are_cut_on_a_word_boundary(tmp_path, engine):
    settings = make_settings(tmp_path, citations={"snippet_chars": 20})
    with running(settings, engine) as client:
        snippet = client.post("/query", json=QUESTION).json()["sources"][0]["snippet"]
    assert snippet == "The scaffold command" + ELLIPSIS or snippet.endswith(ELLIPSIS)
    assert len(snippet) <= 21 and " " not in snippet[-2:]


@pytest.mark.parametrize(
    "text, limit, expected",
    [("short", 10, "short"), ("one two three", 8, "one two" + ELLIPSIS), ("abcdefghij", 4, "abcd" + ELLIPSIS)],
)
def test_truncate(text, limit, expected):
    assert truncate(text, limit) == expected


def test_query_validation_is_an_error_response(gateway):
    for body in ({"question": ""}, {"question": "q", "history": [{"role": "system", "content": "x"}]}, {}):
        resp = gateway.post("/query", json=body)
        assert resp.status_code == 422
        assert resp.json()["code"] == "invalid_request"
        assert resp.json()["request_id"] == resp.headers["x-request-id"]


@pytest.mark.parametrize(
    "status, body, expected_status, expected_code",
    [
        (500, {"detail": "x", "code": "llm_timeout"}, 504, "llm_timeout"),
        (500, {"detail": "x", "code": "embedding_failure"}, 502, "embedding_failure"),
        (500, {"detail": "x", "code": "engine_error"}, 502, "engine_error"),
        (422, {"detail": "x", "code": "conflicting_history"}, 422, "invalid_request"),
        (422, {"detail": "x", "code": "min_score_unavailable"}, 422, "invalid_request"),
        (422, {"detail": [], "code": "invalid_request"}, 422, "invalid_request"),
        (503, {"detail": "x", "code": "engine_unavailable"}, 503, "engine_unavailable"),
        (500, {"detail": "x", "code": "something_new"}, 502, "engine_error"),
        (401, {"detail": "no"}, 502, "engine_auth_failed"),
        (403, {"detail": "no"}, 502, "engine_auth_failed"),
        (429, {"detail": "slow down"}, 503, "engine_unavailable"),
        (503, None, 503, "engine_unavailable"),
        (500, "Internal Server Error", 502, "engine_error"),
        (418, {"detail": "teapot"}, 502, "engine_error"),
    ],
)
def test_engine_error_mapping(gateway, engine, status, body, expected_status, expected_code):
    engine.chat_status, engine.chat_body = status, body
    resp = gateway.post("/query", json=QUESTION)
    assert resp.status_code == expected_status
    assert resp.json()["code"] == expected_code
    assert set(resp.json()) == {"code", "message", "request_id"}


def test_engine_code_wins_over_status():
    assert map_engine_response(401, {"code": "llm_timeout"}).code == "llm_timeout"


@pytest.mark.parametrize(
    "exc, status, code",
    [
        (httpx.ConnectError("refused"), 503, "engine_unavailable"),
        (httpx.ConnectTimeout("slow connect"), 503, "engine_unavailable"),
        (httpx.ReadTimeout("slow answer"), 504, "llm_timeout"),
        (httpx.RemoteProtocolError("reset"), 503, "engine_unavailable"),
    ],
)
def test_transport_error_mapping(exc, status, code):
    error = map_transport_error(exc)
    assert (error.status, error.code) == (status, code)


def test_unreachable_engine(tmp_path):
    settings = make_settings(tmp_path)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    from rag_service.app import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings, engine_transport=httpx.MockTransport(refuse))) as client:
        assert client.post("/query", json=QUESTION).json()["code"] == "engine_unavailable"
        assert client.get("/ready").json()["code"] == "engine_unavailable"


def test_request_id_is_accepted_returned_and_forwarded(gateway, engine):
    resp = gateway.post("/query", json=QUESTION, headers={"X-Request-ID": "trace-123"})
    assert resp.headers["x-request-id"] == "trace-123"
    assert resp.json()["request_id"] == "trace-123"
    assert engine.last("/chat")["headers"]["x-request-id"] == "trace-123"


@pytest.mark.parametrize("bad", ["has space", "x" * 129, "semi;colon", ""])
def test_invalid_request_ids_are_replaced(gateway, bad):
    resp = gateway.get("/health", headers={"X-Request-ID": bad})
    assert resp.headers["x-request-id"] != bad and len(resp.headers["x-request-id"]) == 32


def test_request_id_on_errors(gateway, engine):
    engine.chat_status, engine.chat_body = 500, {"code": "engine_error"}
    resp = gateway.post("/query", json=QUESTION, headers={"X-Request-ID": "err-1"})
    assert resp.json()["request_id"] == "err-1" and resp.headers["x-request-id"] == "err-1"


def test_audit_records_for_queries(tmp_path, engine):
    settings = make_settings(tmp_path)
    with running(settings, engine) as client:
        client.post("/query", json=QUESTION, headers={"X-Client-ID": "alice", "X-Request-ID": "q-ok"})
        client.get("/ready")  # refreshes llm_model
        engine.chat_status, engine.chat_body = 500, {"code": "llm_timeout"}
        client.post("/query", json=QUESTION, headers={"X-Request-ID": "q-fail"})
    records = {r["request_id"]: r for r in audit_records(settings)}
    ok, failed = records["q-ok"], records["q-fail"]
    assert ok["client_id"] == "alice" and ok["outcome"] == "ok" and ok["source_ids"] == ["guide.md"]
    assert failed["client_id"] == "anonymous" and failed["outcome"] == "llm_timeout" and failed["source_ids"] == []
    assert failed["llm_model"] == "fake-llm"
    assert {"timestamp", "latency_ms"} <= set(ok)
    assert "question" not in ok and "answer" not in ok


def test_audit_text_only_when_enabled(tmp_path, engine):
    settings = make_settings(tmp_path, audit={"include_text": True})
    with running(settings, engine) as client:
        client.post("/query", json=QUESTION)
    (record,) = audit_records(settings)
    assert record["question"] == QUESTION["question"] and record["answer"] == "The scaffold generates a service."


def test_an_unwritable_audit_destination_does_not_fail_requests(tmp_path, engine):
    settings = make_settings(tmp_path, audit={"destination": str(tmp_path / "missing-dir" / "audit.log")})
    with running(settings, engine) as client:
        assert client.post("/query", json=QUESTION).status_code == 200
        from tests.conftest import wait_for

        wait_for(lambda: client.get("/ready").json()["audit_dropped"]["write_failed"] == 1)


@pytest.mark.parametrize("route", ["/query", "/query/stream"])
def test_rejected_generation_requests_are_audited(tmp_path, engine, route):
    settings = make_settings(tmp_path)
    with running(settings, engine) as client:
        resp = client.post(route, json={"question": ""}, headers={"X-Request-ID": "bad-1", "X-Client-ID": "carol"})
        assert resp.status_code == 422
        assert client.get(f"/ingest/{'a' * 32}x").status_code == 422  # not a generation: not audited
    (record,) = audit_records(settings)
    assert (record["request_id"], record["client_id"], record["outcome"]) == ("bad-1", "carol", "invalid_request")


@pytest.mark.parametrize("status, body", [(429, {"detail": "slow down"}), (503, {"code": "engine_unavailable"})])
def test_engine_retry_after_is_passed_through(gateway, engine, status, body):
    engine.chat_status, engine.chat_body = status, body
    engine.chat_headers = {"Retry-After": "12"}
    resp = gateway.post("/query", json=QUESTION)
    assert resp.status_code == 503 and resp.headers["retry-after"] == "12"


def test_llm_model_is_known_from_startup(tmp_path, engine):
    settings = make_settings(tmp_path)
    with running(settings, engine) as client:
        client.post("/query", json=QUESTION)  # no /ready call first
    (record,) = audit_records(settings)
    assert record["llm_model"] == "fake-llm"


def test_uvicorn_logs_go_through_the_json_handler():
    import logging

    from rag_service.logging_setup import UVICORN_LOGGERS, configure_logging

    configure_logging("INFO")
    for name in UVICORN_LOGGERS:
        assert logging.getLogger(name).handlers == [] and logging.getLogger(name).propagate
