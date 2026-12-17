"""query_id pass-through and POST /feedback (document-assistant issue #152)."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.conftest import audit_records, make_settings, running
from tests.fake_engine import SOURCE, stream_lines

QUESTION = {"question": "What does the scaffold generate?"}
QUERY_ID = "0123456789abcdef0123456789abcdef"


def stream_events(client) -> list[dict]:
    resp = client.post("/query/stream", json=QUESTION)
    assert resp.status_code == 200
    return [json.loads(line[len("data: ") :]) for line in resp.text.splitlines() if line]


# ----------------------------------------------------------------------------- query_id


def test_query_passes_the_engine_query_id_through(gateway, engine):
    engine.chat_body = {**engine.chat_body, "query_id": QUERY_ID}
    assert gateway.post("/query", json=QUESTION).json()["query_id"] == QUERY_ID


@pytest.mark.parametrize("value", [None, 42, ""], ids=["null", "not-a-string", "missing"])
def test_query_id_is_null_without_a_usable_engine_id(gateway, engine, value):
    body = dict(engine.chat_body)
    if value == "":
        body.pop("query_id", None)
    else:
        body["query_id"] = value
    engine.chat_body = body
    assert gateway.post("/query", json=QUESTION).json()["query_id"] is None


def test_stream_passes_the_engine_query_id_through(gateway, engine):
    engine.stream_events = stream_lines(
        {"type": "token", "content": "a"}, {"type": "sources", "sources": [SOURCE], "query_id": QUERY_ID}, "[DONE]"
    )
    sources = [e for e in stream_events(gateway) if e["type"] == "sources"]
    assert sources[0]["query_id"] == QUERY_ID


def test_stream_query_id_is_null_when_the_engine_sends_none(gateway, engine):
    sources = [e for e in stream_events(gateway) if e["type"] == "sources"]
    assert sources[0]["query_id"] is None


# ----------------------------------------------------------------------------- POST /feedback


def test_feedback_is_forwarded_and_confirmed(gateway, engine):
    resp = gateway.post(
        "/feedback",
        json={"query_id": QUERY_ID, "rating": "down", "comment": "wrong page"},
        headers={"X-Request-ID": "fb-1", "X-Client-ID": "alice"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"query_id": QUERY_ID, "rating": "down", "outcome": "ok", "request_id": "fb-1"}
    forwarded = engine.last("/feedback")
    assert forwarded["json"] == {"query_id": QUERY_ID, "rating": "down", "comment": "wrong page"}
    assert forwarded["headers"]["x-request-id"] == "fb-1"


def test_feedback_without_a_comment_sends_none(gateway, engine):
    assert gateway.post("/feedback", json={"query_id": QUERY_ID, "rating": "up"}).status_code == 200
    assert engine.last("/feedback")["json"] == {"query_id": QUERY_ID, "rating": "up"}


@pytest.mark.parametrize(
    "status, body, expected_status, expected_code",
    [
        (404, {"detail": "Unknown query_id", "code": "unknown_query"}, 404, "not_found"),
        (503, {"detail": "Feedback capture is disabled", "code": "feedback_disabled"}, 503, "feedback_disabled"),
        (422, {"detail": "comment too long", "code": "invalid_request"}, 422, "invalid_request"),
        (500, {"detail": "x", "code": "engine_error"}, 502, "engine_error"),
        (401, {"detail": "no"}, 502, "engine_auth_failed"),
        (404, {"detail": "Not Found"}, 502, "engine_error"),
    ],
    ids=["unknown-query", "capture-off", "engine-422", "engine-500", "engine-auth", "engine-too-old"],
)
def test_feedback_engine_errors_are_mapped(gateway, engine, status, body, expected_status, expected_code):
    engine.feedback_status, engine.feedback_body = status, body
    resp = gateway.post("/feedback", json={"query_id": QUERY_ID, "rating": "up"})
    assert resp.status_code == expected_status
    assert resp.json()["code"] == expected_code
    assert set(resp.json()) == {"code", "message", "request_id"}


def test_capture_off_explains_itself(gateway, engine):
    engine.feedback_status, engine.feedback_body = 503, {"detail": "x", "code": "feedback_disabled"}
    message = gateway.post("/feedback", json={"query_id": QUERY_ID, "rating": "up"}).json()["message"]
    assert "does not capture queries" in message


def test_unexpected_engine_reply_is_an_engine_error(gateway, engine):
    engine.feedback_body = {"query_id": "someone-else", "rating": "up", "code": "ok"}
    resp = gateway.post("/feedback", json={"query_id": QUERY_ID, "rating": "up"})
    assert (resp.status_code, resp.json()["code"]) == (502, "engine_error")


@pytest.mark.parametrize(
    "body",
    [
        {"query_id": QUERY_ID, "rating": "meh"},
        {"rating": "up"},
        {"query_id": "", "rating": "up"},
        {"query_id": QUERY_ID, "rating": "up", "extra": 1},
    ],
    ids=["bad-rating", "no-id", "empty-id", "extra-field"],
)
def test_invalid_feedback_never_reaches_the_engine(gateway, engine, body):
    resp = gateway.post("/feedback", json=body)
    assert (resp.status_code, resp.json()["code"]) == (422, "invalid_request")
    assert not [r for r in engine.requests if r["path"] == "/feedback"]


def test_unreachable_engine(tmp_path):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    from rag_service.app import create_app
    from fastapi.testclient import TestClient

    app = create_app(make_settings(tmp_path), engine_transport=httpx.MockTransport(refuse))
    with TestClient(app) as client:
        resp = client.post("/feedback", json={"query_id": QUERY_ID, "rating": "up"})
    assert (resp.status_code, resp.json()["code"]) == (503, "engine_unavailable")


def test_feedback_is_not_audited(tmp_path, engine):
    settings = make_settings(tmp_path)
    with running(settings, engine) as client:
        client.post("/feedback", json={"query_id": QUERY_ID, "rating": "up"}, headers={"X-Request-ID": "fb-audit"})
    assert "fb-audit" not in {r["request_id"] for r in audit_records(settings)}
