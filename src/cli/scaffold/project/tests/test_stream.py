"""/query/stream: the R4.13 state machine, the before-/after-200 boundary, and client_stream.py."""

from __future__ import annotations

import asyncio
import json

import httpx
import httpx2
import pytest

from client_stream import StreamHTTPError, StreamProtocolError, stream_query
from rag_service_client import Client
from rag_service_client.models import DoneEvent, ErrorEvent, QueryRequest, SourcesEvent, TokenEvent
from tests.conftest import audit_records, make_settings, running
from tests.fake_engine import OK_STREAM, SOURCE, sse, stream_lines

QUESTION = {"question": "What does the scaffold generate?"}
TOKEN = {"type": "token", "content": "a"}
SOURCES = {"type": "sources", "sources": [SOURCE]}
METADATA = {"type": "metadata", "data": {}}
VERIFICATION = {"type": "verification", "result": {"verified": True}}
ENGINE_ERROR = {"type": "error", "detail": "Internal server error", "code": "llm_timeout"}


def gateway_events(client, lines):
    resp = client.post("/query/stream", json=QUESTION)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[len("data: ") :]) for line in resp.text.splitlines() if line]
    return events


def types(events):
    return [e["type"] for e in events]


def assert_gateway_grammar(events):
    """token* (sources done | error), sources/done at most once, nothing after done or error."""
    kinds = types(events)
    tail_start = next((i for i, k in enumerate(kinds) if k != "token"), len(kinds))
    assert kinds[tail_start:] in (["sources", "done"], ["error"])


@pytest.mark.parametrize(
    "engine_lines, expected_types, expected_code",
    [
        # STREAMING: token forwarded; sources held; [DONE] after sources emits sources then done.
        (OK_STREAM, ["token", "token", "sources", "done"], None),
        (stream_lines(SOURCES, "[DONE]"), ["sources", "done"], None),
        # GOT_SOURCES: verification / metadata dropped.
        (stream_lines(TOKEN, SOURCES, VERIFICATION, METADATA, "[DONE]"), ["token", "sources", "done"], None),
        # error in either state: mapped error, stop; held sources never sent.
        (stream_lines(TOKEN, ENGINE_ERROR, TOKEN), ["token", "error"], "llm_timeout"),
        (stream_lines(TOKEN, SOURCES, ENGINE_ERROR), ["token", "error"], "llm_timeout"),
        # unknown event types: dropped in both states.
        (
            stream_lines({"type": "telemetry"}, TOKEN, SOURCES, {"type": "x"}, "[DONE]"),
            ["token", "sources", "done"],
            None,
        ),
        # violations → one engine_error.
        (stream_lines(TOKEN, SOURCES, TOKEN, "[DONE]"), ["token", "error"], "engine_error"),
        (stream_lines(SOURCES, SOURCES, "[DONE]"), ["error"], "engine_error"),
        (stream_lines(TOKEN, METADATA, SOURCES, "[DONE]"), ["token", "error"], "engine_error"),
        (stream_lines(TOKEN, VERIFICATION), ["token", "error"], "engine_error"),
        (stream_lines(TOKEN, "[DONE]"), ["token", "error"], "engine_error"),
        ([sse("{not json")], ["error"], "engine_error"),
        (stream_lines({"no": "type"}), ["error"], "engine_error"),
        (stream_lines({"type": "token"}), ["error"], "engine_error"),
        (stream_lines({"type": "sources", "sources": [{"page": 1}]}), ["error"], "engine_error"),
        (stream_lines(TOKEN, SOURCES, "{bad"), ["token", "error"], "engine_error"),
        (["garbage line\n\n"], ["error"], "engine_error"),
        # EOF: in STREAMING and in GOT_SOURCES (no [DONE]).
        (stream_lines(TOKEN), ["token", "error"], "engine_error"),
        (stream_lines(TOKEN, SOURCES), ["token", "error"], "engine_error"),
        ([], ["error"], "engine_error"),
    ],
)
def test_engine_stream_table(gateway, engine, engine_lines, expected_types, expected_code):
    engine.stream_events = engine_lines
    events = gateway_events(gateway, None)
    assert types(events) == expected_types
    assert_gateway_grammar(events)
    if expected_code:
        assert events[-1]["code"] == expected_code
        assert set(events[-1]) == {"type", "code", "message", "request_id"}
    else:
        assert events[-1]["outcome"] == "ok"


def test_sources_event_has_the_query_shape(gateway):
    events = gateway_events(gateway, None)
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    query_sources = gateway.post("/query", json=QUESTION).json()["sources"]
    assert sources == query_sources


def test_empty_retrieval_stream(gateway, engine):
    engine.stream_events = stream_lines(
        {"type": "token", "content": "No relevant documents."}, {"type": "sources", "sources": []}, "[DONE]"
    )
    assert gateway_events(gateway, None)[-1]["outcome"] == "empty_retrieval"


@pytest.mark.parametrize(
    "status, body, expected_status, expected_code",
    [
        (500, {"code": "llm_timeout"}, 504, "llm_timeout"),
        (503, {"code": "engine_unavailable"}, 503, "engine_unavailable"),
        (422, {"code": "conflicting_history"}, 422, "invalid_request"),
        (401, {"detail": "no"}, 502, "engine_auth_failed"),
    ],
)
def test_engine_non_200_before_the_stream_is_an_http_error(
    gateway, engine, status, body, expected_status, expected_code
):
    engine.stream_status, engine.stream_body = status, body
    resp = gateway.post("/query/stream", json=QUESTION)
    assert resp.status_code == expected_status
    assert resp.json()["code"] == expected_code


def test_validation_before_the_stream_is_an_http_error(gateway):
    resp = gateway.post("/query/stream", json={"question": ""})
    assert resp.status_code == 422 and resp.json()["code"] == "invalid_request"


def test_stream_forwards_history_without_use_history(gateway, engine):
    history = [{"role": "user", "content": "earlier"}]
    gateway.post("/query/stream", json={**QUESTION, "history": history})
    sent = engine.last("/chat/stream")["json"]
    assert sent == {**QUESTION, "history": history, "score_sources": True}


def test_stream_audit_outcomes(tmp_path, engine):
    settings = make_settings(tmp_path)
    with running(settings, engine) as client:
        client.post("/query/stream", json=QUESTION, headers={"X-Request-ID": "s-ok"})
        engine.stream_events = stream_lines(TOKEN, ENGINE_ERROR)
        client.post("/query/stream", json=QUESTION, headers={"X-Request-ID": "s-err"})
        engine.stream_status, engine.stream_body = 500, {"code": "embedding_failure"}
        client.post("/query/stream", json=QUESTION, headers={"X-Request-ID": "s-before"})
    records = {r["request_id"]: r for r in audit_records(settings)}
    assert records["s-ok"]["outcome"] == "ok" and records["s-ok"]["source_ids"] == ["guide.md"]
    assert records["s-err"]["outcome"] == "llm_timeout"
    assert records["s-before"]["outcome"] == "embedding_failure"


class _HangingStream(httpx.AsyncByteStream):
    """An engine stream that sends one token and then never finishes."""

    def __init__(self, started: "asyncio.Event", closed: "asyncio.Event"):
        self.started, self.closed = started, closed

    async def __aiter__(self):
        yield sse(TOKEN).encode()
        self.started.set()
        await asyncio.sleep(3600)
        yield b""  # pragma: no cover

    async def aclose(self) -> None:
        self.closed.set()


def test_client_disconnect_closes_the_engine_stream_and_is_audited(tmp_path):
    """The client goes away mid-stream: the engine request is closed and the audit says so."""
    from rag_service.app import create_app

    settings = make_settings(tmp_path)

    async def scenario() -> bool:
        started, closed = asyncio.Event(), asyncio.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/chat/stream":
                return httpx.Response(200, stream=_HangingStream(started, closed))
            return httpx.Response(200, json={"contract_version": 1, "llm_model": "fake-llm"})

        app = create_app(settings, engine_transport=httpx.MockTransport(handler))
        body = json.dumps(QUESTION).encode()
        state = {"sent": False}

        async def receive():
            if not state["sent"]:
                state["sent"] = True
                return {"type": "http.request", "body": body, "more_body": False}
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/query/stream",
            "raw_path": b"/query/stream",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"x-request-id", b"s-gone")],
            "client": ("test", 1),
            "server": ("test", 80),
        }
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send), timeout=10)
        return closed.is_set()

    assert asyncio.run(scenario()) is True
    records = {r["request_id"]: r for r in audit_records(settings)}
    assert records["s-gone"]["outcome"] == "client_disconnected"


# -- client_stream.py ------------------------------------------------------------


class _StreamTransport(httpx2.BaseTransport):
    """Answers /query/stream with a fixed status and body."""

    def __init__(self, status: int, body: bytes, content_type: str = "text/event-stream"):
        self.status, self.body, self.content_type = status, body, content_type
        self.closed = False

    def handle_request(self, request):
        return httpx2.Response(self.status, content=self.body, headers={"content-type": self.content_type})


def client_for(status: int, lines: list[str]) -> Client:
    body = "".join(lines).encode()
    return Client(base_url="http://gateway.test", httpx_args={"transport": _StreamTransport(status, body)})


def gw(*events):
    return [sse(e) for e in events]


GW_TOKEN = {"type": "token", "content": "a"}
GW_SOURCES = {"type": "sources", "sources": []}
GW_DONE = {"type": "done", "outcome": "empty_retrieval", "request_id": "r"}
GW_ERROR = {"type": "error", "code": "llm_timeout", "message": "m", "request_id": "r"}


def test_client_stream_yields_typed_events():
    events = list(stream_query(client_for(200, gw(GW_TOKEN, GW_SOURCES, GW_DONE)), QueryRequest(question="q")))
    assert [type(e) for e in events] == [TokenEvent, SourcesEvent, DoneEvent]


def test_client_stream_stops_after_error_and_after_done():
    events = list(stream_query(client_for(200, gw(GW_TOKEN, GW_ERROR, GW_TOKEN)), QueryRequest(question="q")))
    assert [type(e) for e in events] == [TokenEvent, ErrorEvent]
    events = list(stream_query(client_for(200, gw(GW_SOURCES, GW_DONE, GW_TOKEN)), QueryRequest(question="q")))
    assert [type(e) for e in events] == [SourcesEvent, DoneEvent]


@pytest.mark.parametrize(
    "lines",
    [
        gw(GW_SOURCES, GW_TOKEN, GW_DONE),  # token after sources
        gw(GW_SOURCES, GW_SOURCES, GW_DONE),  # second sources
        gw(GW_TOKEN, GW_DONE),  # done without sources
        gw(GW_TOKEN),  # EOF before done or error
        gw(GW_TOKEN, GW_SOURCES),  # EOF after sources
        [sse("{bad json")],  # malformed
        gw({"type": "token"}),  # missing field
        gw({"type": "mystery"}),  # unknown type
    ],
)
def test_client_stream_protocol_violations(lines):
    with pytest.raises(StreamProtocolError):
        list(stream_query(client_for(200, lines), QueryRequest(question="q")))


def test_client_stream_http_errors():
    body = json.dumps({"code": "engine_unavailable", "message": "down", "request_id": "r"})
    with pytest.raises(StreamHTTPError) as exc:
        list(stream_query(client_for(503, [body]), QueryRequest(question="q")))
    assert exc.value.status_code == 503 and exc.value.error is not None
    assert exc.value.error.code.value == "engine_unavailable"

    with pytest.raises(StreamHTTPError) as exc:
        list(stream_query(client_for(502, ["<html>bad gateway</html>"]), QueryRequest(question="q")))
    assert exc.value.status_code == 502 and exc.value.error is None


class _BrokenBody(httpx.AsyncByteStream):
    async def __aiter__(self):
        raise httpx.ReadError("connection reset while reading the error body")
        yield b""  # pragma: no cover

    async def aclose(self) -> None:
        pass


def test_unreadable_engine_error_body_is_a_mapped_error(tmp_path):
    from fastapi.testclient import TestClient

    from rag_service.app import create_app

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/stream":
            return httpx.Response(500, stream=_BrokenBody())
        return httpx.Response(200, json={"contract_version": 1, "llm_model": "fake-llm"})

    settings = make_settings(tmp_path)
    with TestClient(create_app(settings, engine_transport=httpx.MockTransport(handler))) as client:
        resp = client.post("/query/stream", json=QUESTION, headers={"X-Request-ID": "broken-1"})
    assert resp.status_code == 503 and resp.json()["code"] == "engine_unavailable"
    assert resp.json()["request_id"] == "broken-1"
    assert audit_records(settings)[0]["outcome"] == "engine_unavailable"
