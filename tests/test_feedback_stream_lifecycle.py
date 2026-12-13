"""Stream capture lifecycle at the ASGI level (specs/rag-feedback-loop R2.4–R2.7, AC 2 and 3).

The real ``/chat/stream`` route builds the response; the test calls it as an ASGI app with its
own ``receive``/``send`` under ASGI spec 2.3 and 2.4, like the probes recorded in the spec.
"""

import json
import sqlite3
import threading
import time
from unittest.mock import MagicMock, patch

import anyio
import anyio.to_thread
import pytest
from starlette.requests import ClientDisconnect

from src.api import deps
from src.api.query_capture import CapturingStreamingResponse, QueryCapture
from src.api.routes.chat import chat_stream
from src.api.routes.feedback import feedback
from src.api.schemas import ChatRequest, FeedbackRequest
from src.utils.feedback_store import (
    OUTCOME_ANSWERED,
    OUTCOME_ERROR,
    OUTCOME_INCOMPLETE,
    OUTCOME_NO_SOURCE,
    get_feedback_store,
)
from src.utils.metrics import get_metrics_collector

WAIT = 5.0
SPECS = ["2.3", "2.4"]
SOURCE = {
    "file": "alpha.txt",
    "page": None,
    "excerpt": "alpha",
    "chunk_id": "c-1",
    "search_type": "hybrid",
    "full_excerpt": "alpha is the first letter",
    "score": None,
    "score_type": None,
}


class TokenIter:
    """Mimics the orchestrator's tracking stream: verification runs in the step after the last token."""

    def __init__(self, tokens, metadata, block_at=None, fail_at=None):
        self.tokens = tokens
        self.metadata = metadata
        self.block_at = block_at
        self.fail_at = fail_at
        self.calls = 0
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.verification_ran = False
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        i = self.calls
        self.calls += 1
        if i == self.block_at:
            self.blocked.set()
            self.release.wait(WAIT)
        if i == self.fail_at:
            raise RuntimeError("llm broke")
        if i < len(self.tokens):
            return self.tokens[i]
        if i == len(self.tokens):
            self.verification_ran = True
            self.metadata["verification"] = {"verified": True, "unsupported_claims": []}
        raise StopIteration

    def close(self):
        self.closed = True


class FakeOrchestrator:
    def __init__(self, empty=False, **iter_kwargs):
        self.metadata = {}
        self.tokens = TokenIter(["Hel", "lo"], self.metadata, **iter_kwargs)
        self.empty = empty

    def run_stream(self, question, **kwargs):
        if self.empty:
            return None, iter([]), lambda: [], self.metadata
        return [object()], self.tokens, lambda: [SOURCE], self.metadata


class Spy:
    def __init__(self, monkeypatch):
        self.claims = 0
        self.finalizes = 0
        real_claim = QueryCapture._claim

        def claim(capture, outcome):
            won = real_claim(capture, outcome)
            self.claims += int(won)
            return won

        monkeypatch.setattr(QueryCapture, "_claim", claim)

    def watch_store(self, store, monkeypatch):
        real = store.enqueue_finalize

        def enqueue(query_id, fields):
            self.finalizes += 1
            return real(query_id, fields)

        monkeypatch.setattr(store, "enqueue_finalize", enqueue)


@pytest.fixture
def engine(feedback_enabled, monkeypatch):
    backend = MagicMock()
    backend.get_embedding_provenance.return_value = {"model_name": "m", "type": "huggingface"}
    deps._backend = backend
    deps._reranker = None
    store = get_feedback_store()
    spy = Spy(monkeypatch)
    spy.watch_store(store, monkeypatch)
    yield store, spy
    deps._backend = None


def build(orchestrator):
    with patch("src.api.routes.chat.get_orchestrator", return_value=orchestrator):
        return chat_stream(ChatRequest(question="what is alpha?"))


def run_asgi(response, spec, observer=None, disconnect_after_first_body=False, send_raises_after=None):
    """Drive ``response``; returns the decoded SSE payloads it sent."""
    sent = []
    disconnect = None

    async def main():
        nonlocal disconnect
        disconnect = anyio.Event()

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            body = message.get("body", b"")
            if send_raises_after is not None and len(sent) >= send_raises_after and body:
                raise OSError("connection reset")
            if body:
                sent.append(body.decode())
                if disconnect_after_first_body:
                    disconnect.set()

        async def call():
            try:
                await response({"type": "http", "asgi": {"spec_version": spec}}, receive, send)
            except ClientDisconnect:
                sent.append("<ClientDisconnect>")

        async with anyio.create_task_group() as tg:
            tg.start_soon(call)
            if observer is not None:
                tg.start_soon(observer, disconnect)

    anyio.run(main)
    return sent


def events(sent):
    out = []
    for chunk in sent:
        for line in chunk.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                out.append(json.loads(line.removeprefix("data: ")))
    return out


async def wait_until(predicate, timeout=WAIT):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        await anyio.sleep(0.01)


# ----------------------------------------------------------------------
# AC 2a, 2e: normal end states
# ----------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS)
def test_normal_completion_is_answered(engine, spec):
    store, spy = engine
    orchestrator = FakeOrchestrator()
    response = build(orchestrator)
    assert isinstance(response, CapturingStreamingResponse)
    sent = run_asgi(response, spec)
    assert sent[-1] == "data: [DONE]\n\n"
    query_id = response._capture.query_id
    sources_event = next(e for e in events(sent) if e["type"] == "sources")
    assert sources_event["query_id"] == query_id
    assert store.wait_idle(WAIT)
    row = store.get_query(query_id)
    assert row["outcome"] == OUTCOME_ANSWERED
    assert row["answer"] == "Hello"
    assert row["finalized_at"] is not None
    assert row["sources"] == [
        {
            "file": "alpha.txt",
            "page": None,
            "chunk_id": "c-1",
            "excerpt": "alpha is the first letter",
            "score": None,
            "score_type": None,
        }
    ]
    assert row["pipeline"]["verified"] is True
    assert orchestrator.tokens.verification_ran
    assert (spy.claims, spy.finalizes) == (1, 1)
    assert orchestrator.tokens.closed is False


@pytest.mark.parametrize("spec", SPECS)
def test_empty_result_stream_is_no_source(engine, spec):
    store, spy = engine
    response = build(FakeOrchestrator(empty=True))
    sent = run_asgi(response, spec)
    sources_event = next(e for e in events(sent) if e["type"] == "sources")
    assert sources_event == {"type": "sources", "sources": [], "query_id": response._capture.query_id}
    assert store.wait_idle(WAIT)
    assert store.get_query(response._capture.query_id)["outcome"] == OUTCOME_NO_SOURCE
    assert (spy.claims, spy.finalizes) == (1, 1)


# ----------------------------------------------------------------------
# AC 2b, 2c, 2d: early ends
# ----------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS)
def test_disconnect_mid_stream_is_incomplete(engine, spec):
    store, spy = engine
    orchestrator = FakeOrchestrator(block_at=1)

    async def observer(disconnect):
        await wait_until(orchestrator.tokens.blocked.is_set)
        disconnect.set()
        await wait_until(lambda: store.get_query(query_id)["finalized_at"] is not None)
        orchestrator.tokens.release.set()

    response = build(orchestrator)
    query_id = response._capture.query_id
    run_asgi(response, spec, observer=observer)
    row = store.get_query(query_id)
    assert row["outcome"] == OUTCOME_INCOMPLETE
    assert row["latency_ms"] is not None
    assert orchestrator.tokens.calls == 2
    assert not orchestrator.tokens.verification_ran
    assert orchestrator.tokens.closed
    assert (spy.claims, spy.finalizes) == (1, 1)


@pytest.mark.parametrize("spec", SPECS)
def test_disconnect_before_the_first_chunk_is_incomplete(engine, spec):
    store, spy = engine
    orchestrator = FakeOrchestrator(block_at=0)

    async def observer(disconnect):
        disconnect.set()
        await wait_until(lambda: store.get_query(query_id)["finalized_at"] is not None)
        orchestrator.tokens.release.set()

    response = build(orchestrator)
    query_id = response._capture.query_id
    sent = run_asgi(response, spec, observer=observer)
    assert not any("sources" in chunk for chunk in sent)
    assert store.get_query(query_id)["outcome"] == OUTCOME_INCOMPLETE
    assert orchestrator.tokens.calls <= 1
    assert (spy.claims, spy.finalizes) == (1, 1)


def test_send_failure_under_asgi_2_4_abandons_and_reraises_client_disconnect(engine):
    store, spy = engine
    orchestrator = FakeOrchestrator()
    response = build(orchestrator)
    sent = run_asgi(response, "2.4", send_raises_after=1)
    assert sent[-1] == "<ClientDisconnect>"
    assert store.wait_idle(WAIT)
    assert store.get_query(response._capture.query_id)["outcome"] == OUTCOME_INCOMPLETE
    assert (spy.claims, spy.finalizes) == (1, 1)


@pytest.mark.parametrize("spec", SPECS)
def test_generator_error_is_recorded_with_its_code(engine, spec):
    store, spy = engine
    response = build(FakeOrchestrator(fail_at=1))
    sent = run_asgi(response, spec)
    assert events(sent)[-1] == {"type": "error", "detail": "Internal server error", "code": "engine_error"}
    assert store.wait_idle(WAIT)
    row = store.get_query(response._capture.query_id)
    assert (row["outcome"], row["error_code"], row["answer"]) == (OUTCOME_ERROR, "engine_error", "Hel")
    assert (spy.claims, spy.finalizes) == (1, 1)


# ----------------------------------------------------------------------
# AC 2f, 2g: blocked next(), saturated worker pool
# ----------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("saturate", [False, True], ids=["blocked-next", "saturated-pool"])
def test_disconnect_during_a_blocked_next_finalizes_before_it_returns(engine, spec, saturate):
    store, spy = engine
    orchestrator = FakeOrchestrator(block_at=1)
    seen = {}

    async def observer(disconnect):
        if saturate:
            # The blocked token read holds the only worker: nothing else can get one.
            anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        await wait_until(orchestrator.tokens.blocked.is_set)
        disconnect.set()
        await wait_until(lambda: store.get_query(query_id)["finalized_at"] is not None)
        seen["calls"] = orchestrator.tokens.calls
        seen["cancelled"] = response._capture.cancelled.is_set()
        seen["still_blocked"] = not orchestrator.tokens.release.is_set()
        if saturate:
            seen["borrowed"] = anyio.to_thread.current_default_thread_limiter().borrowed_tokens
        orchestrator.tokens.release.set()

    response = build(orchestrator)
    query_id = response._capture.query_id
    run_asgi(response, spec, observer=observer)

    assert seen["still_blocked"] and seen["cancelled"]
    if saturate:
        assert seen["borrowed"] == 1
    assert store.get_query(query_id)["outcome"] == OUTCOME_INCOMPLETE
    assert orchestrator.tokens.calls == seen["calls"] == 2  # no next() after the in-flight one
    assert not orchestrator.tokens.verification_ran
    assert (spy.claims, spy.finalizes) == (1, 1)


@pytest.mark.parametrize("spec", SPECS)
def test_disconnect_after_the_last_token_does_not_start_verification(engine, spec):
    store, spy = engine
    orchestrator = FakeOrchestrator()
    orchestrator.tokens.block_at = 1  # the last token's read

    async def observer(disconnect):
        await wait_until(orchestrator.tokens.blocked.is_set)
        disconnect.set()
        await wait_until(lambda: store.get_query(query_id)["finalized_at"] is not None)
        orchestrator.tokens.release.set()

    response = build(orchestrator)
    query_id = response._capture.query_id
    run_asgi(response, spec, observer=observer)
    assert orchestrator.tokens.calls == 2
    assert not orchestrator.tokens.verification_ran
    assert store.get_query(query_id)["outcome"] == OUTCOME_INCOMPLETE


# ----------------------------------------------------------------------
# AC 2h: delayed, failed and dropped writes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS)
def test_delayed_write_does_not_delay_the_claim_or_allow_new_steps(engine, spec):
    store, spy = engine
    orchestrator = FakeOrchestrator(block_at=1)
    writer_gate = threading.Event()
    writer_busy = threading.Event()
    seen = {}

    def slow_write():
        writer_busy.set()
        writer_gate.wait(WAIT)

    async def observer(disconnect):
        await wait_until(orchestrator.tokens.blocked.is_set)
        store._writer.submit(slow_write)
        await wait_until(writer_busy.is_set)
        disconnect.set()
        await wait_until(lambda: response._capture.claimed_outcome is not None, timeout=1.0)
        seen["claimed"] = response._capture.claimed_outcome
        seen["cancelled"] = response._capture.cancelled.is_set()
        seen["row_while_delayed"] = store.get_query(query_id)["finalized_at"]
        orchestrator.tokens.release.set()
        await anyio.sleep(0.2)
        seen["calls_while_delayed"] = orchestrator.tokens.calls
        writer_gate.set()

    response = build(orchestrator)
    query_id = response._capture.query_id
    run_asgi(response, spec, observer=observer)
    assert seen["claimed"] == OUTCOME_INCOMPLETE and seen["cancelled"]
    assert seen["row_while_delayed"] is None
    assert seen["calls_while_delayed"] == 2
    assert store.wait_idle(WAIT)
    assert store.get_query(query_id)["finalized_at"] is not None
    assert (spy.claims, spy.finalizes) == (1, 1)


@pytest.mark.parametrize("failure", ["failed-update", "full-queue"])
def test_lost_finalization_leaves_the_row_incomplete_and_is_counted(engine, failure, monkeypatch):
    store, spy = engine
    before = get_metrics_collector().get_stats()["feedback_write_errors"]
    writer_gate = threading.Event()
    if failure == "failed-update":
        real_connect = store._connect

        def failing_connect():
            if threading.current_thread().name == "feedback-writer":
                raise sqlite3.OperationalError("disk I/O error")
            return real_connect()

        monkeypatch.setattr(store, "_connect", failing_connect)
    else:
        # Occupy the writer (and wait until it runs), then fill the queue to its configured size.
        writer_busy = threading.Event()
        store._writer.submit(lambda: writer_busy.set() or writer_gate.wait(WAIT))
        assert writer_busy.wait(WAIT)
        while store._writer.submit(lambda: None):
            pass
        before = get_metrics_collector().get_stats()["feedback_write_errors"]

    response = build(FakeOrchestrator())
    run_asgi(response, "2.3")
    writer_gate.set()
    assert store.wait_idle(WAIT)
    row = store.get_query(response._capture.query_id)
    assert (row["outcome"], row["finalized_at"]) == (OUTCOME_INCOMPLETE, None)
    assert get_metrics_collector().get_stats()["feedback_write_errors"] == before + 1
    assert (spy.claims, spy.finalizes) == (1, 1)


# ----------------------------------------------------------------------
# AC 3: feedback before the stream ends; failed pending insert
# ----------------------------------------------------------------------


def test_feedback_for_a_stream_still_running_succeeds(engine):
    store, _ = engine
    orchestrator = FakeOrchestrator(block_at=1)
    results = {}

    async def observer(disconnect):
        await wait_until(orchestrator.tokens.blocked.is_set)
        results["feedback"] = feedback(FeedbackRequest(query_id=query_id, rating="up"))
        orchestrator.tokens.release.set()

    response = build(orchestrator)
    query_id = response._capture.query_id
    run_asgi(response, "2.3", observer=observer)
    assert results["feedback"].code == "ok"
    assert store.wait_idle(WAIT)
    row = store.get_query(query_id)
    assert (row["outcome"], row["feedback"]["rating"]) == (OUTCOME_ANSWERED, "up")


def test_failed_pending_insert_sends_a_null_query_id_and_an_unchanged_stream(engine, monkeypatch):
    store, spy = engine
    before = get_metrics_collector().get_stats()["feedback_write_errors"]
    monkeypatch.setattr(store, "insert_query", MagicMock(side_effect=sqlite3.OperationalError("locked")))
    response = build(FakeOrchestrator())
    sent = run_asgi(response, "2.3")
    payloads = events(sent)
    assert [e["type"] for e in payloads] == ["token", "token", "sources", "verification"]
    assert payloads[2]["query_id"] is None
    assert sent[-1] == "data: [DONE]\n\n"
    assert get_metrics_collector().get_stats()["feedback_write_errors"] == before + 1
    assert (spy.claims, spy.finalizes) == (1, 0)


# ----------------------------------------------------------------------
# R2.8: a failing persistence step never changes the stream
# ----------------------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS)
def test_failing_final_write_leaves_the_stream_unchanged(engine, spec, monkeypatch):
    store, _ = engine
    before = get_metrics_collector().get_stats()["feedback_write_errors"]
    monkeypatch.setattr(store, "enqueue_finalize", MagicMock(side_effect=RuntimeError("queue broke")))
    response = build(FakeOrchestrator())
    sent = run_asgi(response, spec)
    assert [e["type"] for e in events(sent)] == ["token", "token", "sources", "verification"]
    assert sent[-1] == "data: [DONE]\n\n"
    assert response._capture.claimed_outcome == OUTCOME_ANSWERED
    assert get_metrics_collector().get_stats()["feedback_write_errors"] == before + 1
    assert store.get_query(response._capture.query_id)["outcome"] == OUTCOME_INCOMPLETE


def test_failing_abandon_write_does_not_raise_from_the_response(engine, monkeypatch):
    store, _ = engine
    orchestrator = FakeOrchestrator(block_at=1)
    monkeypatch.setattr(store, "enqueue_finalize", MagicMock(side_effect=RuntimeError("queue broke")))

    async def observer(disconnect):
        await wait_until(orchestrator.tokens.blocked.is_set)
        disconnect.set()
        await wait_until(lambda: response._capture.claimed_outcome is not None)
        orchestrator.tokens.release.set()

    response = build(orchestrator)
    sent = run_asgi(response, "2.3", observer=observer)
    assert "<ClientDisconnect>" not in sent
    assert response._capture.claimed_outcome == OUTCOME_INCOMPLETE
    assert orchestrator.tokens.calls == 2
