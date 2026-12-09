"""POST /ingest admission and the job lifecycle (spec R4.12; SC9, SC13, SC18)."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
import uvicorn

from rag_service import upload as upload_module
from rag_service.app import create_app
from tests.conftest import make_settings, running, spool_entries, wait_for
from tests.fake_engine import FakeEngine

BOUNDARY = "testboundary123"
CONTENT_TYPE = f"multipart/form-data; boundary={BOUNDARY}"
TERMINAL = {"succeeded", "failed", "cancelled"}


def part(name: str, content: bytes, filename: Optional[str] = None, extra: bytes = b"") -> bytes:
    disposition = f'form-data; name="{name}"'
    if filename is not None:
        disposition += f'; filename="{filename}"'
    head = f"--{BOUNDARY}\r\nContent-Disposition: {disposition}\r\n".encode() + extra
    return head + b"\r\n" + content + b"\r\n"


def body(*parts: bytes, close: bool = True) -> bytes:
    return b"".join(parts) + (f"--{BOUNDARY}--\r\n".encode() if close else b"")


def file_part(filename: str = "notes.txt", content: bytes = b"hello world") -> bytes:
    return part("files", content, filename)


def strategy_part(value: str = "replace") -> bytes:
    return part("duplicate_strategy", value.encode())


def post(client, data: bytes, client_id: str = "alice", content_type: str = CONTENT_TYPE):
    return client.post("/ingest", content=data, headers={"content-type": content_type, "X-Client-ID": client_id})


def wait_terminal(client, job_id: str, client_id: str = "alice") -> dict[str, Any]:
    result: dict[str, Any] = {}

    def done() -> bool:
        result.update(client.get(f"/ingest/{job_id}", headers={"X-Client-ID": client_id}).json())
        return result.get("status") in TERMINAL

    wait_for(done)
    return result


def jobs_of(client):
    return client.app.state.gateway.jobs


def assert_clean(client, settings) -> None:
    """No admission directory left and no reservation held."""
    assert not [e for e in spool_entries(settings) if e.startswith("admission-")]
    assert jobs_of(client).stats()["in_admission"] == 0


# -- job lifecycle (SC9) ---------------------------------------------------------


def test_upload_becomes_a_job_that_succeeds(gateway, engine, settings):
    resp = post(gateway, body(file_part("guide.md", b"# Guide\ntext"), strategy_part("skip")))
    assert resp.status_code == 202
    accepted = resp.json()
    assert accepted["status"] == "queued" and len(accepted["job_id"]) == 32
    job = wait_terminal(gateway, accepted["job_id"])
    assert job["status"] == "succeeded" and job["document_count"] == 3 and job["file_count"] == 1
    sent = engine.last("/ingest")
    assert sent["files"] == [{"filename": "guide.md", "content": "# Guide\ntext"}]
    assert sent["duplicate_strategy"] == "skip"
    wait_for(lambda: spool_entries(settings) == [])


def test_duplicates_fail_the_job_with_their_names(gateway, engine):
    engine.ingest_body = {
        "message": "1 file(s) already exist",
        "duplicates": [{"filename": "notes.txt", "existing_chunk_count": 2}],
        "collection_name": "c",
        "code": "duplicate_documents",
    }
    job = wait_terminal(gateway, post(gateway, body(file_part())).json()["job_id"])
    assert job["status"] == "failed" and job["error_code"] == "duplicate_documents"
    assert job["duplicate_filenames"] == ["notes.txt"]


@pytest.mark.parametrize(
    "status, payload, code",
    [
        (500, {"detail": "x", "code": "ingest_failed"}, "engine_error"),
        (400, {"detail": "x", "code": "unsupported_file_type"}, "invalid_corpus"),
        (503, None, "engine_unavailable"),
    ],
)
def test_engine_failures_fail_the_job(gateway, engine, status, payload, code):
    engine.ingest_status, engine.ingest_body = status, payload
    job = wait_terminal(gateway, post(gateway, body(file_part())).json()["job_id"])
    assert job["status"] == "failed" and job["error_code"] == code


def test_jobs_are_private_to_their_client(gateway):
    job_id = post(gateway, body(file_part()), client_id="alice").json()["job_id"]
    for method in ("get", "delete"):
        resp = getattr(gateway, method)(f"/ingest/{job_id}", headers={"X-Client-ID": "mallory"})
        assert resp.status_code == 404 and resp.json()["code"] == "not_found"
    anonymous = gateway.get(f"/ingest/{job_id}")
    assert anonymous.status_code == 404


def test_unknown_and_malformed_job_ids(gateway):
    assert gateway.get(f"/ingest/{'a' * 32}").json()["code"] == "not_found"
    resp = gateway.get("/ingest/not-a-job-id")
    assert resp.status_code == 422 and resp.json()["code"] == "invalid_request"


@contextmanager
def gated(engine: FakeEngine, client) -> Iterator[asyncio.Event]:
    """Hold the engine's /ingest until released, so a job stays `running`."""
    loop_event: dict[str, asyncio.Event] = {}

    async def make() -> None:
        loop_event["gate"] = asyncio.Event()
        loop_event["started"] = asyncio.Event()

    client.portal.call(make)
    engine.ingest_gate, engine.ingest_started = loop_event["gate"], loop_event["started"]
    try:
        yield loop_event["gate"]
    finally:
        client.portal.call(lambda: _set(loop_event["gate"]))


async def _set(event: asyncio.Event) -> None:
    event.set()


def test_cancel_queued_running_and_terminal(gateway, engine, settings):
    with gated(engine, gateway):
        running_id = post(gateway, body(file_part("a.txt"))).json()["job_id"]
        wait_for(
            lambda: gateway.get(f"/ingest/{running_id}", headers={"X-Client-ID": "alice"}).json()["status"] == "running"
        )
        queued_id = post(gateway, body(file_part("b.txt"))).json()["job_id"]

        resp = gateway.delete(f"/ingest/{running_id}", headers={"X-Client-ID": "alice"})
        assert resp.status_code == 409 and resp.json()["code"] == "job_running"

        resp = gateway.delete(f"/ingest/{queued_id}", headers={"X-Client-ID": "alice"})
        assert resp.status_code == 200 and resp.json()["status"] == "cancelled"
        assert not any(queued_id in entry for entry in spool_entries(settings))
    assert wait_terminal(gateway, running_id)["status"] == "succeeded"
    again = gateway.delete(f"/ingest/{queued_id}", headers={"X-Client-ID": "alice"})
    assert again.status_code == 200 and again.json()["status"] == "cancelled"  # idempotent
    done = gateway.delete(f"/ingest/{running_id}", headers={"X-Client-ID": "alice"})
    assert done.status_code == 200 and done.json()["status"] == "succeeded"  # terminal: no change


def test_queue_full_is_429_with_retry_after(tmp_path, engine):
    settings = make_settings(tmp_path, ingest={"max_pending_jobs": 1, "retry_after_seconds": 7})
    with running(settings, engine) as client, gated(engine, client):
        first = post(client, body(file_part()))
        assert first.status_code == 202
        resp = post(client, body(file_part("other.txt")))
        assert resp.status_code == 429 and resp.json()["code"] == "ingest_queue_full"
        assert resp.headers["retry-after"] == "7"
        assert_clean(client, settings)


def test_retention_and_eviction(tmp_path, engine):
    settings = make_settings(tmp_path, ingest={"max_finished_jobs": 1})
    with running(settings, engine) as client:
        first = post(client, body(file_part("a.txt"))).json()["job_id"]
        wait_terminal(client, first)
        second = post(client, body(file_part("b.txt"))).json()["job_id"]
        wait_terminal(client, second)
        assert client.get(f"/ingest/{first}", headers={"X-Client-ID": "alice"}).status_code == 404
        assert client.get(f"/ingest/{second}", headers={"X-Client-ID": "alice"}).status_code == 200

    settings = make_settings(tmp_path / "expiry", ingest={"retention_seconds": 0.05})
    (tmp_path / "expiry").mkdir()
    with running(settings, engine) as client:
        job_id = post(client, body(file_part())).json()["job_id"]
        wait_terminal(client, job_id)
        time.sleep(0.1)
        assert client.get(f"/ingest/{job_id}", headers={"X-Client-ID": "alice"}).status_code == 404


def test_shutdown_interrupts_running_and_queued_jobs(tmp_path, engine):
    settings = make_settings(tmp_path, ingest={"shutdown_grace_seconds": 0.2})
    with running(settings, engine) as client:
        gate_cm = gated(engine, client)
        gate_cm.__enter__()
        running_id = post(client, body(file_part("a.txt"))).json()["job_id"]
        wait_for(
            lambda: client.get(f"/ingest/{running_id}", headers={"X-Client-ID": "alice"}).json()["status"] == "running"
        )
        queued_id = post(client, body(file_part("b.txt"))).json()["job_id"]
        store = jobs_of(client)
    jobs = store._jobs
    assert (jobs[running_id].status, jobs[running_id].error_code) == ("failed", "interrupted")
    assert (jobs[queued_id].status, jobs[queued_id].error_code) == ("failed", "interrupted")
    assert spool_entries(settings) == []


def test_uploads_are_refused_during_shutdown(gateway, settings):
    gateway.app.state.gateway.begin_shutdown()
    resp = post(gateway, body(file_part()))
    assert resp.status_code == 503 and resp.json()["code"] == "shutting_down"


def test_startup_removes_leftover_service_directories(tmp_path, engine):
    settings = make_settings(tmp_path)
    with running(settings, engine):
        pass
    spool = Path(settings.ingest.spool_dir)
    (spool / f"job-{'a' * 32}").mkdir()
    (spool / f"admission-{'b' * 32}").mkdir()
    (spool / "unrelated.txt").write_text("keep")
    with running(settings, engine):
        assert spool_entries(settings) == ["unrelated.txt"]


# -- admission limits and filenames (SC9, SC13) ----------------------------------


@pytest.fixture
def small(tmp_path, engine):
    settings = make_settings(
        tmp_path,
        ingest={"max_file_bytes": 100, "max_job_bytes": 150, "max_files_per_job": 2, "max_request_bytes": 2000},
    )
    with running(settings, engine) as client:
        yield client, settings


@pytest.mark.parametrize(
    "data, status, code",
    [
        (body(file_part(content=b"x" * 101)), 413, "invalid_corpus"),
        (body(file_part("a.txt", b"x" * 80), file_part("b.txt", b"x" * 80)), 413, "invalid_corpus"),
        (body(file_part("a.txt"), file_part("b.txt"), file_part("c.txt")), 422, "invalid_corpus"),
        (body(file_part("tool.exe")), 422, "invalid_corpus"),
        (body(file_part("noextension")), 422, "invalid_corpus"),
        (body(file_part("ok.txt"), file_part("bad.exe")), 422, "invalid_corpus"),  # a later file is invalid
    ],
)
def test_admission_limits(small, data, status, code):
    client, settings = small
    resp = post(client, data)
    assert resp.status_code == status and resp.json()["code"] == code
    assert_clean(client, settings)


@pytest.mark.parametrize(
    "filename",
    [
        "../../outside.txt",
        "/etc/passwd.txt",
        "C:\\x.txt",
        "a\\b.txt",
        "nul\x00byte.txt",
        "ctrl\x07.txt",
        ".",
        "..",
        "",
        "x" * 252 + ".txt",
    ],
)
def test_unsafe_filenames_are_rejected(small, tmp_path, filename):
    client, settings = small
    resp = post(client, body(part("files", b"payload", filename)))
    assert resp.status_code == 422 and resp.json()["code"] == "invalid_corpus"
    assert_clean(client, settings)
    assert not any(p.name == "outside.txt" for p in tmp_path.parent.rglob("outside.txt"))


def test_duplicate_filenames_are_rejected(small):
    client, settings = small
    resp = post(client, body(file_part("same.txt"), file_part("same.txt")))
    assert resp.status_code == 422 and resp.json()["code"] == "invalid_corpus"
    assert_clean(client, settings)


def test_stored_names_are_server_generated(gateway, engine, settings, monkeypatch):
    stored: list[str] = []
    real_promote = jobs_of(gateway).promote

    def spy(reservation, directory, files, client_id, strategy):
        stored.extend(sorted(p.name for p in Path(directory).iterdir()))
        return real_promote(reservation, directory, files, client_id, strategy)

    monkeypatch.setattr(jobs_of(gateway), "promote", spy)
    post(gateway, body(file_part("first.txt"), file_part("second.md")))
    assert stored == ["file-0", "file-1"]


def test_disk_error_cleans_up(tmp_path, engine, monkeypatch):
    settings = make_settings(tmp_path)

    def failing_write(fd, data):
        raise OSError("No space left on device")

    monkeypatch.setattr(upload_module, "_os_write", failing_write)
    app = create_app(settings, engine_transport=engine.transport())
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as client:
        assert post(client, body(file_part())).status_code == 500
        assert_clean(client, settings)


# -- request bounds, in process (SC18) -------------------------------------------


@asynccontextmanager
async def in_process(settings, engine) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    app = create_app(settings, engine_transport=engine.transport())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
            yield client, app.state.gateway


async def chunked(
    data: bytes, size: int = 64, delay: float = 0.0, stall_after: Optional[int] = None, stall: float = 0.0
):
    for index, start in enumerate(range(0, len(data), size)):
        if stall_after is not None and index == stall_after:
            await asyncio.sleep(stall)
        if delay:
            await asyncio.sleep(delay)
        yield data[start : start + size]


def bounded(tmp_path, **ingest):
    defaults = {"max_request_bytes": 4000, "max_part_header_bytes": 300, "max_field_bytes": 16, "max_files_per_job": 1}
    return make_settings(tmp_path, ingest={**defaults, **ingest})


def assert_state_clean(state, settings) -> None:
    assert not [e for e in spool_entries(settings) if e.startswith("admission-")]
    assert state.jobs.stats()["in_admission"] == 0


@pytest.mark.parametrize(
    "content_type, payload, status, code",
    [
        (CONTENT_TYPE, chunked(body(file_part(content=b"x" * 5000)), size=500), 413, "invalid_corpus"),
        (
            CONTENT_TYPE,
            body(part("files", b"x", "a.txt", extra=b"X-Pad: " + b"p" * 400 + b"\r\n")),
            422,
            "invalid_request",
        ),
        (CONTENT_TYPE, body(file_part(), part("duplicate_strategy", b"r" * 40)), 422, "invalid_request"),
        (CONTENT_TYPE, body(file_part("a.txt"), strategy_part(), file_part("b.txt")), 422, "invalid_request"),
        (CONTENT_TYPE, body(strategy_part(), strategy_part("add"), file_part()), 422, "invalid_request"),
        (CONTENT_TYPE, body(file_part(), part("comment", b"hi")), 422, "invalid_request"),
        (CONTENT_TYPE, body(file_part(), strategy_part("merge")), 422, "invalid_request"),
        (CONTENT_TYPE, body(part("files", b"no filename")), 422, "invalid_request"),
        (CONTENT_TYPE, body(file_part(), part("duplicate_strategy", b"add", "s.txt")), 422, "invalid_request"),
        (CONTENT_TYPE, body(strategy_part()), 422, "invalid_request"),
        (CONTENT_TYPE, body(file_part(), close=False), 422, "invalid_request"),
        (CONTENT_TYPE, b"--testboundary123\r\nGarbage-without-colon\r\n\r\n", 422, "invalid_request"),
        ("multipart/form-data", body(file_part()), 415, "invalid_request"),
        ("multipart/form-data; boundary=", body(file_part()), 415, "invalid_request"),
        ("multipart/form-data; boundary=bad<chars>", body(file_part()), 415, "invalid_request"),
        (f"multipart/form-data; boundary={'b' * 71}", body(file_part()), 415, "invalid_request"),
        ("application/json", b"{}", 415, "invalid_request"),
    ],
)
def test_request_bounds(tmp_path, engine, content_type, payload, status, code):
    settings = bounded(tmp_path)

    async def scenario():
        async with in_process(settings, engine) as (client, state):
            resp = await client.post("/ingest", content=payload, headers={"content-type": content_type})
            assert resp.status_code == status, resp.text
            assert resp.json()["code"] == code
            assert_state_clean(state, settings)

    asyncio.run(scenario())


def test_content_length_over_the_limit_is_413_before_reading(tmp_path, engine):
    settings = bounded(tmp_path)

    async def scenario():
        async with in_process(settings, engine) as (client, state):
            headers = {"content-type": CONTENT_TYPE, "content-length": "999999"}
            request = client.build_request("POST", "/ingest", content=b"x" * 10, headers=headers)
            resp = await client.send(request)
            assert resp.status_code == 413 and resp.json()["code"] == "invalid_corpus"
            assert_state_clean(state, settings)

    asyncio.run(scenario())


def test_idle_upload_times_out(tmp_path, engine):
    settings = bounded(tmp_path, upload_idle_seconds=0.2)

    async def scenario():
        async with in_process(settings, engine) as (client, state):
            payload = chunked(body(file_part(content=b"x" * 200)), size=50, stall_after=2, stall=2.0)
            resp = await client.post("/ingest", content=payload, headers={"content-type": CONTENT_TYPE})
            assert resp.status_code == 408 and resp.json()["code"] == "upload_timeout"
            assert_state_clean(state, settings)

    asyncio.run(scenario())


def test_slow_upload_past_the_deadline_times_out(tmp_path, engine):
    settings = bounded(tmp_path, upload_idle_seconds=1.0, upload_deadline_seconds=0.4)

    async def scenario():
        async with in_process(settings, engine) as (client, state):
            payload = chunked(body(file_part(content=b"x" * 600)), size=20, delay=0.05)
            resp = await client.post("/ingest", content=payload, headers={"content-type": CONTENT_TYPE})
            assert resp.status_code == 408 and resp.json()["code"] == "upload_timeout"
            assert_state_clean(state, settings)

    asyncio.run(scenario())


def test_upload_in_progress_is_aborted_at_shutdown(tmp_path, engine):
    settings = bounded(tmp_path, upload_idle_seconds=30)

    async def scenario():
        async with in_process(settings, engine) as (client, state):
            payload = chunked(body(file_part(content=b"x" * 200)), size=50, stall_after=1, stall=30)
            pending = asyncio.ensure_future(
                client.post("/ingest", content=payload, headers={"content-type": CONTENT_TYPE})
            )
            await asyncio.sleep(0.2)
            assert state.jobs.stats()["in_admission"] == 1
            state.begin_shutdown()
            resp = await asyncio.wait_for(pending, timeout=5)
            assert resp.status_code == 503 and resp.json()["code"] == "shutting_down"
            assert_state_clean(state, settings)

    asyncio.run(scenario())


def test_client_disconnect_mid_upload_cleans_up(tmp_path, engine):
    settings = bounded(tmp_path)

    async def scenario():
        app = create_app(settings, engine_transport=engine.transport())
        async with app.router.lifespan_context(app):
            chunks = [body(file_part(content=b"x" * 200))[:120]]

            async def receive():
                if chunks:
                    return {"type": "http.request", "body": chunks.pop(), "more_body": True}
                return {"type": "http.disconnect"}

            async def send(message):
                pass

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/ingest",
                "raw_path": b"/ingest",
                "query_string": b"",
                "root_path": "",
                "headers": [(b"content-type", CONTENT_TYPE.encode())],
                "client": ("test", 1),
                "server": ("test", 80),
            }
            await app(scope, receive, send)
            assert_state_clean(app.state.gateway, settings)

    asyncio.run(scenario())


def test_concurrent_uploads_admit_exactly_the_free_slots(tmp_path, engine):
    settings = make_settings(tmp_path, ingest={"max_pending_jobs": 2, "upload_idle_seconds": 30})

    async def scenario():
        release = asyncio.Event()

        async def held(data: bytes):
            yield data[:40]
            await release.wait()
            yield data[40:]

        async with in_process(settings, engine) as (client, state):
            requests = [
                asyncio.ensure_future(
                    client.post(
                        "/ingest", content=held(body(file_part(f"f{i}.txt"))), headers={"content-type": CONTENT_TYPE}
                    )
                )
                for i in range(6)
            ]
            await asyncio.sleep(0.3)
            release.set()
            responses = await asyncio.gather(*requests)
            statuses = sorted(r.status_code for r in responses)
            assert statuses == [202, 202, 429, 429, 429, 429]
            assert state.jobs.stats()["in_admission"] == 0

    asyncio.run(scenario())


# -- request bounds over a real socket (SC18) ------------------------------------


@contextmanager
def served(settings, engine) -> Iterator[int]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = create_app(settings, engine_transport=engine.transport())
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_for(lambda: server.started, timeout=10)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


def raw_upload(port: int, head: bytes, chunks: list[bytes], pause: float = 0.0) -> Optional[bytes]:
    """Send a request over a socket; return the response bytes, or None if the connection reset."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(head)
            for chunk in chunks:
                if pause:
                    time.sleep(pause)
                sock.sendall(chunk)
            return sock.recv(65536)
    except (ConnectionResetError, BrokenPipeError):
        return None


def test_oversized_chunked_upload_over_a_socket(tmp_path, engine):
    settings = bounded(tmp_path)
    payload = body(file_part(content=b"x" * 8000))
    chunks = [
        f"{len(payload[i : i + 1000]):x}\r\n".encode() + payload[i : i + 1000] + b"\r\n"
        for i in range(0, len(payload), 1000)
    ]
    chunks.append(b"0\r\n\r\n")
    head = (
        f"POST /ingest HTTP/1.1\r\nHost: test\r\nContent-Type: {CONTENT_TYPE}\r\n"
        "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    ).encode()
    with served(settings, engine) as port:
        response = raw_upload(port, head, chunks)
        assert response is None or response.startswith(b"HTTP/1.1 413")
        wait_for(lambda: not [e for e in spool_entries(settings) if e.startswith("admission-")])


def test_stalled_upload_over_a_socket(tmp_path, engine):
    settings = bounded(tmp_path, upload_idle_seconds=0.3)
    payload = body(file_part(content=b"x" * 100))
    head = (
        f"POST /ingest HTTP/1.1\r\nHost: test\r\nContent-Type: {CONTENT_TYPE}\r\n"
        f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
    ).encode()
    with served(settings, engine) as port:
        response = raw_upload(port, head + payload[:30], [])
        assert response is None or response.startswith(b"HTTP/1.1 408")
        wait_for(lambda: not [e for e in spool_entries(settings) if e.startswith("admission-")])


def test_a_fast_upload_is_aborted_at_shutdown(tmp_path, engine):
    """Data always waiting: shutdown must stop reading at the next chunk, not after the body."""
    settings = bounded(tmp_path, upload_idle_seconds=30, max_request_bytes=10**7)
    total_chunks, shutdown_at = 400, 20

    async def scenario():
        async with in_process(settings, engine) as (client, state):
            data = body(file_part(content=b"x" * 400_000))
            pulled = {"n": 0}

            async def instant():
                for index, start in enumerate(range(0, len(data), len(data) // total_chunks + 1)):
                    pulled["n"] += 1
                    if index == shutdown_at:
                        state.begin_shutdown()
                    yield data[start : start + len(data) // total_chunks + 1]

            resp = await client.post("/ingest", content=instant(), headers={"content-type": CONTENT_TYPE})
            assert resp.status_code == 503 and resp.json()["code"] == "shutting_down"
            assert pulled["n"] <= shutdown_at + 2, "kept reading after shutdown began"
            assert_state_clean(state, settings)

    asyncio.run(scenario())


def test_promotion_is_refused_after_admission_stops(gateway, settings):
    store = jobs_of(gateway)

    async def scenario():
        from rag_service.spool import ADMISSION_PREFIX, new_entry

        reservation = store.reserve()
        directory = new_entry(store._spool, ADMISSION_PREFIX)
        store.stop_admitting()
        try:
            store.promote(reservation, directory, [], "alice", None)
        except Exception as exc:  # noqa: BLE001 - asserting the type below
            return exc, reservation
        return None, reservation

    error, reservation = gateway.portal.call(scenario)
    assert getattr(error, "code", None) == "shutting_down"
    reservation.release()


def test_finished_jobs_are_evicted_without_polling(tmp_path, engine):
    settings = make_settings(tmp_path, ingest={"max_finished_jobs": 1})
    with running(settings, engine) as client:
        for name in ("a.txt", "b.txt", "c.txt"):
            post(client, body(file_part(name)))
        store = jobs_of(client)
        wait_for(lambda: all(job.status in TERMINAL for job in store._jobs.values()) and len(store._jobs) == 1)


def _slow_write(delay: float, finished: list[float]):
    real = upload_module.os.write

    def write(fd, data):
        time.sleep(delay)  # a slow disk, in the worker thread
        written = real(fd, data)
        finished.append(time.monotonic())
        return written

    return write


def test_spooled_writes_do_not_block_the_event_loop(tmp_path, engine, monkeypatch):
    """Every spooled-file write runs in a worker thread, never on the event loop's thread."""
    settings = bounded(tmp_path, upload_idle_seconds=30)
    real = upload_module.os.write
    writer_threads: list[threading.Thread] = []

    def recording_write(fd, data):
        writer_threads.append(threading.current_thread())
        return real(fd, data)

    monkeypatch.setattr(upload_module, "_os_write", recording_write)

    async def scenario():
        loop_thread = threading.current_thread()
        async with in_process(settings, engine) as (client, state):
            payload = chunked(body(file_part(content=b"x" * 2000)), size=200)
            assert (
                await client.post("/ingest", content=payload, headers={"content-type": CONTENT_TYPE})
            ).status_code == 202
        return loop_thread

    loop_thread = asyncio.run(scenario())
    assert writer_threads and all(thread is not loop_thread for thread in writer_threads)


def test_a_cancelled_upload_waits_for_its_write_before_cleanup(tmp_path, engine, monkeypatch):
    settings = bounded(tmp_path, upload_idle_seconds=30)
    finished: list[float] = []
    removed: list[float] = []
    monkeypatch.setattr(upload_module, "_os_write", _slow_write(0.4, finished))
    real_rmtree = upload_module.shutil.rmtree

    def recording_rmtree(path, *args, **kwargs):
        removed.append(time.monotonic())
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(upload_module.shutil, "rmtree", recording_rmtree)

    async def scenario():
        app = create_app(settings, engine_transport=engine.transport())
        async with app.router.lifespan_context(app):
            data = body(file_part(content=b"x" * 64))
            sent = {"done": False}

            async def receive():
                if not sent["done"]:
                    sent["done"] = True
                    return {"type": "http.request", "body": data, "more_body": False}
                await asyncio.sleep(3600)

            async def send(message):
                pass

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/ingest",
                "raw_path": b"/ingest",
                "query_string": b"",
                "root_path": "",
                "headers": [(b"content-type", CONTENT_TYPE.encode())],
                "client": ("test", 1),
                "server": ("test", 80),
            }
            request = asyncio.ensure_future(app(scope, receive, send))
            await asyncio.sleep(0.1)  # inside the slow write
            request.cancel()
            try:
                await request
            except asyncio.CancelledError:
                pass
            assert finished and removed, (finished, removed)
            assert removed[0] >= finished[0], "the admission directory was removed while its file was being written"
            assert_state_clean(app.state.gateway, settings)

    asyncio.run(scenario())
