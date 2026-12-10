"""smoke.py, the shared end-to-end check, against a served gateway with the fake engine."""

from __future__ import annotations

import pytest

import smoke
from tests.conftest import make_settings
from tests.fake_engine import SOURCE, stream_lines
from tests.test_ingest import served

FAST = {"ready_timeout": 10.0, "job_timeout": 10.0}


def test_the_check_passes_against_a_working_service(tmp_path, engine):
    with served(make_settings(tmp_path), engine) as port:
        answer = smoke.run_smoke(f"http://127.0.0.1:{port}", **FAST)
    assert answer.sources[0].document_id == "guide.md"
    uploaded = sorted(f["filename"] for f in engine.last("/ingest")["files"])
    assert uploaded == sorted(p.name for p in smoke.SAMPLE_CORPUS.iterdir())


@pytest.mark.parametrize(
    "breakage, message",
    [
        ("no_sources", "cites no source"),
        ("no_chunk_id", "no chunk_id"),
        ("empty_answer", "answer is empty"),
        ("stream_error", "stream ended with an error"),
        ("ingest_fails", "ended failed"),
    ],
)
def test_the_check_fails_on_a_broken_service(tmp_path, engine, breakage, message):
    if breakage == "no_sources":
        engine.chat_body = {"answer": "Nothing found.", "sources": [], "metadata": {}}
    elif breakage == "no_chunk_id":
        engine.chat_body = {"answer": "An answer.", "sources": [{**SOURCE, "chunk_id": None}], "metadata": {}}
    elif breakage == "empty_answer":
        engine.chat_body = {"answer": "  ", "sources": [SOURCE], "metadata": {}}
    elif breakage == "stream_error":
        engine.stream_events = stream_lines({"type": "error", "detail": "x", "code": "llm_timeout"})
    elif breakage == "ingest_fails":
        engine.ingest_status, engine.ingest_body = 500, {"detail": "x", "code": "ingest_failed"}
    with served(make_settings(tmp_path), engine) as port:
        with pytest.raises(smoke.SmokeFailure, match=message):
            smoke.run_smoke(f"http://127.0.0.1:{port}", **FAST)


def test_the_check_reports_a_service_that_never_becomes_ready(tmp_path, engine):
    engine.ready_status = 503
    with served(make_settings(tmp_path), engine) as port:
        with pytest.raises(smoke.SmokeFailure, match="not ready within"):
            smoke.run_smoke(f"http://127.0.0.1:{port}", ready_timeout=0.5, job_timeout=1.0)


def test_a_hung_request_fails_the_check_instead_of_stalling_it(tmp_path, engine):
    engine.chat_delay = 3.0
    with served(make_settings(tmp_path), engine) as port:
        with pytest.raises(smoke.SmokeFailure, match="took longer than 0.5s"):
            smoke.run_smoke(f"http://127.0.0.1:{port}", ready_timeout=10.0, job_timeout=10.0, request_timeout=0.5)


def test_an_unreachable_service_is_a_smoke_failure():
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(smoke.SmokeFailure, match="could not be reached"):
        smoke.run_smoke(f"http://127.0.0.1:{port}", **FAST)


def test_timeouts_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(smoke.READY_TIMEOUT_ENV, "12.5")
    monkeypatch.delenv(smoke.JOB_TIMEOUT_ENV, raising=False)
    assert smoke._seconds(smoke.READY_TIMEOUT_ENV, 1.0) == 12.5
    assert smoke._seconds(smoke.JOB_TIMEOUT_ENV, 7.0) == 7.0


def test_a_bad_timeout_is_a_clean_failure(monkeypatch, capsys):
    monkeypatch.setenv(smoke.REQUEST_TIMEOUT_ENV, "soon")
    assert smoke.main(["smoke.py", "http://127.0.0.1:9"]) == 1
    assert "SMOKE_REQUEST_TIMEOUT_SECONDS must be a number" in capsys.readouterr().err
