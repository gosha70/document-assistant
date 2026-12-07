"""Audit log writer behaviour (spec R4.7, SC14).

Invariant checked throughout: written + sum(dropped) == number of generations.
"""

from __future__ import annotations

import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from rag_service import audit as audit_module
from rag_service.audit import AuditLog
from rag_service.config import AuditSettings
from tests.conftest import wait_for


def settings(tmp_path: Path, **overrides) -> AuditSettings:
    values = dict(
        destination=str(tmp_path / "audit.log"),
        include_text=False,
        queue_size=1000,
        max_bytes=1_000_000,
        backup_count=3,
        shutdown_drain_seconds=2.0,
        warn_interval_seconds=60.0,
    )
    values.update(overrides)
    return AuditSettings(**values)


def record(i: int) -> dict:
    return {"request_id": f"r{i}", "outcome": "ok", "source_ids": ["a.md"], "pad": "x" * 50}


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def accounted(log: AuditLog) -> int:
    return log.written + sum(log.dropped().values())


def test_concurrent_records_are_whole_lines(tmp_path):
    log = AuditLog(settings(tmp_path))
    log.start()
    threads = [
        threading.Thread(target=lambda b=b: [log.record(record(b * 100 + i)) for i in range(100)]) for b in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log.close()
    parsed = lines(tmp_path / "audit.log")
    assert len(parsed) == 800 and len({r["request_id"] for r in parsed}) == 800
    assert accounted(log) == 800


def test_request_path_never_blocks_on_a_stuck_writer(tmp_path, monkeypatch):
    release = threading.Event()
    entered = threading.Event()
    real_write = os.write

    def blocking_write(fd, data):
        entered.set()
        release.wait()
        return real_write(fd, data)

    monkeypatch.setattr(audit_module, "_os_write", blocking_write)
    log = AuditLog(settings(tmp_path, queue_size=5))
    log.start()
    log.record(record(0))
    assert entered.wait(2)  # the writer is now blocked inside its write call
    started = time.monotonic()
    for i in range(1, 50):
        log.record(record(i))
    assert time.monotonic() - started < 0.5
    assert log.dropped()["queue_full"] == 49 - 5
    release.set()
    log.close()
    assert accounted(log) == 50


def test_full_queue_drops_and_counts(tmp_path):
    log = AuditLog(settings(tmp_path, queue_size=3))  # writer not started: the queue fills
    for i in range(10):
        log.record(record(i))
    assert log.dropped()["queue_full"] == 7
    log.close()
    assert log.dropped()["shutdown"] == 3
    assert accounted(log) == 10


def test_unwritable_destination_counts_write_failed(tmp_path):
    log = AuditLog(settings(tmp_path, destination=str(tmp_path / "no-such-dir" / "audit.log")))
    log.start()
    for i in range(4):
        log.record(record(i))
    log.close()
    assert log.dropped()["write_failed"] == 4 and log.written == 0
    assert accounted(log) == 4


def test_failing_rotation_counts_write_failed(tmp_path, monkeypatch):
    def broken_replace(src, dst):
        raise OSError("rotation failed")

    monkeypatch.setattr(audit_module, "_os_replace", broken_replace)
    log = AuditLog(settings(tmp_path, max_bytes=200, backup_count=2))
    log.start()
    for i in range(6):
        log.record(record(i))
    log.close()
    assert log.dropped()["write_failed"] >= 1
    assert accounted(log) == 6


def test_partial_write_is_truncated_back(tmp_path, monkeypatch):
    real_write = os.write
    calls = {"n": 0}

    def flaky_write(fd, data):
        calls["n"] += 1
        if calls["n"] == 2:  # second record: write half, then fail
            real_write(fd, bytes(data[: len(data) // 2]))
            raise OSError("disk full")
        return real_write(fd, data)

    monkeypatch.setattr(audit_module, "_os_write", flaky_write)
    log = AuditLog(settings(tmp_path))
    log.start()
    for i in range(3):
        log.record(record(i))
    log.close()
    parsed = lines(tmp_path / "audit.log")
    assert [r["request_id"] for r in parsed] == ["r0", "r2"]
    assert log.dropped()["write_failed"] == 1 and accounted(log) == 3


def test_failed_truncation_starts_the_next_record_on_a_new_line(tmp_path, monkeypatch):
    real_write = os.write
    calls = {"n": 0}

    def flaky_write(fd, data):
        calls["n"] += 1
        if calls["n"] == 2:
            real_write(fd, bytes(data[:10]))
            raise OSError("disk full")
        return real_write(fd, data)

    def failing_truncate(fd, size):
        raise OSError("cannot truncate")

    monkeypatch.setattr(audit_module, "_os_write", flaky_write)
    monkeypatch.setattr(audit_module, "_os_ftruncate", failing_truncate)
    log = AuditLog(settings(tmp_path))
    log.start()
    for i in range(3):
        log.record(record(i))
    log.close()
    raw = (tmp_path / "audit.log").read_text().splitlines()
    good = [json.loads(line) for line in raw if line.startswith("{") and line.endswith("}")]
    assert [r["request_id"] for r in good] == ["r0", "r2"]
    assert len(raw) == 3  # one damaged line, never merged with the next record
    assert accounted(log) == 3


def test_stdout_failure_is_followed_by_a_newline(tmp_path, monkeypatch):
    written: list[bytes] = []
    calls = {"n": 0}

    def fake_write(fd, data):
        assert fd == audit_module.STDOUT_FD
        calls["n"] += 1
        if calls["n"] == 2:
            written.append(bytes(data[:5]))
            raise OSError("broken pipe")
        written.append(bytes(data))
        return len(data)

    monkeypatch.setattr(audit_module, "_os_write", fake_write)
    log = AuditLog(settings(tmp_path, destination="stdout"))
    log.start()
    for i in range(3):
        log.record(record(i))
    log.close()
    text = b"".join(written).decode()
    complete = [line for line in text.split("\n") if line.startswith("{") and line.endswith("}")]
    assert len(complete) == 2 and text.count("\n") == 3
    assert log.dropped()["write_failed"] == 1 and accounted(log) == 3


def test_enqueue_after_shutdown_counts_shutdown(tmp_path):
    log = AuditLog(settings(tmp_path))
    log.start()
    log.record(record(0))
    log.close()
    log.record(record(1))
    assert log.dropped()["shutdown"] == 1 and log.written == 1


def test_shutdown_drains_the_queue(tmp_path):
    log = AuditLog(settings(tmp_path))
    for i in range(20):
        log.record(record(i))
    log.start()
    log.close()
    assert len(lines(tmp_path / "audit.log")) == 20 and log.written == 20


def test_records_left_after_the_drain_deadline_count_as_shutdown(tmp_path, monkeypatch):
    release = threading.Event()
    real_write = os.write

    def slow_write(fd, data):
        release.wait(0.2)
        return real_write(fd, data)

    monkeypatch.setattr(audit_module, "_os_write", slow_write)
    log = AuditLog(settings(tmp_path, shutdown_drain_seconds=0.1))
    for i in range(30):
        log.record(record(i))
    log.start()
    log.close()
    wait_for(lambda: accounted(log) == 30)
    assert log.dropped()["shutdown"] > 0


def test_file_modes_and_rotation_limits(tmp_path):
    log = AuditLog(settings(tmp_path, max_bytes=300, backup_count=2))
    log.start()
    for i in range(40):
        log.record(record(i))
    log.close()
    files = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("audit.log"))
    assert files == ["audit.log", "audit.log.1", "audit.log.2"]
    for name in files:
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600
        for line in (tmp_path / name).read_text().splitlines():
            json.loads(line)
    assert accounted(log) == 40


def test_existing_file_is_made_0600(tmp_path):
    path = tmp_path / "audit.log"
    path.write_text("")
    os.chmod(path, 0o644)
    log = AuditLog(settings(tmp_path))
    log.start()
    log.record(record(0))
    log.close()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("backup_count", [0])
def test_rotation_without_backups_keeps_one_file(tmp_path, backup_count):
    log = AuditLog(settings(tmp_path, max_bytes=300, backup_count=backup_count))
    log.start()
    for i in range(20):
        log.record(record(i))
    log.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audit.log"]
    assert log.written == 20
