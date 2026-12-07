"""Audit log of generations (spec R4.7).

The request path makes exactly one non-blocking enqueue attempt per generation onto a bounded
queue; it never does file I/O. One writer thread drains the queue and writes each record as
one JSON line with repeated ``os.write`` calls. A record is *written* only when its whole
line has been handed to the OS. Every record that will never be written is counted in
``dropped`` by reason, so ``written + sum(dropped) == generations`` always holds.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from typing import Any, Optional

from rag_service import contract
from rag_service.config import STDOUT_DESTINATION, AuditSettings

logger = logging.getLogger(__name__)

STDOUT_FD = 1
FILE_MODE = 0o600
_POLL_SECONDS = 0.05
_JOIN_GRACE_SECONDS = 1.0

# Indirections so tests can inject failing or blocking file operations.
_os_write = os.write
_os_ftruncate = os.ftruncate
_os_replace = os.replace


class _Warner:
    """Rate-limited warnings to the application log."""

    def __init__(self, interval: float):
        self._interval = interval
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def warn(self, key: str, message: str, **extra: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last.get(key, float("-inf")) < self._interval:
                return
            self._last[key] = now
        logger.warning(message, extra=extra)


def _write_all(fd: int, data: bytes) -> None:
    """Hand every byte to the OS or raise OSError."""
    view = memoryview(data)
    while view:
        written = _os_write(fd, view)
        if written <= 0:
            raise OSError("write accepted no bytes")
        view = view[written:]


class _FileSink:
    def __init__(self, path: str, max_bytes: int, backup_count: int, warner: _Warner):
        self._path = path
        self._max_bytes = max_bytes
        self._backup_count = backup_count
        self._warner = warner
        self._fd: Optional[int] = None
        self._needs_newline = False

    def _open(self) -> int:
        fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, FILE_MODE)
        os.fchmod(fd, FILE_MODE)
        return fd

    def _rotate(self) -> None:
        assert self._fd is not None
        if self._backup_count == 0:
            _os_ftruncate(self._fd, 0)
            return
        os.close(self._fd)
        self._fd = None
        for index in range(self._backup_count - 1, 0, -1):
            older = f"{self._path}.{index}"
            if os.path.exists(older):
                _os_replace(older, f"{self._path}.{index + 1}")
        _os_replace(self._path, f"{self._path}.1")
        self._fd = self._open()

    def write(self, line: bytes) -> None:
        if self._fd is None:
            self._fd = self._open()
        if self._needs_newline:
            _write_all(self._fd, b"\n")
            self._needs_newline = False
        size = os.fstat(self._fd).st_size
        if size and size + len(line) > self._max_bytes:
            self._rotate()
            assert self._fd is not None
            size = os.fstat(self._fd).st_size
        try:
            _write_all(self._fd, line)
        except OSError:
            self._repair(size)
            raise

    def _repair(self, size: int) -> None:
        """Remove a partial line: truncate back, or reopen and start the next record on a new line."""
        assert self._fd is not None
        try:
            _os_ftruncate(self._fd, size)
            return
        except OSError:
            pass
        self._warner.warn("audit-damaged", "audit log has one damaged line", path=self._path, offset=size)
        try:
            os.close(self._fd)
        except OSError:
            pass
        self._fd = None
        self._needs_newline = True

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


class _StdoutSink:
    def __init__(self, warner: _Warner):
        self._warner = warner
        self._needs_newline = False

    def write(self, line: bytes) -> None:
        if self._needs_newline:
            _write_all(STDOUT_FD, b"\n")
            self._needs_newline = False
        try:
            _write_all(STDOUT_FD, line)
        except OSError:
            self._needs_newline = True
            self._warner.warn("audit-damaged", "audit log on stdout has one damaged line")
            raise

    def close(self) -> None:
        pass


class AuditLog:
    def __init__(self, settings: AuditSettings):
        self._settings = settings
        self._warner = _Warner(settings.warn_interval_seconds)
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=settings.queue_size)
        self._lock = threading.Lock()
        self._closed = False
        self._stop = threading.Event()
        self._deadline = 0.0
        self._dropped = {contract.DROP_QUEUE_FULL: 0, contract.DROP_WRITE_FAILED: 0, contract.DROP_SHUTDOWN: 0}
        self._written = 0
        self._sink = (
            _StdoutSink(self._warner)
            if settings.destination == STDOUT_DESTINATION
            else _FileSink(settings.destination, settings.max_bytes, settings.backup_count, self._warner)
        )
        self._thread = threading.Thread(target=self._run, name="audit-writer", daemon=True)

    @property
    def include_text(self) -> bool:
        return self._settings.include_text

    def start(self) -> None:
        self._thread.start()

    def _drop(self, reason: str, count: int = 1) -> None:
        with self._lock:
            self._dropped[reason] += count
        self._warner.warn(f"audit-{reason}", "audit records dropped", reason=reason, dropped=self.dropped()[reason])

    def record(self, entry: dict[str, Any]) -> None:
        """The single non-blocking enqueue attempt for one generation (request path)."""
        with self._lock:
            closed = self._closed
            if not closed:
                try:
                    self._queue.put_nowait(entry)
                    return
                except queue.Full:
                    pass
        self._drop(contract.DROP_SHUTDOWN if closed else contract.DROP_QUEUE_FULL)

    def dropped(self) -> dict[str, int]:
        with self._lock:
            return dict(self._dropped)

    @property
    def written(self) -> int:
        with self._lock:
            return self._written

    def _run(self) -> None:
        while True:
            if self._stop.is_set() and (self._queue.empty() or time.monotonic() >= self._deadline):
                break
            try:
                entry = self._queue.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                continue
            line = (json.dumps(entry, default=str) + "\n").encode()
            try:
                self._sink.write(line)
            except OSError as e:
                self._drop(contract.DROP_WRITE_FAILED)
                self._warner.warn("audit-write", "audit write failed", error=str(e))
                continue
            with self._lock:
                self._written += 1
        self._drain_as_shutdown()
        try:
            self._sink.close()
        except OSError as e:
            logger.warning("audit log close failed", extra={"error": str(e)})

    def _drain_as_shutdown(self) -> None:
        left = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            left += 1
        if left:
            self._drop(contract.DROP_SHUTDOWN, left)
            logger.warning("audit records still queued at shutdown were dropped", extra={"dropped": left})

    def close(self) -> None:
        """Refuse new records, drain within ``shutdown_drain_seconds``, close the destination."""
        with self._lock:
            self._closed = True
        self._deadline = time.monotonic() + self._settings.shutdown_drain_seconds
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(self._settings.shutdown_drain_seconds + _JOIN_GRACE_SECONDS)
        if self._thread.is_alive() or self._thread.ident is None:
            # The writer is stuck inside a write (or never started): whatever is still queued
            # will never be written.
            self._drain_as_shutdown()
