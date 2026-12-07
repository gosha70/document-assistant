"""In-memory ingest jobs (spec R4.12).

Capacity: queued + running + in-admission jobs never exceed ``ingest.max_pending_jobs``. A
reservation is taken before an upload's first byte and either transferred to the job on
promotion or released. The asyncio event loop is single-threaded and the check-and-increment
has no ``await`` between them, so it is atomic. Jobs run FIFO on ``ingest.workers`` tasks,
are kept for ``ingest.retention_seconds`` (at most ``ingest.max_finished_jobs``) once
terminal, and their spool directories are deleted when they reach a terminal state.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Any, Optional

from rag_service import contract
from rag_service.config import IngestSettings
from rag_service.engine import EngineClient
from rag_service.errors import GatewayError, engine_code, map_engine_response
from rag_service.schemas import IngestJob
from rag_service.spool import JOB_PREFIX

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    job_id: str
    client_id: str
    directory: Path
    files: list[tuple[str, Path]]
    duplicate_strategy: Optional[str]
    status: str = contract.JOB_QUEUED
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    document_count: Optional[int] = None
    error_code: Optional[str] = None
    duplicate_filenames: list[str] = field(default_factory=list)
    finished_monotonic: Optional[float] = None

    def view(self) -> IngestJob:
        return IngestJob(
            job_id=self.job_id,
            status=self.status,  # type: ignore[arg-type]
            created_at=self.created_at,
            updated_at=self.updated_at,
            file_count=len(self.files),
            document_count=self.document_count,
            error_code=self.error_code,
            duplicate_filenames=self.duplicate_filenames,
        )


class Reservation:
    """One admission slot; released or transferred exactly once."""

    def __init__(self, store: "JobStore"):
        self._store = store
        self.active = True

    def release(self) -> None:
        if self.active:
            self.active = False
            self._store._in_admission -= 1


class JobStore:
    def __init__(self, settings: IngestSettings, engine: EngineClient, spool: Path):
        self._settings = settings
        self._engine = engine
        self._spool = spool
        self._jobs: dict[str, Job] = {}
        self._queue: asyncio.Queue[Job] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._running: dict[str, asyncio.Event] = {}  # job id → set when its run ends
        self._in_admission = 0
        self._accepting = True
        self.upload_abort = asyncio.Event()

    # -- capacity -------------------------------------------------------
    @property
    def accepting(self) -> bool:
        return self._accepting

    def _pending(self) -> int:
        active = sum(1 for job in self._jobs.values() if job.status in (contract.JOB_QUEUED, contract.JOB_RUNNING))
        return active + self._in_admission

    def reserve(self) -> Reservation:
        if not self._accepting:
            raise GatewayError(
                HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_SHUTTING_DOWN, "The service is shutting down."
            )
        if self._pending() >= self._settings.max_pending_jobs:
            raise GatewayError(
                HTTPStatus.TOO_MANY_REQUESTS,
                contract.CODE_INGEST_QUEUE_FULL,
                "Too many ingest jobs are pending; retry later.",
                headers={contract.HEADER_RETRY_AFTER: str(self._settings.retry_after_seconds)},
            )
        self._in_admission += 1
        return Reservation(self)

    # -- lifecycle ------------------------------------------------------
    def promote(
        self,
        reservation: Reservation,
        admission_dir: Path,
        files: list[tuple[str, str]],
        client_id: str,
        duplicate_strategy: Optional[str],
    ) -> Job:
        """Turn a fully received admission into a queued job; the job takes over the reservation."""
        if not self._accepting:
            raise GatewayError(
                HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_SHUTTING_DOWN, "The service is shutting down."
            )
        job_id = os.urandom(16).hex()
        directory = self._spool / f"{JOB_PREFIX}{job_id}"
        os.rename(admission_dir, directory)
        job = Job(
            job_id=job_id,
            client_id=client_id,
            directory=directory,
            files=[(name, directory / stored) for name, stored in files],
            duplicate_strategy=duplicate_strategy,
        )
        self._jobs[job_id] = job
        reservation.active = False
        self._in_admission -= 1
        self._queue.put_nowait(job)
        return job

    def start(self) -> None:
        self._workers = [
            asyncio.create_task(self._worker(), name=f"ingest-worker-{i}") for i in range(self._settings.workers)
        ]

    def _finish(self, job: Job, status: str, error_code: Optional[str] = None) -> None:
        job.status = status
        job.error_code = error_code
        job.updated_at = _now_iso()
        job.finished_monotonic = time.monotonic()
        shutil.rmtree(job.directory, ignore_errors=True)

    async def _worker(self) -> None:
        while True:
            job = await self._queue.get()
            if job.status != contract.JOB_QUEUED:
                continue
            job.status = contract.JOB_RUNNING
            job.updated_at = _now_iso()
            done = asyncio.Event()
            self._running[job.job_id] = done
            try:
                await self._run(job)
            except asyncio.CancelledError:
                if job.status == contract.JOB_RUNNING:
                    self._finish(job, contract.JOB_FAILED, contract.CODE_INTERRUPTED)
                raise
            except Exception:
                logger.exception("ingest job failed unexpectedly", extra={"job_id": job.job_id})
                self._finish(job, contract.JOB_FAILED, contract.CODE_ENGINE_ERROR)
            finally:
                self._running.pop(job.job_id, None)
                done.set()
                self._evict()  # finished jobs are bounded even if nobody polls

    async def _run(self, job: Job) -> None:
        try:
            status, body = await self._engine.ingest(
                job.files, job.duplicate_strategy, self._settings.engine_timeout_seconds
            )
        except GatewayError as e:
            self._finish(job, contract.JOB_FAILED, e.code)
            return
        if status == HTTPStatus.OK and engine_code(body) == contract.CODE_DUPLICATE_DOCUMENTS:
            job.duplicate_filenames = [d.get("filename", "") for d in body.get("duplicates", []) if isinstance(d, dict)]
            self._finish(job, contract.JOB_FAILED, contract.CODE_DUPLICATE_DOCUMENTS)
        elif status == HTTPStatus.OK and isinstance(body, dict):
            job.document_count = body.get("document_count")
            self._finish(job, contract.JOB_SUCCEEDED)
        else:
            self._finish(job, contract.JOB_FAILED, map_engine_response(status, body).code)

    # -- access ---------------------------------------------------------
    def _evict(self) -> None:
        now = time.monotonic()
        finished = sorted(
            (job for job in self._jobs.values() if job.finished_monotonic is not None),
            key=lambda job: job.finished_monotonic or 0.0,
        )
        expired = [job for job in finished if now - (job.finished_monotonic or now) > self._settings.retention_seconds]
        overflow = finished[: max(0, len(finished) - self._settings.max_finished_jobs)]
        for job_id in {job.job_id for job in (*expired, *overflow)}:
            self._jobs.pop(job_id, None)

    def get(self, job_id: str, client_id: str) -> Job:
        self._evict()
        job = self._jobs.get(job_id)
        if job is None or job.client_id != client_id:
            raise GatewayError(HTTPStatus.NOT_FOUND, contract.CODE_NOT_FOUND, "No such ingest job.")
        return job

    def cancel(self, job_id: str, client_id: str) -> Job:
        job = self.get(job_id, client_id)
        if job.status == contract.JOB_QUEUED:
            self._finish(job, contract.JOB_CANCELLED, contract.CODE_CANCELLED)
        elif job.status == contract.JOB_RUNNING:
            raise GatewayError(
                HTTPStatus.CONFLICT, contract.CODE_JOB_RUNNING, "The job is running and cannot be cancelled."
            )
        self._evict()
        return job

    def stats(self) -> dict[str, Any]:
        return {"pending": self._pending(), "in_admission": self._in_admission}

    # -- shutdown -------------------------------------------------------
    def stop_admitting(self) -> None:
        """Refuse new uploads and abort the ones in progress."""
        self._accepting = False
        self.upload_abort.set()

    async def shutdown(self, grace_seconds: float) -> None:
        self.stop_admitting()
        for job in self._jobs.values():
            if job.status == contract.JOB_QUEUED:
                self._finish(job, contract.JOB_FAILED, contract.CODE_INTERRUPTED)
        waits = [asyncio.create_task(done.wait()) for done in self._running.values()]
        if waits:
            await asyncio.wait(waits, timeout=grace_seconds)
            for wait in waits:
                wait.cancel()
        # Cancelling a worker interrupts the job it is still running (failed / interrupted).
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        for job in self._jobs.values():
            if job.directory.exists():
                shutil.rmtree(job.directory, ignore_errors=True)
