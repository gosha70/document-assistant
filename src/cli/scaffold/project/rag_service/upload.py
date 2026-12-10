"""``POST /ingest`` admission: stream-parse the raw multipart body within limits (spec R4.12).

The route takes the raw ``Request`` (no ``UploadFile``), so Starlette never spools the body
itself. Bytes are counted before they reach the parser; part headers, part counts and field
sizes are bounded; each file is written to ``file-<index>`` (exclusive, no-follow, 0600)
inside an admission directory that is removed on every path that does not end in promotion.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import time
import unicodedata
from collections.abc import AsyncIterator
from http import HTTPStatus
from pathlib import Path
from typing import Optional

import anyio
from python_multipart.multipart import MultipartParseError, MultipartParser, parse_options_header
from starlette.requests import ClientDisconnect, Request

from rag_service import contract
from rag_service.config import IngestSettings
from rag_service.errors import GatewayError
from rag_service.jobs import Job, JobStore
from rag_service.spool import ADMISSION_PREFIX, new_entry

logger = logging.getLogger(__name__)

MULTIPART_TYPE = b"multipart/form-data"
# RFC 2046 bchars, 1–70 characters, not ending in a space.
_BOUNDARY_RE = re.compile(rb"^[0-9A-Za-z'()+_,\-./:=? ]{0,69}[0-9A-Za-z'()+_,\-./:=?]$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
# The submitted filename parameter as sent (python-multipart rewrites drive and UNC paths to
# their last segment, which would hide them from validation).
_FILENAME_PARAM_RE = re.compile(rb'(?:^|;)\s*filename\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^;\s]*))', re.IGNORECASE)
_MAX_FILENAME_BYTES = 255
_STORED_PREFIX = "file-"
_FILE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
_FILE_MODE = 0o600
# Indirection so tests can inject a disk error.
_os_write = os.write


def _invalid_request(message: str) -> GatewayError:
    return GatewayError(HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_REQUEST, message)


def _invalid_corpus(message: str, status: int = HTTPStatus.UNPROCESSABLE_ENTITY) -> GatewayError:
    return GatewayError(status, contract.CODE_INVALID_CORPUS, message)


def boundary_of(content_type: Optional[str]) -> bytes:
    """The multipart boundary, or 415 for a missing or invalid type or boundary."""
    ctype, options = parse_options_header(content_type or "")
    boundary = options.get(b"boundary")
    if ctype.lower() != MULTIPART_TYPE or boundary is None or not _BOUNDARY_RE.fullmatch(boundary):
        raise GatewayError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            contract.CODE_INVALID_REQUEST,
            "Send multipart/form-data with a valid boundary.",
        )
    return boundary


def validate_filename(raw: str, allowed_extensions: list[str], seen: set[str]) -> str:
    """NFC-normalise and validate a submitted filename; it is metadata only, never a path."""
    name = unicodedata.normalize("NFC", raw)
    problem = None
    if name in ("", ".", ".."):
        problem = "empty or a dot name"
    elif "/" in name or "\\" in name:
        problem = "contains a path separator"
    elif any(unicodedata.category(char) == "Cc" for char in name):
        problem = "contains control characters"
    elif _DRIVE_RE.match(name):
        problem = "starts with a drive letter"
    elif len(name.encode()) > _MAX_FILENAME_BYTES:
        problem = f"longer than {_MAX_FILENAME_BYTES} bytes"
    elif "." not in name or name.rsplit(".", 1)[1].lower() not in allowed_extensions:
        problem = "has an extension that is not allowed"
    elif name in seen:
        problem = "duplicates another file in this upload"
    if problem is not None:
        raise _invalid_corpus(f"Filename {name[:80]!r} rejected: {problem}.")
    return name


class _Admission:
    """Parser callbacks enforcing the per-part rules; raises GatewayError on the first violation."""

    def __init__(self, settings: IngestSettings, directory: Path):
        self._settings = settings
        self._directory = directory
        self.files: list[tuple[str, str]] = []  # (submitted name, stored name)
        self.duplicate_strategy: Optional[str] = None
        self.ended = False
        self._seen: set[str] = set()
        self._parts = 0
        self._job_bytes = 0
        self._header_bytes = 0
        self._header_field = b""
        self._header_value = b""
        self._headers: dict[bytes, bytes] = {}
        self._fd: Optional[int] = None
        self._file_bytes = 0
        self._field: Optional[bytearray] = None
        self._saw_strategy = False

    def callbacks(self) -> dict:
        return {
            "on_part_begin": self._part_begin,
            "on_header_field": self._header_field_data,
            "on_header_value": self._header_value_data,
            "on_header_end": self._header_end,
            "on_headers_finished": self._headers_finished,
            "on_part_data": self._part_data,
            "on_part_end": self._part_end,
            "on_end": self._end,
        }

    def _count_header(self, size: int) -> None:
        self._header_bytes += size
        if self._header_bytes > self._settings.max_part_header_bytes:
            raise _invalid_request("A part's headers are too large.")

    def _part_begin(self) -> None:
        self._parts += 1
        if self._parts > self._settings.max_files_per_job + 1:
            raise _invalid_request("Too many parts.")
        self._header_bytes = 0
        self._headers = {}
        self._header_field = b""
        self._header_value = b""

    def _header_field_data(self, data: bytes, start: int, end: int) -> None:
        self._count_header(end - start)
        self._header_field += data[start:end]

    def _header_value_data(self, data: bytes, start: int, end: int) -> None:
        self._count_header(end - start)
        self._header_value += data[start:end]

    def _header_end(self) -> None:
        self._headers[self._header_field.strip().lower()] = self._header_value.strip()
        self._header_field = b""
        self._header_value = b""

    def _headers_finished(self) -> None:
        disposition, options = parse_options_header(self._headers.get(b"content-disposition", b""))
        if disposition.lower() != b"form-data":
            raise _invalid_request("Each part needs a form-data Content-Disposition.")
        name = options.get(b"name", b"").decode("utf-8", "replace")
        raw = _FILENAME_PARAM_RE.search(self._headers.get(b"content-disposition", b""))
        filename = None if raw is None else (raw.group(1) if raw.group(1) is not None else raw.group(2))
        if name == contract.FIELD_FILES:
            if filename is None:
                raise _invalid_request("A file part has no filename.")
            if len(self.files) >= self._settings.max_files_per_job:
                raise _invalid_corpus(f"At most {self._settings.max_files_per_job} files per upload.")
            try:
                submitted = filename.decode("utf-8")
            except UnicodeDecodeError as e:
                raise _invalid_corpus("A filename is not valid UTF-8.") from e
            submitted = validate_filename(submitted, self._settings.allowed_extensions, self._seen)
            self._seen.add(submitted)
            stored = f"{_STORED_PREFIX}{len(self.files)}"
            self._fd = os.open(self._directory / stored, _FILE_FLAGS, _FILE_MODE)
            self._file_bytes = 0
            self.files.append((submitted, stored))
        elif name == contract.FIELD_DUPLICATE_STRATEGY:
            if filename is not None:
                raise _invalid_request("duplicate_strategy must not carry a file.")
            if self._saw_strategy:
                raise _invalid_request("duplicate_strategy may appear only once.")
            self._saw_strategy = True
            self._field = bytearray()
        else:
            raise _invalid_request(f"Unknown part {name[:40]!r}; only files and duplicate_strategy are accepted.")

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        chunk = data[start:end]
        if self._fd is not None:
            self._file_bytes += len(chunk)
            self._job_bytes += len(chunk)
            if self._file_bytes > self._settings.max_file_bytes:
                raise _invalid_corpus("A file is too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            if self._job_bytes > self._settings.max_job_bytes:
                raise _invalid_corpus("The upload is too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            view = memoryview(chunk)
            while view:
                view = view[_os_write(self._fd, view) :]
        elif self._field is not None:
            self._field += chunk
            if len(self._field) > self._settings.max_field_bytes:
                raise _invalid_request("duplicate_strategy is too large.")

    def _part_end(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        elif self._field is not None:
            value = bytes(self._field).decode("utf-8", "replace")
            self._field = None
            if value not in contract.DUPLICATE_STRATEGIES:
                raise _invalid_request(f"duplicate_strategy must be one of {', '.join(contract.DUPLICATE_STRATEGIES)}.")
            self.duplicate_strategy = value

    def _end(self) -> None:
        self.ended = True

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


async def _chunks(request: Request, settings: IngestSettings, abort: asyncio.Event) -> AsyncIterator[bytes]:
    """Body chunks, each waited for at most the idle timeout, all within the upload deadline."""
    deadline = time.monotonic() + settings.upload_deadline_seconds
    stream = request.stream().__aiter__()
    while True:
        if abort.is_set():  # checked on every chunk, not only while waiting for one
            raise GatewayError(
                HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_SHUTTING_DOWN, "The service is shutting down."
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GatewayError(HTTPStatus.REQUEST_TIMEOUT, contract.CODE_UPLOAD_TIMEOUT, "The upload took too long.")
        next_chunk = asyncio.ensure_future(stream.__anext__())
        aborted = asyncio.ensure_future(abort.wait())
        done, _ = await asyncio.wait(
            {next_chunk, aborted},
            timeout=min(settings.upload_idle_seconds, remaining),
            return_when=asyncio.FIRST_COMPLETED,
        )
        aborted.cancel()
        if next_chunk not in done:
            next_chunk.cancel()
            if aborted in done:
                raise GatewayError(
                    HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_SHUTTING_DOWN, "The service is shutting down."
                )
            raise GatewayError(HTTPStatus.REQUEST_TIMEOUT, contract.CODE_UPLOAD_TIMEOUT, "The upload stalled.")
        try:
            chunk = next_chunk.result()
        except StopAsyncIteration:
            return
        if chunk:
            yield chunk


async def _feed(parser: MultipartParser, chunk: bytes) -> None:
    """Run the parser, and so its callbacks' spooled-file writes, in a worker thread so disk I/O
    never blocks the event loop. Calls are sequential (each is awaited before the next chunk),
    so the admission state is never touched by two threads at once. If the request is cancelled
    meanwhile, the thread is still waited for (shielded), so cleanup can never close a file the
    thread is writing to.
    """
    work = asyncio.ensure_future(asyncio.to_thread(parser.write, chunk))
    try:
        await asyncio.shield(work)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            await asyncio.wait({work})
        raise


async def receive_upload(
    request: Request, settings: IngestSettings, jobs: JobStore, spool: Path, client_id: str
) -> Job:
    """Admit one upload as a queued job, or raise GatewayError after cleaning up."""
    boundary = boundary_of(request.headers.get("content-type"))
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > settings.max_request_bytes:
        raise _invalid_corpus("The request is too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    reservation = jobs.reserve()
    directory: Optional[Path] = None
    admission: Optional[_Admission] = None
    try:
        directory = new_entry(spool, ADMISSION_PREFIX)
        admission = _Admission(settings, directory)
        parser = MultipartParser(
            boundary,
            admission.callbacks(),
            max_header_size=settings.max_part_header_bytes,  # type: ignore[arg-type]
        )
        received = 0
        async for chunk in _chunks(request, settings, jobs.upload_abort):
            received += len(chunk)
            if received > settings.max_request_bytes:
                raise _invalid_corpus("The request is too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            try:
                await _feed(parser, chunk)
            except MultipartParseError as e:
                raise _invalid_request("The multipart body is malformed.") from e
            if admission.ended:
                break
        if not admission.ended:
            raise _invalid_request("The multipart body ended before its closing boundary.")
        if not admission.files:
            raise _invalid_request("The upload contains no files.")
        admission.close()
        job = jobs.promote(reservation, directory, admission.files, client_id, admission.duplicate_strategy)
        directory = None
        return job
    except ClientDisconnect:
        raise GatewayError(HTTPStatus.BAD_REQUEST, contract.CODE_INVALID_REQUEST, "The client disconnected.") from None
    finally:
        if admission is not None:
            admission.close()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        reservation.release()
