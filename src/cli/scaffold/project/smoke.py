"""End-to-end smoke check against a running service (plain Python; no test framework needed).

    python smoke.py http://localhost:8080

Waits for /ready, uploads the sample corpus with the generated client, waits for the ingest
job, then asserts that /query returns a non-empty answer whose first source carries
document_id, chunk_id, score, score_type and snippet, and that /query/stream (read with
client_stream.py) ends with `done` after a non-empty `sources` event. When the engine captures
queries (the answer carries a `query_id`), it also rates the answer through POST /feedback;
with SMOKE_REQUIRE_FEEDBACK=1 a missing `query_id` is a failure. Exits non-zero on any
failure. `document-assistant scaffold --smoke`, tests/test_smoke.py and the compose workflow
all run this same check.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _path in (HERE, HERE / "client"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import httpx2  # noqa: E402
from client_stream import stream_query  # noqa: E402
from rag_service_client import Client  # noqa: E402
from rag_service_client.api.default import feedback, get_ingest_job, ingest, query, ready  # noqa: E402
from rag_service_client.models import (  # noqa: E402
    DoneEvent,
    ErrorEvent,
    FeedbackRequest,
    FeedbackRequestRating,
    FeedbackResponse,
    IngestIngestUpload,
    IngestIngestUploadDuplicateStrategy,
    QueryRequest,
    QueryResponse,
    SourcesEvent,
)
from rag_service_client.types import File  # noqa: E402

SAMPLE_CORPUS = HERE / "examples" / "sample-corpus"
QUESTION = "What does the scaffold command generate?"
CLIENT_ID = "smoke-test"
POLL_SECONDS = 2.0
TERMINAL_STATES = ("succeeded", "failed", "cancelled")
# Upper bound for any single request (a real LLM can take a while; the smoke stub answers at once).
REQUEST_TIMEOUT_SECONDS = 300.0
DEFAULT_READY_TIMEOUT_SECONDS = 600.0
DEFAULT_JOB_TIMEOUT_SECONDS = 600.0
# `python smoke.py` reads these to override the defaults (as tests/test_smoke.py does).
READY_TIMEOUT_ENV = "SMOKE_READY_TIMEOUT_SECONDS"
JOB_TIMEOUT_ENV = "SMOKE_JOB_TIMEOUT_SECONDS"
REQUEST_TIMEOUT_ENV = "SMOKE_REQUEST_TIMEOUT_SECONDS"
REQUIRE_FEEDBACK_ENV = "SMOKE_REQUIRE_FEEDBACK"


class SmokeFailure(AssertionError):
    """The service did not behave as the smoke check requires."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def wait_ready(client: Client, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        response = ready.sync_detailed(client=client)
        if response.status_code == 200:
            return
        if time.monotonic() > deadline:
            raise SmokeFailure(f"the service was not ready within {timeout:g}s (last status {response.status_code})")
        time.sleep(POLL_SECONDS)


def ingest_sample_corpus(client: Client, timeout: float) -> str:
    files = sorted(p for p in SAMPLE_CORPUS.iterdir() if p.is_file())
    _check(bool(files), f"no sample documents in {SAMPLE_CORPUS}")
    with ExitStack() as stack:
        upload = IngestIngestUpload(
            files=[File(payload=stack.enter_context(path.open("rb")), file_name=path.name) for path in files],
            duplicate_strategy=IngestIngestUploadDuplicateStrategy.REPLACE,
        )
        response = ingest.sync_detailed(client=client, body=upload, x_client_id=CLIENT_ID)
    _check(response.status_code == 202, f"POST /ingest returned {response.status_code}: {response.content[:300]!r}")
    job_id = response.parsed.job_id
    deadline = time.monotonic() + timeout
    while True:
        job = get_ingest_job.sync(job_id, client=client, x_client_id=CLIENT_ID)
        _check(job is not None, f"GET /ingest/{job_id} returned no job")
        if job.status.value in TERMINAL_STATES:
            break
        _check(time.monotonic() < deadline, f"ingest job {job_id} did not finish within {timeout:g}s")
        time.sleep(POLL_SECONDS)
    _check(job.status.value == "succeeded", f"ingest job {job_id} ended {job.status.value}: {job.error_code}")
    return job_id


def check_query(client: Client) -> QueryResponse:
    response = query.sync_detailed(client=client, body=QueryRequest(question=QUESTION), x_client_id=CLIENT_ID)
    _check(response.status_code == 200, f"POST /query returned {response.status_code}: {response.content[:300]!r}")
    answer = response.parsed
    _check(isinstance(answer, QueryResponse), "POST /query did not return a QueryResponse")
    _check(bool(answer.answer.strip()), "the answer is empty")
    _check(bool(answer.sources), "the answer cites no source")
    source = answer.sources[0]
    for field in ("document_id", "chunk_id", "score", "score_type", "snippet"):
        value = getattr(source, field)
        _check(value is not None and value != "", f"the first source has no {field}")
    return answer


def _query_id(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def check_feedback(client: Client, answer: QueryResponse, required: bool) -> bool:
    """Rate the answer through POST /feedback when it carries a query_id; returns whether it did."""
    query_id = _query_id(answer.query_id)
    if query_id is None:
        _check(not required, "POST /query returned no query_id: is query capture on in the engine?")
        return False
    body = FeedbackRequest(query_id=query_id, rating=FeedbackRequestRating.UP)
    response = feedback.sync_detailed(client=client, body=body, x_client_id=CLIENT_ID)
    _check(response.status_code == 200, f"POST /feedback returned {response.status_code}: {response.content[:300]!r}")
    saved = response.parsed
    _check(
        isinstance(saved, FeedbackResponse) and saved.query_id == query_id and saved.rating.value == "up",
        "POST /feedback did not confirm the rating",
    )
    return True


def check_stream(client: Client, require_query_id: bool) -> None:
    events = list(stream_query(client, QueryRequest(question=QUESTION), headers={"X-Client-ID": CLIENT_ID}))
    errors = [e for e in events if isinstance(e, ErrorEvent)]
    _check(not errors, f"the stream ended with an error: {errors[0].code if errors else ''}")
    _check(bool(events) and isinstance(events[-1], DoneEvent), "the stream did not end with done")
    sources = [e for e in events if isinstance(e, SourcesEvent)]
    _check(len(sources) == 1 and bool(sources[0].sources), "the stream sent no sources")
    if require_query_id:
        _check(_query_id(sources[0].query_id) is not None, "the stream's sources event has no query_id")


def run_smoke(
    base_url: str,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_SECONDS,
    job_timeout: float = DEFAULT_JOB_TIMEOUT_SECONDS,
    request_timeout: float = REQUEST_TIMEOUT_SECONDS,
    require_feedback: bool = False,
) -> QueryResponse:
    """Run the whole check; returns the /query answer, raises SmokeFailure on failure.

    The answer is rated through POST /feedback when it carries a ``query_id``;
    ``require_feedback`` makes a missing ``query_id`` (engine capture off) a failure.

    Every request is bounded by ``request_timeout``, so a hung service fails the check
    instead of stalling it.
    """
    try:
        with Client(base_url=base_url, timeout=httpx2.Timeout(request_timeout)) as client:
            wait_ready(client, ready_timeout)
            ingest_sample_corpus(client, job_timeout)
            answer = check_query(client)
            check_feedback(client, answer, require_feedback)
            check_stream(client, require_query_id=require_feedback)
    except httpx2.TimeoutException as e:
        raise SmokeFailure(f"a request took longer than {request_timeout:g}s ({type(e).__name__})") from e
    except httpx2.HTTPError as e:
        raise SmokeFailure(f"the service could not be reached: {type(e).__name__}: {e}") from e
    return answer


def _seconds(name: str, default: float) -> float:
    value = os.environ.get(name)
    try:
        return float(value) if value else default
    except ValueError:
        raise SmokeFailure(f"{name} must be a number of seconds, not {value!r}") from None


def main(argv: list[str]) -> int:
    base_url = argv[1] if len(argv) > 1 else "http://localhost:8080"
    try:
        answer = run_smoke(
            base_url,
            ready_timeout=_seconds(READY_TIMEOUT_ENV, DEFAULT_READY_TIMEOUT_SECONDS),
            job_timeout=_seconds(JOB_TIMEOUT_ENV, DEFAULT_JOB_TIMEOUT_SECONDS),
            request_timeout=_seconds(REQUEST_TIMEOUT_ENV, REQUEST_TIMEOUT_SECONDS),
            require_feedback=os.environ.get(REQUIRE_FEEDBACK_ENV) == "1",
        )
    except SmokeFailure as failure:
        print(f"smoke: FAILED: {failure}", file=sys.stderr)
        return 1
    source = answer.sources[0]
    print(f"smoke: passed. Answer cites {source.document_id} (score {source.score:.3f}): {answer.answer[:120]}")
    if _query_id(answer.query_id) is not None:
        print("smoke: rated the answer through POST /feedback")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
