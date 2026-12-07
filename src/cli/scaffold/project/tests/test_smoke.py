"""End-to-end smoke test against a running stack (skipped unless RAG_SERVICE_URL is set).

    docker compose up -d
    RAG_SERVICE_URL=http://localhost:8080 pytest tests/test_smoke.py

Uploads the sample corpus with the generated client, waits for the job, and asserts that a
query returns a non-empty answer citing at least one source, also over the stream.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from client_stream import stream_query
from rag_service_client import Client
from rag_service_client.api.default import get_ingest_job, ingest, query, ready
from rag_service_client.models import (
    DoneEvent,
    IngestIngestUpload,
    IngestIngestUploadDuplicateStrategy,
    QueryRequest,
    QueryResponse,
    SourcesEvent,
)
from rag_service_client.types import File

BASE_URL = os.environ.get("RAG_SERVICE_URL")
SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample-corpus" / "document-assistant.md"
QUESTION = "What does the scaffold command generate?"
CLIENT_ID = "smoke-test"
READY_TIMEOUT_SECONDS = float(os.environ.get("SMOKE_READY_TIMEOUT_SECONDS", "600"))
JOB_TIMEOUT_SECONDS = float(os.environ.get("SMOKE_JOB_TIMEOUT_SECONDS", "600"))
POLL_SECONDS = 2.0

pytestmark = pytest.mark.skipif(not BASE_URL, reason="set RAG_SERVICE_URL to run against a live stack")


@pytest.fixture(scope="module")
def client():
    with Client(base_url=BASE_URL or "", timeout=None) as c:
        deadline = time.monotonic() + READY_TIMEOUT_SECONDS
        while ready.sync_detailed(client=c).status_code != 200:
            assert time.monotonic() < deadline, "the service did not become ready"
            time.sleep(POLL_SECONDS)
        yield c


def test_ingest_then_cited_answer(client):
    with SAMPLE.open("rb") as handle:
        upload = IngestIngestUpload(
            files=[File(payload=handle, file_name=SAMPLE.name)],
            duplicate_strategy=IngestIngestUploadDuplicateStrategy.REPLACE,
        )
        accepted = ingest.sync(client=client, body=upload, x_client_id=CLIENT_ID)
    assert accepted is not None and accepted.job_id
    deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
    while True:
        job = get_ingest_job.sync(accepted.job_id, client=client, x_client_id=CLIENT_ID)
        if job.status.value in ("succeeded", "failed", "cancelled"):
            break
        assert time.monotonic() < deadline, "the ingest job did not finish"
        time.sleep(POLL_SECONDS)
    assert job.status.value == "succeeded", job.error_code

    answer = query.sync(client=client, body=QueryRequest(question=QUESTION), x_client_id=CLIENT_ID)
    assert isinstance(answer, QueryResponse) and answer.answer.strip()
    assert answer.sources, "the answer cites no source"
    source = answer.sources[0]
    assert source.document_id and source.snippet and source.score_type is not None

    events = list(stream_query(client, QueryRequest(question=QUESTION), headers={"X-Client-ID": CLIENT_ID}))
    assert isinstance(events[-1], DoneEvent)
    sources = next(e for e in events if isinstance(e, SourcesEvent))
    assert sources.sources
