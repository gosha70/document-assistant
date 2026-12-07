"""The committed openapi.json and the generated client (spec R4.1, R4.8, SC3).

- The app's schema equals the committed openapi.json (regenerate both when the API changes).
- FastAPI's default validation schemas appear nowhere: every route declares its own 422.
- The generated client uploads, queries and parses every declared error.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from io import BytesIO
from pathlib import Path

import httpx2

from rag_service.app import create_app
from rag_service_client import Client
from rag_service_client.api.default import get_ingest_job, ingest, query, ready
from rag_service_client.models import (
    ErrorResponse,
    IngestAccepted,
    IngestIngestUpload,
    IngestIngestUploadDuplicateStrategy,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
)
from rag_service_client.types import File
from tests.conftest import make_settings
from tests.fake_engine import FakeEngine

OPENAPI_FILE = Path(__file__).resolve().parent.parent / "openapi.json"


def committed() -> dict:
    return json.loads(OPENAPI_FILE.read_text())


def test_app_schema_matches_committed_openapi(settings):
    current = json.dumps(create_app(settings).openapi(), indent=2, sort_keys=True) + "\n"
    assert current == OPENAPI_FILE.read_text(), (
        "openapi.json is out of date: regenerate it and client/ (README, 'Regenerating openapi.json and the client')"
    )


def test_no_default_validation_schemas():
    text = OPENAPI_FILE.read_text()
    assert "HTTPValidationError" not in text and '"ValidationError"' not in text


def test_title_and_ingest_body():
    spec = committed()
    assert spec["info"]["title"] == "RAG Service API"
    body = spec["paths"]["/ingest"]["post"]["requestBody"]
    assert body["required"] is True
    multipart = body["content"]["multipart/form-data"]
    schema = multipart["schema"]
    assert schema["title"] == "IngestUpload" and schema["required"] == ["files"]
    assert schema["properties"]["files"] == {
        "type": "array",
        "items": {"type": "string", "format": "binary"},
        "minItems": 1,
    }
    assert schema["properties"]["duplicate_strategy"]["enum"] == ["check", "replace", "add", "skip"]
    assert "files" in multipart["encoding"]


def test_every_route_declares_its_errors():
    spec = committed()
    expected = {
        ("/ingest", "post"): {"202", "408", "413", "415", "422", "429", "503"},
        ("/ingest/{job_id}", "get"): {"200", "404", "422"},
        ("/ingest/{job_id}", "delete"): {"200", "404", "409", "422"},
        ("/query", "post"): {"200", "422", "502", "503", "504"},
        ("/query/stream", "post"): {"200", "422", "502", "503", "504"},
        ("/ready", "get"): {"200", "503"},
    }
    for (path, method), statuses in expected.items():
        responses = spec["paths"][path][method]["responses"]
        assert set(responses) == statuses, (path, method)
        for status in statuses - {"200", "202"}:
            ref = responses[status]["content"]["application/json"]["schema"]["$ref"]
            model = "ReadinessResponse" if path == "/ready" else "ErrorResponse"
            assert ref.endswith(f"/{model}"), (path, method, status)


def test_stream_event_models_are_components():
    spec = committed()
    components = spec["components"]["schemas"]
    assert {"TokenEvent", "SourcesEvent", "DoneEvent", "ErrorEvent"} <= set(components)
    stream = spec["paths"]["/query/stream"]["post"]["responses"]["200"]["content"]["text/event-stream"]["schema"]
    assert {ref["$ref"].rsplit("/", 1)[1] for ref in stream["oneOf"]} == {
        "TokenEvent",
        "SourcesEvent",
        "DoneEvent",
        "ErrorEvent",
    }


def test_generated_ingest_takes_files_and_duplicate_strategy():
    assert "body" in inspect.signature(ingest.sync_detailed).parameters
    fields = inspect.signature(IngestIngestUpload).parameters
    assert {"files", "duplicate_strategy"} <= set(fields)


def run_with_client(tmp_path, engine: FakeEngine, scenario, **overrides):
    """Run ``scenario(client, state)`` with the generated async client against the in-process app."""
    settings = make_settings(tmp_path, **overrides)
    app = create_app(settings, engine_transport=engine.transport())

    async def main():
        async with app.router.lifespan_context(app):
            client = Client(base_url="http://gateway.test", httpx_args={"transport": httpx2.ASGITransport(app=app)})
            async with client:
                return await scenario(client, app.state.gateway)

    return asyncio.run(main())


def test_generated_client_round_trip(tmp_path):
    engine = FakeEngine()

    async def scenario(client, state):
        upload = IngestIngestUpload(
            files=[File(payload=BytesIO(b"# Notes\ncontent"), file_name="notes.md")],
            duplicate_strategy=IngestIngestUploadDuplicateStrategy.REPLACE,
        )
        accepted = await ingest.asyncio_detailed(client=client, body=upload, x_client_id="sdk")
        assert accepted.status_code == 202 and isinstance(accepted.parsed, IngestAccepted)
        job_id = accepted.parsed.job_id
        for _ in range(200):
            job = await get_ingest_job.asyncio(job_id, client=client, x_client_id="sdk")
            if job.status.value in ("succeeded", "failed"):
                break
            await asyncio.sleep(0.02)
        assert job.status.value == "succeeded"
        answer = await query.asyncio(client=client, body=QueryRequest(question="What is in my notes?"))
        assert isinstance(answer, QueryResponse) and answer.sources and answer.sources[0].document_id == "guide.md"
        return engine.last("/ingest")

    sent = run_with_client(tmp_path, engine, scenario)
    assert sent["files"] == [{"filename": "notes.md", "content": "# Notes\ncontent"}]
    assert sent["duplicate_strategy"] == "replace"


def test_generated_client_parses_declared_errors(tmp_path):
    engine = FakeEngine()
    engine.ready_status = 503

    async def scenario(client, state):
        http = client.get_async_httpx_client()
        wrong_type = await http.post("/ingest", content=b"{}", headers={"content-type": "application/json"})
        parsed_415 = ingest._build_response(client=client, response=wrong_type).parsed

        bad_query = await query.asyncio_detailed(client=client, body=QueryRequest(question=""))
        missing_job = await get_ingest_job.asyncio_detailed("a" * 32, client=client)
        not_ready = await ready.asyncio_detailed(client=client)
        return wrong_type.status_code, parsed_415, bad_query, missing_job, not_ready

    status_415, parsed_415, bad_query, missing_job, not_ready = run_with_client(tmp_path, engine, scenario)
    assert status_415 == 415 and isinstance(parsed_415, ErrorResponse) and parsed_415.code.value == "invalid_request"
    assert bad_query.status_code == 422 and isinstance(bad_query.parsed, ErrorResponse)
    assert missing_job.status_code == 404 and isinstance(missing_job.parsed, ErrorResponse)
    assert missing_job.parsed.code.value == "not_found"
    assert not_ready.status_code == 503 and isinstance(not_ready.parsed, ReadinessResponse)
    assert not_ready.parsed.code.value == "engine_unavailable"


def test_generated_client_parses_queue_full(tmp_path):
    engine = FakeEngine()

    async def scenario(client, state):
        state.jobs._in_admission = 10**6  # no free slot
        upload = IngestIngestUpload(files=[File(payload=BytesIO(b"x"), file_name="a.txt")])
        try:
            return await ingest.asyncio_detailed(client=client, body=upload)
        finally:
            state.jobs._in_admission = 0

    resp = run_with_client(tmp_path, engine, scenario)
    assert resp.status_code == 429 and isinstance(resp.parsed, ErrorResponse)
    assert resp.parsed.code.value == "ingest_queue_full" and resp.headers["retry-after"]
