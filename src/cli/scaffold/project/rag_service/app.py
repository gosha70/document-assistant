"""The gateway application (spec R4.1).

A small FastAPI service over the document-assistant engine's HTTP API. Routes declare every
error status they can return, with ``ErrorResponse`` (``ReadinessResponse`` for ``/ready``),
so the generated client parses each one.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any, Optional

import anyio
import httpx
from fastapi import FastAPI, Header, Path as PathParam, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic.json_schema import models_json_schema

from rag_service import contract
from rag_service.audit import AuditLog
from rag_service.auth import AuthPlaceholderMiddleware
from rag_service.citations import to_source
from rag_service.config import Settings
from rag_service.engine import EngineClient
from rag_service.errors import GatewayError, error_responses, register_error_handlers, validation_error_handler
from rag_service.jobs import JobStore
from rag_service.request_id import RequestIdMiddleware, current_request_id
from rag_service.schemas import (
    AuditDropped,
    DoneEvent,
    ErrorEvent,
    FeedbackRequest,
    FeedbackResponse,
    IngestAccepted,
    IngestJob,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
    SourcesEvent,
    TokenEvent,
)
from rag_service.spool import prepare_spool
from rag_service.streaming import StreamResult, gateway_events, sse
from rag_service.upload import receive_upload

logger = logging.getLogger(__name__)

UNKNOWN_LLM_MODEL = "unknown"
JOB_ID_PATTERN = "^[0-9a-f]{32}$"
CLIENT_ID_MAX_CHARS = 128
GENERATION_PATHS = frozenset({"/query", "/query/stream"})

ClientIdHeader = Header(default=None, alias=contract.HEADER_CLIENT_ID, max_length=CLIENT_ID_MAX_CHARS)

_INGEST_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "title": "IngestUpload",
                    "type": "object",
                    "required": [contract.FIELD_FILES],
                    "properties": {
                        contract.FIELD_FILES: {
                            "type": "array",
                            "items": {"type": "string", "format": "binary"},
                            "minItems": 1,
                        },
                        contract.FIELD_DUPLICATE_STRATEGY: {
                            "type": "string",
                            "enum": list(contract.DUPLICATE_STRATEGIES),
                        },
                    },
                },
                "encoding": {contract.FIELD_FILES: {"contentType": "application/octet-stream"}},
            }
        },
    }
}

_STREAM_DESCRIPTION = (
    "Server-sent events. Each `data:` line is one JSON event: `TokenEvent`* then either "
    "`SourcesEvent` and `DoneEvent`, or one `ErrorEvent`."
)


@dataclass
class GatewayState:
    settings: Settings
    engine: EngineClient
    audit: AuditLog
    jobs: Optional[JobStore] = None
    spool: Optional[Path] = None
    shutting_down: bool = False
    llm_model: str = UNKNOWN_LLM_MODEL
    _signal_restore: list[Any] = field(default_factory=list)

    def begin_shutdown(self) -> None:
        """Stop admitting and abort uploads in progress (called on SIGTERM and at shutdown)."""
        self.shutting_down = True
        if self.jobs is not None:
            self.jobs.stop_admitting()


def _client_id(value: Optional[str]) -> str:
    return value or contract.ANONYMOUS_CLIENT


def _install_sigterm(state: GatewayState) -> None:
    """Chain a SIGTERM handler so shutdown starts at once (uvicorn waits for in-flight requests
    before running the lifespan shutdown; uploads must not outlive the signal)."""
    try:
        loop = asyncio.get_running_loop()
        previous = signal.getsignal(signal.SIGTERM)

        def on_sigterm(signum: int, frame: Any) -> None:
            loop.call_soon_threadsafe(state.begin_shutdown)
            if callable(previous):
                previous(signum, frame)

        signal.signal(signal.SIGTERM, on_sigterm)
        state._signal_restore.append(previous)
    except ValueError:
        # Not on the main thread (e.g. some test runners): shutdown still begins in the lifespan.
        pass


def create_app(settings: Settings, engine_transport: Optional[httpx.AsyncBaseTransport] = None) -> FastAPI:
    engine = EngineClient(settings.engine, transport=engine_transport)
    state = GatewayState(settings=settings, engine=engine, audit=AuditLog(settings.audit))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state.spool = prepare_spool(settings.ingest.spool_dir)
        state.jobs = JobStore(settings.ingest, engine, state.spool)
        state.audit.start()
        state.jobs.start()
        _install_sigterm(state)
        await refresh_llm_model()
        try:
            yield
        finally:
            state.begin_shutdown()
            await state.jobs.shutdown(settings.ingest.shutdown_grace_seconds)
            await asyncio.to_thread(state.audit.close)
            await engine.aclose()
            for previous in state._signal_restore:
                try:
                    signal.signal(signal.SIGTERM, previous)
                except (ValueError, TypeError):
                    pass

    async def refresh_llm_model() -> None:
        """Record the engine's LLM model for audit records (best effort; /ready refreshes it)."""
        try:
            status = await engine.status()
        except GatewayError:
            return
        state.llm_model = str(status.get("llm_model") or UNKNOWN_LLM_MODEL)

    app = FastAPI(title=contract.API_TITLE, version=contract.API_VERSION, lifespan=lifespan)
    app.state.gateway = state
    register_error_handlers(app)
    app.add_middleware(AuthPlaceholderMiddleware)
    app.add_middleware(RequestIdMiddleware)

    def admitting_jobs() -> JobStore:
        if state.jobs is None or state.shutting_down:
            raise GatewayError(
                HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_SHUTTING_DOWN, "The service is shutting down."
            )
        return state.jobs

    def job_store() -> JobStore:
        assert state.jobs is not None, "the lifespan creates the job store before serving"
        return state.jobs

    def audit(
        started: float,
        client_id: str,
        outcome: str,
        source_ids: list[str],
        question: Optional[str],
        answer: Optional[str],
    ) -> None:
        record: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "request_id": current_request_id(),
            "client_id": client_id,
            "llm_model": state.llm_model,
            "outcome": outcome,
            "source_ids": source_ids,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
        }
        if state.audit.include_text:
            record["question"] = question
            record["answer"] = answer
        state.audit.record(record)

    async def audited_validation_error(request: Request, exc: Exception) -> JSONResponse:
        """A rejected /query or /query/stream request is still a generation: audit it (R4.13)."""
        response = await validation_error_handler(request, exc)
        if request.url.path in GENERATION_PATHS:
            client_id = _client_id(request.headers.get(contract.HEADER_CLIENT_ID))[:CLIENT_ID_MAX_CHARS]
            audit(time.monotonic(), client_id, contract.CODE_INVALID_REQUEST, [], None, None)
        return response

    app.add_exception_handler(RequestValidationError, audited_validation_error)

    @app.get("/health", operation_id="health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get(
        "/ready",
        operation_id="ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse, "description": "Not ready; see `code`"}},
    )
    async def ready() -> JSONResponse:
        code: Optional[str] = None
        if state.shutting_down:
            code = contract.CODE_SHUTTING_DOWN
        else:
            try:
                if not await engine.ready():
                    code = contract.CODE_ENGINE_UNAVAILABLE
                else:
                    status = await engine.status()
                    version = status.get("contract_version")
                    if not isinstance(version, int) or version < settings.engine.min_contract_version:
                        code = contract.CODE_ENGINE_INCOMPATIBLE
                    else:
                        state.llm_model = str(status.get("llm_model") or UNKNOWN_LLM_MODEL)
            except GatewayError:
                code = contract.CODE_ENGINE_UNAVAILABLE
        accepting = not state.shutting_down and state.jobs is not None and state.jobs.accepting
        body = ReadinessResponse(
            status=contract.STATUS_READY if code is None else contract.STATUS_NOT_READY,  # type: ignore[arg-type]
            code=code,  # type: ignore[arg-type]
            ingest_accepting=accepting,
            audit_dropped=AuditDropped(**state.audit.dropped()),
            request_id=current_request_id(),
        )
        return JSONResponse(status_code=200 if code is None else 503, content=body.model_dump())

    @app.post(
        "/ingest",
        operation_id="ingest",
        status_code=202,
        response_model=IngestAccepted,
        responses=error_responses(408, 413, 415, 422, 429, 503),
        openapi_extra=_INGEST_BODY,
    )
    async def ingest(request: Request, x_client_id: Optional[str] = ClientIdHeader) -> IngestAccepted:
        job = await receive_upload(
            request, settings.ingest, admitting_jobs(), state.spool or Path(), _client_id(x_client_id)
        )
        return IngestAccepted(job_id=job.job_id, status="queued")

    @app.get(
        "/ingest/{job_id}", operation_id="get_ingest_job", response_model=IngestJob, responses=error_responses(404, 422)
    )
    async def get_ingest_job(
        job_id: str = PathParam(pattern=JOB_ID_PATTERN), x_client_id: Optional[str] = ClientIdHeader
    ) -> IngestJob:
        return job_store().get(job_id, _client_id(x_client_id)).view()

    @app.delete(
        "/ingest/{job_id}",
        operation_id="cancel_ingest_job",
        response_model=IngestJob,
        responses=error_responses(404, 409, 422),
    )
    async def cancel_ingest_job(
        job_id: str = PathParam(pattern=JOB_ID_PATTERN), x_client_id: Optional[str] = ClientIdHeader
    ) -> IngestJob:
        return job_store().cancel(job_id, _client_id(x_client_id)).view()

    @app.post(
        "/query", operation_id="query", response_model=QueryResponse, responses=error_responses(422, 502, 503, 504)
    )
    async def query(body: QueryRequest, x_client_id: Optional[str] = ClientIdHeader) -> QueryResponse:
        started, client_id = time.monotonic(), _client_id(x_client_id)
        try:
            result = await engine.chat(body)
            try:
                sources = [to_source(item, settings.citations.snippet_chars) for item in result["sources"]]
            except (KeyError, TypeError, AttributeError, ValueError) as e:
                raise GatewayError(502, contract.CODE_ENGINE_ERROR, "The RAG engine returned malformed sources.") from e
        except GatewayError as e:
            audit(started, client_id, e.code, [], body.question, None)
            raise
        outcome = contract.OUTCOME_OK if sources else contract.CODE_EMPTY_RETRIEVAL
        audit(started, client_id, outcome, [s.document_id for s in sources], body.question, result["answer"])
        query_id = result.get("query_id")
        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            outcome=outcome,  # type: ignore[arg-type]
            request_id=current_request_id(),
            query_id=query_id if isinstance(query_id, str) else None,
        )

    @app.post(
        "/feedback",
        operation_id="feedback",
        response_model=FeedbackResponse,
        responses=error_responses(404, 422, 502, 503, 504),
    )
    async def feedback(body: FeedbackRequest, x_client_id: Optional[str] = ClientIdHeader) -> FeedbackResponse:
        """Rate an answer by the `query_id` it came with; a later rating of the same answer replaces it.

        Needs query capture on the engine (`feedback.enabled`), otherwise `feedback_disabled`.
        Not a generation, so it is not audited.
        """
        await engine.feedback(body)
        logger.info("feedback forwarded", extra={"client_id": _client_id(x_client_id), "rating": body.rating})
        return FeedbackResponse(
            query_id=body.query_id,
            rating=body.rating,
            outcome=contract.OUTCOME_FEEDBACK_SAVED,  # type: ignore[arg-type]
            request_id=current_request_id(),
        )

    @app.post(
        "/query/stream",
        operation_id="query_stream",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": _STREAM_DESCRIPTION,
                "content": {
                    "text/event-stream": {
                        "schema": {
                            "oneOf": [
                                {"$ref": "#/components/schemas/TokenEvent"},
                                {"$ref": "#/components/schemas/SourcesEvent"},
                                {"$ref": "#/components/schemas/DoneEvent"},
                                {"$ref": "#/components/schemas/ErrorEvent"},
                            ]
                        }
                    }
                },
            },
            **error_responses(422, 502, 503, 504),
        },
    )
    async def query_stream(body: QueryRequest, x_client_id: Optional[str] = ClientIdHeader) -> StreamingResponse:
        started, client_id = time.monotonic(), _client_id(x_client_id)
        opened = engine.chat_stream(body)
        try:
            response = await opened.__aenter__()
        except GatewayError as e:
            audit(started, client_id, e.code, [], body.question, None)
            raise

        result = StreamResult()

        async def events() -> AsyncIterator[str]:
            try:
                async for event in gateway_events(response.aiter_lines(), settings.citations.snippet_chars, result):
                    yield sse(event)
            finally:
                with anyio.CancelScope(shield=True):
                    await opened.__aexit__(None, None, None)
                outcome = result.outcome or contract.OUTCOME_CLIENT_DISCONNECTED
                answer = "".join(result.answer_parts) if result.outcome else None
                audit(started, client_id, outcome, result.source_ids, body.question, answer)

        return StreamingResponse(events(), media_type="text/event-stream")

    def openapi() -> dict[str, Any]:
        """FastAPI's schema plus the stream event models, which no route body references directly."""
        if app.openapi_schema is None:
            schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
            _, definitions = models_json_schema(
                [(model, "serialization") for model in STREAM_EVENT_MODELS], ref_template=COMPONENT_REF
            )
            schema.setdefault("components", {}).setdefault("schemas", {}).update(definitions.get("$defs", {}))
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]
    return app


# Event models referenced by /query/stream's response; added to the OpenAPI components.
STREAM_EVENT_MODELS = (TokenEvent, SourcesEvent, DoneEvent, ErrorEvent)
COMPONENT_REF = "#/components/schemas/{model}"
