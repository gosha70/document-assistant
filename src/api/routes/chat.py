import json
import logging
from http import HTTPStatus
from typing import Any, NamedTuple, Optional, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api.contract import (
    CODE_CONFLICTING_HISTORY,
    CODE_ENGINE_UNAVAILABLE,
    CODE_INVALID_REQUEST,
    CODE_MIN_SCORE_UNAVAILABLE,
    DESCRIPTION_INTERNAL_ERROR,
    DESCRIPTION_INVALID_REQUEST,
    DESCRIPTION_UNAVAILABLE,
)
from src.api.errors import INTERNAL_ERROR_DETAIL, EngineHTTPException, chat_error, classify_chat_error
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorEvent,
    ErrorResponse,
    MetadataEvent,
    PipelineMetadata,
    SourceCitation,
    SourcesEvent,
    TokenEvent,
    ValidationErrorResponse,
    VerificationEvent,
)
from src.api.deps import get_orchestrator, get_vectorstore_backend, reranker_can_score
from src.api.query_capture import CapturingStreamingResponse, QueryCapture, QueryContext, build_provenance
from src.config.settings import get_settings
from src.rag.history import ConflictingHistoryError, Turn, bound_turns, format_history, resolve_use_history
from src.rag.orchestrator import QueryOrchestrator
from src.utils.feedback_store import (
    ENDPOINT_CHAT,
    ENDPOINT_CHAT_STREAM,
    OUTCOME_ANSWERED,
    OUTCOME_ERROR,
    OUTCOME_NO_SOURCE,
    get_feedback_store,
    report_store_unavailable,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

NO_DOCUMENTS_ANSWER = "No relevant documents found for your question."

# Declared error responses of both chat routes (every body carries `code`).
_CHAT_ERRORS: dict[int | str, dict[str, Any]] = {
    HTTPStatus.UNPROCESSABLE_ENTITY.value: {
        "model": Union[ErrorResponse, ValidationErrorResponse],
        "description": DESCRIPTION_INVALID_REQUEST,
    },
    HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse, "description": DESCRIPTION_INTERNAL_ERROR},
    HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse, "description": DESCRIPTION_UNAVAILABLE},
}
_STREAM_RESPONSES: dict[int | str, dict[str, Any]] = {
    HTTPStatus.OK.value: {
        "description": "Server-sent events: each `data:` line is a StreamEvent as JSON, then `data: [DONE]`.",
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    },
    **_CHAT_ERRORS,
}


class _Prepared(NamedTuple):
    orchestrator: QueryOrchestrator
    history: str
    min_score: Optional[float]
    use_history: bool
    turns: list[Turn]


def _prepare(request: ChatRequest) -> _Prepared:
    """Validate the request's optional fields and build its orchestrator.

    Returns the orchestrator, the formatted history, the effective ``min_score`` and the
    bounded history turns. Every failure is an HTTP error with a ``code``.
    """
    try:
        return _prepare_checked(request)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat preparation error: {e}", exc_info=True)
        raise chat_error(e) from e


def _prepare_checked(request: ChatRequest) -> _Prepared:
    settings = get_settings()
    turns = [(turn.role, turn.content) for turn in request.history or []]
    try:
        use_history = resolve_use_history(request.use_history, turns)
    except ConflictingHistoryError as e:
        raise EngineHTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(e), CODE_CONFLICTING_HISTORY) from e

    max_top_k = settings.retrieval.max_top_k
    if request.top_k is not None and request.top_k > max_top_k:
        raise EngineHTTPException(
            HTTPStatus.UNPROCESSABLE_ENTITY, f"top_k must be at most {max_top_k}", CODE_INVALID_REQUEST
        )

    min_score = request.min_score if request.min_score is not None else settings.retrieval.min_score
    if min_score is not None and not reranker_can_score():
        raise EngineHTTPException(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            "min_score compares reranker relevance, but reranking is disabled",
            CODE_MIN_SCORE_UNAVAILABLE,
        )

    try:
        orchestrator = get_orchestrator(
            request.collection_name,
            request.template_type,
            use_history,
            request.top_k,
            request.document_id,
        )
    except RuntimeError as e:
        raise EngineHTTPException(HTTPStatus.SERVICE_UNAVAILABLE, str(e), CODE_ENGINE_UNAVAILABLE) from e

    bounded = bound_turns(turns, settings.history.max_turns, settings.history.max_chars)
    return _Prepared(orchestrator, format_history(bounded), min_score, use_history, bounded)


def _start_capture(request: ChatRequest, prepared: _Prepared, endpoint: str) -> Optional[QueryCapture]:
    """A capture for this query, or None when capture is off. Never fails the request."""
    try:
        store = get_feedback_store()
    except Exception as e:
        report_store_unavailable(e)
        return None
    if store is None:
        return None
    try:
        settings = get_settings()
        collection = request.collection_name or settings.vectorstore.collection_name
        history_used = prepared.use_history and bool(prepared.turns)
        context = QueryContext(
            endpoint=endpoint,
            question=request.question,
            collection_name=collection,
            template_type=request.template_type,
            top_k=request.top_k,
            min_score=prepared.min_score,
            history_used=history_used,
            turns=prepared.turns if history_used else [],
            provenance=build_provenance(
                settings,
                get_vectorstore_backend(),
                collection,
                reranker_can_score(),
                history_used,
                request.document_id,
            ),
        )
        return QueryCapture(store, settings, context)
    except Exception as e:
        store.report_write_error("capture_setup_failed", e)
        return None


def _sse(event: BaseModel, exclude_none: bool = False) -> str:
    return f"data: {json.dumps(event.model_dump(exclude_none=exclude_none))}\n\n"


@router.post("/chat", response_model=ChatResponse, responses=_CHAT_ERRORS)
def chat(request: ChatRequest):
    """Ask a question against the indexed corpus. Returns answer with source citations."""
    prepared = _prepare(request)
    capture = _start_capture(request, prepared, ENDPOINT_CHAT)

    try:
        result = prepared.orchestrator.run(
            request.question,
            history=prepared.history,
            score_sources=request.score_sources,
            min_score=prepared.min_score,
        )

        sources = [
            SourceCitation(
                file=s["file"],
                page=s.get("page"),
                excerpt=s["excerpt"],
                chunk_id=s.get("chunk_id"),
                search_type=s.get("search_type"),
                full_excerpt=s.get("full_excerpt"),
                score=s.get("score"),
                score_type=s.get("score_type"),
            )
            for s in result["sources"]
        ]

        response = ChatResponse(
            answer=result["answer"],
            sources=sources,
            metadata=result.get("metadata"),
        )

    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        if capture is not None:
            capture.record(OUTCOME_ERROR, error_code=classify_chat_error(e)[1])
        raise chat_error(e) from e

    if capture is not None:
        response.query_id = capture.record(
            OUTCOME_ANSWERED if result["sources"] else OUTCOME_NO_SOURCE,
            answer=result["answer"],
            sources=result["sources"],
            metadata=result.get("metadata") or {},
        )
    return response


@router.post("/chat/stream", responses=_STREAM_RESPONSES)
def chat_stream(request: ChatRequest):
    """Stream answer tokens via Server-Sent Events. Sources are sent as a final event."""
    prepared = _prepare(request)
    capture = _start_capture(request, prepared, ENDPOINT_CHAT_STREAM)

    try:
        documents, token_iter, get_sources, metadata = prepared.orchestrator.run_stream(
            request.question,
            history=prepared.history,
            score_sources=request.score_sources,
            min_score=prepared.min_score,
        )
    except Exception as e:
        logger.error(f"Stream setup error: {e}", exc_info=True)
        if capture is not None:
            capture.record(OUTCOME_ERROR, error_code=classify_chat_error(e)[1])
        raise chat_error(e) from e

    query_id = capture.insert_pending() if capture is not None else None

    if documents is None:

        def empty_stream():
            yield _sse(TokenEvent(content=NO_DOCUMENTS_ANSWER))
            if capture is not None:
                capture.complete(OUTCOME_NO_SOURCE, answer=NO_DOCUMENTS_ANSWER, metadata=metadata)
            yield _sse(SourcesEvent(sources=[], query_id=query_id))
            yield "data: [DONE]\n\n"

        return _stream_response(empty_stream(), capture, token_iter)

    def event_stream():
        parts: list[str] = []
        try:
            while True:
                # R2.7: no new iterator step after a disconnect (verification runs in the last one).
                if capture is not None and capture.cancelled.is_set():
                    return
                try:
                    token = next(token_iter)
                except StopIteration:
                    break
                parts.append(token)
                yield _sse(TokenEvent(content=token))
            sources = get_sources()
            if capture is not None:
                capture.complete(OUTCOME_ANSWERED, answer="".join(parts), sources=sources, metadata=metadata)
            yield _sse(SourcesEvent(sources=[SourceCitation(**s) for s in sources], query_id=query_id))
            if "verification" in metadata:
                yield _sse(VerificationEvent(result=metadata["verification"]))
            pipeline_meta = PipelineMetadata(
                decomposed_queries=metadata.get("decomposed_queries") or None,
                hyde_used=True if metadata.get("hyde_used") else None,
                retrieval_confidence=metadata.get("retrieval_confidence"),
                corrective_triggered=True if metadata.get("corrective_triggered") else None,
            )
            if pipeline_meta.model_dump(exclude_none=True):
                yield _sse(MetadataEvent(data=pipeline_meta), exclude_none=True)
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            _, code = classify_chat_error(e)
            if capture is not None:
                capture.complete(OUTCOME_ERROR, answer="".join(parts), metadata=metadata, error_code=code)
            yield _sse(ErrorEvent(detail=INTERNAL_ERROR_DETAIL, code=code))

    return _stream_response(event_stream(), capture, token_iter)


def _stream_response(content, capture: Optional[QueryCapture], token_iter) -> StreamingResponse:
    if capture is None:
        return StreamingResponse(content, media_type="text/event-stream")
    return CapturingStreamingResponse(content, capture=capture, token_iter=token_iter, media_type="text/event-stream")
