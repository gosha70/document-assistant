import json
import logging
from http import HTTPStatus
from typing import Any, Optional, Union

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
from src.api.deps import get_orchestrator, reranker_can_score
from src.config.settings import get_settings
from src.rag.history import ConflictingHistoryError, bound_turns, format_history, resolve_use_history
from src.rag.orchestrator import QueryOrchestrator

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


def _prepare(request: ChatRequest) -> tuple[QueryOrchestrator, str, Optional[float]]:
    """Validate the request's optional fields and build its orchestrator.

    Returns the orchestrator, the formatted history and the effective ``min_score``.
    Every failure is an HTTP error with a ``code``.
    """
    try:
        return _prepare_checked(request)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat preparation error: {e}", exc_info=True)
        raise chat_error(e) from e


def _prepare_checked(request: ChatRequest) -> tuple[QueryOrchestrator, str, Optional[float]]:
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
        )
    except RuntimeError as e:
        raise EngineHTTPException(HTTPStatus.SERVICE_UNAVAILABLE, str(e), CODE_ENGINE_UNAVAILABLE) from e

    history = format_history(bound_turns(turns, settings.history.max_turns, settings.history.max_chars))
    return orchestrator, history, min_score


def _sse(event: BaseModel, exclude_none: bool = False) -> str:
    return f"data: {json.dumps(event.model_dump(exclude_none=exclude_none))}\n\n"


@router.post("/chat", response_model=ChatResponse, responses=_CHAT_ERRORS)
def chat(request: ChatRequest):
    """Ask a question against the indexed corpus. Returns answer with source citations."""
    orchestrator, history, min_score = _prepare(request)

    try:
        result = orchestrator.run(
            request.question,
            history=history,
            score_sources=request.score_sources,
            min_score=min_score,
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

        return ChatResponse(
            answer=result["answer"],
            sources=sources,
            metadata=result.get("metadata"),
        )

    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise chat_error(e) from e


@router.post("/chat/stream", responses=_STREAM_RESPONSES)
def chat_stream(request: ChatRequest):
    """Stream answer tokens via Server-Sent Events. Sources are sent as a final event."""
    orchestrator, history, min_score = _prepare(request)

    try:
        documents, token_iter, get_sources, metadata = orchestrator.run_stream(
            request.question,
            history=history,
            score_sources=request.score_sources,
            min_score=min_score,
        )
    except Exception as e:
        logger.error(f"Stream setup error: {e}", exc_info=True)
        raise chat_error(e) from e

    if documents is None:

        def empty_stream():
            yield _sse(TokenEvent(content=NO_DOCUMENTS_ANSWER))
            yield _sse(SourcesEvent(sources=[]))
            yield "data: [DONE]\n\n"

        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    def event_stream():
        try:
            for token in token_iter:
                yield _sse(TokenEvent(content=token))
            yield _sse(SourcesEvent(sources=[SourceCitation(**s) for s in get_sources()]))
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
            yield _sse(ErrorEvent(detail=INTERNAL_ERROR_DETAIL, code=code))

    return StreamingResponse(event_stream(), media_type="text/event-stream")
