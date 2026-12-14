"""POST /feedback: a user's rating of one captured answer (specs/rag-feedback-loop, R4)."""

import logging
import sqlite3
from http import HTTPStatus
from typing import Any

from fastapi import APIRouter

from src.api.contract import (
    CODE_ENGINE_ERROR,
    CODE_FEEDBACK_DISABLED,
    CODE_INVALID_REQUEST,
    CODE_OK,
    CODE_UNKNOWN_QUERY,
    DESCRIPTION_INTERNAL_ERROR,
    DESCRIPTION_INVALID_REQUEST,
    DESCRIPTION_NOT_FOUND,
    DESCRIPTION_UNAVAILABLE,
)
from src.api.errors import INTERNAL_ERROR_DETAIL, EngineHTTPException
from src.api.schemas import ErrorResponse, FeedbackRequest, FeedbackResponse, ValidationErrorResponse
from src.config.settings import get_settings
from src.utils.feedback_store import get_feedback_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["feedback"])

_FEEDBACK_ERRORS: dict[int | str, dict[str, Any]] = {
    HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse, "description": DESCRIPTION_NOT_FOUND},
    HTTPStatus.UNPROCESSABLE_ENTITY.value: {
        "model": ErrorResponse | ValidationErrorResponse,
        "description": DESCRIPTION_INVALID_REQUEST,
    },
    HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse, "description": DESCRIPTION_INTERNAL_ERROR},
    HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse, "description": DESCRIPTION_UNAVAILABLE},
}


@router.post("/feedback", response_model=FeedbackResponse, responses=_FEEDBACK_ERRORS)
def feedback(request: FeedbackRequest):
    """Rate an answer by the `query_id` it came with. A later rating of the same query replaces it."""
    try:
        store = get_feedback_store()
    except (sqlite3.Error, OSError) as e:
        logger.error(f"Feedback store unavailable: {e}", exc_info=True)
        raise EngineHTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, INTERNAL_ERROR_DETAIL, CODE_ENGINE_ERROR) from e
    if store is None:
        raise EngineHTTPException(
            HTTPStatus.SERVICE_UNAVAILABLE, "Feedback capture is disabled", CODE_FEEDBACK_DISABLED
        )

    max_chars = get_settings().feedback.max_comment_chars
    if request.comment is not None and len(request.comment) > max_chars:
        raise EngineHTTPException(
            HTTPStatus.UNPROCESSABLE_ENTITY, f"comment must be at most {max_chars} characters", CODE_INVALID_REQUEST
        )

    try:
        found = store.set_feedback(request.query_id, request.rating, request.comment)
    except (sqlite3.Error, OSError) as e:
        logger.error(f"Feedback write failed: {e}", exc_info=True)
        raise EngineHTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, INTERNAL_ERROR_DETAIL, CODE_ENGINE_ERROR) from e

    if not found:
        raise EngineHTTPException(HTTPStatus.NOT_FOUND, "Unknown query_id", CODE_UNKNOWN_QUERY)
    return FeedbackResponse(query_id=request.query_id, rating=request.rating, code=CODE_OK)
