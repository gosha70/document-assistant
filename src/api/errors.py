"""Machine-readable error codes on engine HTTP errors.

Routes raise :class:`EngineHTTPException`, an ``HTTPException`` that also carries a
``code``; the handler renders ``{"detail": ..., "code": ...}``. Status codes and
``detail`` strings stay what they were, so clients that read only ``detail`` are
unaffected (and without the handler FastAPI still renders ``{"detail": ...}``).
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.contract import (
    CODE_EMBEDDING_FAILURE,
    CODE_ENGINE_ERROR,
    CODE_INVALID_REQUEST,
    CODE_LLM_TIMEOUT,
    CONTRACT_PATHS,
)
from src.rag.embeddings import EmbeddingFailure

INTERNAL_ERROR_DETAIL = "Internal server error"


class EngineHTTPException(HTTPException):
    """An HTTP error with a machine-readable ``code`` next to its ``detail``."""

    def __init__(self, status_code: int, detail: str, code: str):
        super().__init__(status_code=status_code, detail=detail)
        self.code = code


async def engine_http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, EngineHTTPException)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": exc.code},
        headers=exc.headers,
    )


async def validation_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """FastAPI's 422 body, plus ``code: invalid_request`` on contract routes (other routes unchanged)."""
    assert isinstance(exc, RequestValidationError)
    if request.url.path not in CONTRACT_PATHS:
        return await request_validation_exception_handler(request, exc)
    return JSONResponse(
        status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        content=jsonable_encoder({"detail": exc.errors(), "code": CODE_INVALID_REQUEST}),
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(EngineHTTPException, engine_http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)


ChatErrorCode = Literal["llm_timeout", "embedding_failure", "engine_error"]


def classify_chat_error(exc: BaseException) -> tuple[int, ChatErrorCode]:
    """Map a chat pipeline failure to ``(status, code)``.

    Only known types get a specific code: an OpenAI-client timeout (the LLM) and an
    embedding-model failure. The explicit ``raise ... from`` chain is followed so a
    wrapped error is still recognised; anything else is ``engine_error``. The status
    stays 500 for every code, as before the codes existed; clients tell failures apart
    by ``code``.
    """
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, openai.APITimeoutError):
            return HTTPStatus.INTERNAL_SERVER_ERROR, CODE_LLM_TIMEOUT
        if isinstance(current, EmbeddingFailure):
            return HTTPStatus.INTERNAL_SERVER_ERROR, CODE_EMBEDDING_FAILURE
        current = current.__cause__
    return HTTPStatus.INTERNAL_SERVER_ERROR, CODE_ENGINE_ERROR


def chat_error(exc: BaseException) -> EngineHTTPException:
    """The HTTP error for a chat pipeline failure, with the unchanged generic ``detail``."""
    status, code = classify_chat_error(exc)
    return EngineHTTPException(status_code=status, detail=INTERNAL_ERROR_DETAIL, code=code)
