"""Error responses and the engine-to-gateway error mapping (spec R4.4)."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag_service import contract
from rag_service.request_id import current_request_id
from rag_service.schemas import ErrorResponse

# Engine codes (engine contract R2.6) → (gateway status, gateway code).
_ENGINE_CODES: dict[str, tuple[int, str]] = {
    "llm_timeout": (HTTPStatus.GATEWAY_TIMEOUT, contract.CODE_LLM_TIMEOUT),
    "embedding_failure": (HTTPStatus.BAD_GATEWAY, contract.CODE_EMBEDDING_FAILURE),
    "conflicting_history": (HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_REQUEST),
    "min_score_unavailable": (HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_REQUEST),
    "invalid_request": (HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_REQUEST),
    "missing_filename": (HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_CORPUS),
    "invalid_filename": (HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_CORPUS),
    "unsupported_file_type": (HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_CORPUS),
    "file_too_large": (HTTPStatus.REQUEST_ENTITY_TOO_LARGE, contract.CODE_INVALID_CORPUS),
    "duplicate_documents": (HTTPStatus.CONFLICT, contract.CODE_DUPLICATE_DOCUMENTS),
    "engine_unavailable": (HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_ENGINE_UNAVAILABLE),
    "engine_error": (HTTPStatus.BAD_GATEWAY, contract.CODE_ENGINE_ERROR),
    "ingest_failed": (HTTPStatus.BAD_GATEWAY, contract.CODE_ENGINE_ERROR),
    "unknown_query": (HTTPStatus.NOT_FOUND, contract.CODE_NOT_FOUND),
    "feedback_disabled": (HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_FEEDBACK_DISABLED),
}
# Engine statuses used only when the engine response carries no code.
_ENGINE_STATUSES: dict[int, tuple[int, str]] = {
    HTTPStatus.UNAUTHORIZED: (HTTPStatus.BAD_GATEWAY, contract.CODE_ENGINE_AUTH_FAILED),
    HTTPStatus.FORBIDDEN: (HTTPStatus.BAD_GATEWAY, contract.CODE_ENGINE_AUTH_FAILED),
    HTTPStatus.TOO_MANY_REQUESTS: (HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_ENGINE_UNAVAILABLE),
    HTTPStatus.SERVICE_UNAVAILABLE: (HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_ENGINE_UNAVAILABLE),
}
_UNCLASSIFIED = (HTTPStatus.BAD_GATEWAY, contract.CODE_ENGINE_ERROR)

_MESSAGES: dict[str, str] = {
    contract.CODE_LLM_TIMEOUT: "The language model did not answer in time.",
    contract.CODE_EMBEDDING_FAILURE: "The embedding model failed.",
    contract.CODE_INVALID_REQUEST: "The request is invalid.",
    contract.CODE_INVALID_CORPUS: "The uploaded documents were rejected.",
    contract.CODE_DUPLICATE_DOCUMENTS: "Some documents already exist in the collection.",
    contract.CODE_ENGINE_UNAVAILABLE: "The RAG engine is unavailable.",
    contract.CODE_ENGINE_AUTH_FAILED: "The gateway could not authenticate to the RAG engine.",
    contract.CODE_ENGINE_ERROR: "The RAG engine failed.",
    contract.CODE_FEEDBACK_DISABLED: "The RAG engine does not capture queries, so answers cannot be rated.",
}


class GatewayError(Exception):
    """An error the gateway answers with an ``ErrorResponse``."""

    def __init__(self, status: int, code: str, message: Optional[str] = None, headers: Optional[dict[str, str]] = None):
        super().__init__(message or _MESSAGES.get(code, code))
        self.status = int(status)
        self.code = code
        self.message = message or _MESSAGES.get(code, code)
        self.headers = headers


def engine_code(body: Any) -> Optional[str]:
    return body.get("code") if isinstance(body, dict) and isinstance(body.get("code"), str) else None


def map_engine_response(status: int, body: Any, retry_after: Optional[str] = None) -> GatewayError:
    """The gateway error for an engine non-2xx response: by engine ``code``, else by status.

    An engine ``Retry-After`` (for example on 429 or 503) is passed through on a 503.
    """
    code = engine_code(body)
    if code is not None:
        gateway_status, gateway_code = _ENGINE_CODES.get(code, _UNCLASSIFIED)
    else:
        gateway_status, gateway_code = _ENGINE_STATUSES.get(status, _UNCLASSIFIED)
    headers = (
        {contract.HEADER_RETRY_AFTER: retry_after}
        if retry_after and gateway_status == HTTPStatus.SERVICE_UNAVAILABLE
        else None
    )
    return GatewayError(gateway_status, gateway_code, headers=headers)


def map_transport_error(exc: httpx.HTTPError) -> GatewayError:
    """Connection failures → engine_unavailable; a timeout once connected → llm_timeout."""
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
        return GatewayError(HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_ENGINE_UNAVAILABLE)
    if isinstance(exc, httpx.TimeoutException):
        return GatewayError(HTTPStatus.GATEWAY_TIMEOUT, contract.CODE_LLM_TIMEOUT)
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.NetworkError)):
        return GatewayError(HTTPStatus.SERVICE_UNAVAILABLE, contract.CODE_ENGINE_UNAVAILABLE)
    return GatewayError(*_UNCLASSIFIED)


def error_body(code: str, message: str) -> dict[str, Any]:
    return ErrorResponse(code=code, message=message, request_id=current_request_id()).model_dump()  # type: ignore[arg-type]


def error_response(error: GatewayError) -> JSONResponse:
    return JSONResponse(status_code=error.status, content=error_body(error.code, error.message), headers=error.headers)


async def _gateway_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, GatewayError)
    return error_response(exc)


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    problems = "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors())
    return error_response(GatewayError(HTTPStatus.UNPROCESSABLE_ENTITY, contract.CODE_INVALID_REQUEST, problems))


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GatewayError, _gateway_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)


def error_responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """FastAPI ``responses`` declaring each status with ``ErrorResponse`` and a fixed description."""
    return {
        int(status): {"model": ErrorResponse, "description": f"Error ({int(status)}); see `code`"}
        for status in statuses
    }
