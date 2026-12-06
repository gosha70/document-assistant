import logging
from http import HTTPStatus
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from src.api.contract import (
    CODE_ENGINE_ERROR,
    CODE_STARTING,
    CODE_VECTORSTORE_UNAVAILABLE,
    DESCRIPTION_INTERNAL_ERROR,
    DESCRIPTION_UNAVAILABLE,
    ENGINE_CONTRACT_VERSION,
    NOT_READY_STATUS,
    READY_STATUS,
    UNKNOWN_LLM_MODEL,
)
from src.api.errors import INTERNAL_ERROR_DETAIL, EngineHTTPException
from src.api.schemas import ErrorResponse, NotReadyResponse, ReadyResponse, StatusResponse
from src.api.deps import get_vectorstore_backend, is_startup_complete
from src.config.settings import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["status"])


@router.get(
    "/status",
    response_model=StatusResponse,
    responses={
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse, "description": DESCRIPTION_INTERNAL_ERROR}
    },
)
def get_status():
    """Return current system status: document count, model info, backend."""
    try:
        return _status()
    except Exception as e:
        logger.error(f"Status error: {e}", exc_info=True)
        raise EngineHTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, INTERNAL_ERROR_DETAIL, CODE_ENGINE_ERROR) from e


def _status() -> StatusResponse:
    settings = get_settings()
    backend = get_vectorstore_backend()

    try:
        doc_count = backend.count(settings.vectorstore.collection_name)
    except Exception:
        doc_count = 0

    provenance = backend.get_embedding_provenance(settings.vectorstore.collection_name)
    embedding_model = provenance["model_name"] if provenance else "unknown"

    return StatusResponse(
        app_name=settings.app.name,
        document_count=doc_count,
        collection_name=settings.vectorstore.collection_name,
        embedding_model=embedding_model,
        vectorstore_backend=settings.vectorstore.backend,
        llm_model=settings.llm.model or UNKNOWN_LLM_MODEL,
        contract_version=ENGINE_CONTRACT_VERSION,
    )


def _not_ready(code: Literal["vectorstore_unavailable", "starting"]) -> JSONResponse:
    body = NotReadyResponse(status=NOT_READY_STATUS, code=code)
    return JSONResponse(status_code=HTTPStatus.SERVICE_UNAVAILABLE, content=body.model_dump())


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": NotReadyResponse, "description": DESCRIPTION_UNAVAILABLE}
    },
)
def get_ready():
    """Readiness: 200 once startup finished and the vector store answers; 503 otherwise.

    A missing collection is still ready (ingest creates it). Never creates a collection.
    """
    if not is_startup_complete():
        return _not_ready(CODE_STARTING)

    collection = get_settings().vectorstore.collection_name
    try:
        backend = get_vectorstore_backend()
        backend.ping()
        exists = backend.collection_exists(collection)
    except Exception as e:
        logger.warning(f"Readiness check failed: {type(e).__name__}: {e}")
        return _not_ready(CODE_VECTORSTORE_UNAVAILABLE)

    return ReadyResponse(status=READY_STATUS, collection_exists=exists)
