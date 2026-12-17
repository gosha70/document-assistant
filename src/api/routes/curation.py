"""Curation of captured queries in the admin console (issue #154).

The same operations as ``python -m eval.curate`` (stats, list, show, promote, reject, cases,
review, export), through the shared rules in ``src.utils.curation``. These routes return real
user questions, answers and excerpts, so they refuse unless auth is enabled with an admin token
(the auth middleware then requires that token for every ``/admin`` path).
"""

import json
import logging
import sqlite3
from contextlib import contextmanager
from http import HTTPStatus
from typing import Any, Iterator, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from src.api.schemas import CurationPromoteRequest, CurationRejectRequest, CurationReviewRequest
from src.config.settings import get_settings
from src.utils import curation
from src.utils.curation import InvalidRequest, NotFound, Refusal
from src.utils.feedback_store import (
    CASE_STATUSES,
    CURATION_REJECTED,
    CURATION_STATUSES,
    FeedbackStore,
    get_feedback_store,
)

logger = logging.getLogger(__name__)

# Sanity bound for `since_days` (a larger value overflows the date arithmetic).
MAX_SINCE_DAYS = 36500
AUTH_REQUIRED_DETAIL = "Curation shows captured user questions: enable auth with an admin token (auth.enabled)"
CAPTURE_DISABLED_DETAIL = "Query capture is disabled (feedback.enabled)"
STORE_UNAVAILABLE_DETAIL = "Feedback store unavailable"
STORE_BUSY_DETAIL = "Feedback store busy or failing (for example a CLI purge holding the lock); try again"
EXPORT_MEDIA_TYPE = "application/json"

Rating = Literal[curation.RATINGS]  # type: ignore[valid-type]
Outcome = Literal[curation.OUTCOMES]  # type: ignore[valid-type]
CurationStatus = Literal[CURATION_STATUSES]  # type: ignore[valid-type]
CaseStatus = Literal[CASE_STATUSES]  # type: ignore[valid-type]


def require_curation_access() -> None:
    """Refuse unless auth is on with an admin token (the middleware has then checked it)."""
    auth = get_settings().auth
    if not auth.enabled or not auth.admin_token:
        raise HTTPException(HTTPStatus.FORBIDDEN, AUTH_REQUIRED_DETAIL)


router = APIRouter(
    prefix="/admin/curation", tags=["admin", "curation"], dependencies=[Depends(require_curation_access)]
)


def store_or_error() -> FeedbackStore:
    try:
        store = get_feedback_store()
    except (sqlite3.Error, OSError) as e:
        logger.error(f"Feedback store unavailable: {e}", exc_info=True)
        raise HTTPException(HTTPStatus.INTERNAL_SERVER_ERROR, STORE_UNAVAILABLE_DETAIL) from e
    if store is None:
        raise HTTPException(HTTPStatus.SERVICE_UNAVAILABLE, CAPTURE_DISABLED_DETAIL)
    return store


@contextmanager
def curation_errors() -> Iterator[None]:
    """A rule's refusal or a store error as an HTTP status, with the reason as the detail."""
    try:
        yield
    except NotFound as e:
        raise HTTPException(HTTPStatus.NOT_FOUND, str(e)) from e
    except InvalidRequest as e:
        raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(e)) from e
    except Refusal as e:
        raise HTTPException(HTTPStatus.CONFLICT, str(e)) from e
    except sqlite3.Error as e:
        logger.error(f"Curation store operation failed: {e}", exc_info=True)
        raise HTTPException(HTTPStatus.SERVICE_UNAVAILABLE, STORE_BUSY_DETAIL) from e


def list_limit(limit: Optional[int]) -> int:
    """The requested row limit, or the configured default; refused above the configured maximum."""
    settings = get_settings().feedback
    if limit is None:
        return settings.curation_list_limit
    if limit > settings.curation_list_max:
        raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, f"limit must be at most {settings.curation_list_max}")
    return limit


@router.get("/stats")
def stats(
    since_days: Optional[int] = Query(default=None, ge=1, le=MAX_SINCE_DAYS), collection: Optional[str] = None
) -> dict[str, Any]:
    """Quality signals: outcomes, ratings, corrective retrieval, verification, cases by status."""
    with curation_errors():
        return curation.stats(store_or_error(), since_days=since_days, collection=collection)


@router.get("/queries")
def list_queries(
    rating: Optional[Rating] = None,
    outcome: Optional[Outcome] = None,
    status: Optional[CurationStatus] = None,
    collection: Optional[str] = None,
    limit: Optional[int] = Query(default=None, ge=1),
) -> list[dict[str, Any]]:
    """Captured queries, newest first (`feedback.curation_list_limit` rows unless `limit` is given)."""
    rows = list_limit(limit)
    with curation_errors():
        return store_or_error().list_queries(
            rating=rating, outcome=outcome, collection=collection, status=status, limit=rows
        )


@router.get("/queries/{query_id}")
def query_detail(query_id: str) -> dict[str, Any]:
    """One query with numbered sources (the numbers `sources` takes) and its open case."""
    with curation_errors():
        return curation.query_detail(store_or_error(), query_id)


@router.post("/queries/{query_id}/promote")
def promote(query_id: str, request: CurationPromoteRequest) -> dict[str, Any]:
    """Freeze a query into an active eval case (the rules of `curate promote`)."""
    with curation_errors():
        case_id, label = curation.promote(
            store_or_error(),
            query_id,
            sources=request.sources,
            passages=request.passages,
            distractors=request.distractors,
            question=request.question,
            case_type=request.type,
            ground_truth=request.ground_truth,
            note=request.note,
        )
    return {"case_id": case_id, "type": label.type, "context_count": len(label.contexts)}


@router.post("/queries/{query_id}/reject")
def reject(query_id: str, request: CurationRejectRequest) -> dict[str, Any]:
    """Mark a query as not useful for evaluation."""
    with curation_errors():
        curation.reject(store_or_error(), query_id, request.note)
    return {"query_id": query_id, "curation_status": CURATION_REJECTED}


@router.get("/cases")
def list_cases(
    status: Optional[CaseStatus] = None,
    collection: Optional[str] = None,
    limit: Optional[int] = Query(default=None, ge=1),
) -> list[dict[str, Any]]:
    """Eval cases, oldest review first (`feedback.curation_list_limit` rows unless `limit` is given)."""
    rows = list_limit(limit)
    with curation_errors():
        return store_or_error().list_cases(status=status, collection=collection, limit=rows)


@router.get("/cases/{case_id}")
def case_detail(case_id: str) -> dict[str, Any]:
    """One case with numbered frozen contexts (the numbers `sources` takes in a review)."""
    with curation_errors():
        return curation.case_detail(store_or_error(), case_id)


@router.post("/cases/{case_id}/review")
def review(case_id: str, request: CurationReviewRequest) -> dict[str, Any]:
    """Accept, retire or relabel a case (the rules of `curate review`)."""
    with curation_errors():
        status = curation.review(
            store_or_error(),
            case_id,
            accept=request.accept,
            retire=request.retire,
            sources=request.sources,
            passages=request.passages,
            distractors=request.distractors,
            question=request.question,
            note=request.note,
        )
    return {"case_id": case_id, "status": status}


@router.get("/export")
def export(
    collection: str = Query(min_length=1),
    allow_unknown_provenance: bool = False,
    allow_mixed_provenance: bool = False,
) -> Response:
    """A collection's active cases as an eval dataset, downloaded (the engine host keeps no copy)."""
    with curation_errors():
        store = store_or_error()
        dataset = curation.build_dataset(
            store.list_cases(collection=collection),
            collection,
            allow_unknown=allow_unknown_provenance,
            allow_mixed=allow_mixed_provenance,
        )
    return Response(
        content=json.dumps(dataset, indent=2, ensure_ascii=False) + "\n",
        media_type=EXPORT_MEDIA_TYPE,
        headers={
            "Content-Disposition": f'attachment; filename="{curation.export_filename(collection)}"',
            "Cache-Control": "no-store",
        },
    )
