"""Request, response and event models of the service API (spec R4.1–R4.4, R4.12, R4.13)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ErrorCode = Literal[
    "llm_timeout",
    "embedding_failure",
    "invalid_request",
    "invalid_corpus",
    "upload_timeout",
    "ingest_queue_full",
    "not_found",
    "job_running",
    "duplicate_documents",
    "shutting_down",
    "engine_incompatible",
    "engine_unavailable",
    "engine_auth_failed",
    "engine_error",
    "feedback_disabled",
]


class ErrorResponse(BaseModel):
    code: ErrorCode
    message: str
    request_id: str


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class QueryRequest(BaseModel):
    """Stateless query: the client sends the history it wants considered (spec R4.2)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    history: list[HistoryTurn] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1)
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class Source(BaseModel):
    """One citation (spec R4.3)."""

    document_id: str
    chunk_id: Optional[str]
    page: Optional[int]
    score: Optional[float]
    score_type: Optional[Literal["reranker"]]
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    outcome: Literal["ok", "empty_retrieval"]
    request_id: str
    # Id for POST /feedback; null when the engine does not capture queries.
    query_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    """A rating of one answer, by the ``query_id`` it came with."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    rating: Literal["up", "down"]
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    query_id: str
    rating: Literal["up", "down"]
    outcome: Literal["ok"]
    request_id: str


class AuditDropped(BaseModel):
    queue_full: int
    write_failed: int
    shutdown: int


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    code: Optional[Literal["engine_unavailable", "engine_incompatible", "shutting_down"]]
    ingest_accepting: bool
    audit_dropped: AuditDropped
    request_id: str


class IngestAccepted(BaseModel):
    job_id: str
    status: Literal["queued"]


class IngestJob(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created_at: str
    updated_at: str
    file_count: int
    document_count: Optional[int]
    error_code: Optional[str]
    duplicate_filenames: list[str]


# /query/stream events (spec R4.13): `token* (sources done | error)`
class TokenEvent(BaseModel):
    type: Literal["token"]
    content: str


class SourcesEvent(BaseModel):
    type: Literal["sources"]
    sources: list[Source]
    # Id for POST /feedback; null when the engine does not capture queries.
    query_id: Optional[str] = None


class DoneEvent(BaseModel):
    type: Literal["done"]
    outcome: Literal["ok", "empty_retrieval"]
    request_id: str


class ErrorEvent(BaseModel):
    type: Literal["error"]
    code: ErrorCode
    message: str
    request_id: str
