from typing import Annotated, Any, Literal, Optional, Union
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    file: str
    page: Optional[int] = None
    excerpt: str
    chunk_id: Optional[str] = None
    search_type: Optional[str] = None
    full_excerpt: Optional[str] = None
    # Reranker relevance in [0, 1]; null when the source was not scored or reranking is disabled.
    score: Optional[float] = None
    score_type: Optional[Literal["reranker"]] = None


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    collection_name: Optional[str] = None
    # null (omitted) follows `history`: the history prompt variant iff turns are sent.
    use_history: Optional[bool] = None
    template_type: str = "generic"
    history: Optional[list[HistoryTurn]] = None
    # Final number of documents for generation; bounded by retrieval.max_top_k.
    top_k: Optional[int] = Field(default=None, ge=1)
    # Reranker-relevance threshold; null falls back to retrieval.min_score.
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # Score every final source with the reranker (one extra pass when not already scored).
    score_sources: bool = False
    # Search only this document: its file name, as citations return it in `file`.
    document_id: Optional[str] = Field(default=None, pattern=r"\S")


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    metadata: Optional[dict] = None
    # Id for POST /feedback; null when query capture is off or the query was not stored.
    query_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    query_id: str = Field(..., min_length=1)
    rating: Literal["up", "down"]
    # Bounded by feedback.max_comment_chars.
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    query_id: str
    rating: Literal["up", "down"]
    code: Literal["ok"]


class IngestRequest(BaseModel):
    collection_name: Optional[str] = None


class IngestResponse(BaseModel):
    message: str
    document_count: int
    collection_name: str
    replaced_count: int = 0
    code: Literal["ok"]


class StatusResponse(BaseModel):
    app_name: str
    document_count: int
    collection_name: str
    embedding_model: str
    vectorstore_backend: str
    llm_model: str
    contract_version: int


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    collection_exists: bool


class NotReadyResponse(BaseModel):
    status: Literal["not_ready"]
    code: Literal["vectorstore_unavailable", "starting"]


class CollectionInfo(BaseModel):
    name: str
    backend: str
    document_count: int
    persist_directory: Optional[str] = None
    embedding_model: Optional[str] = None


class JobInfo(BaseModel):
    id: str
    type: str
    status: str
    collection_name: Optional[str] = None
    progress: Optional[float] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class DuplicateFile(BaseModel):
    filename: str
    existing_chunk_count: int


class DuplicateDetectedResponse(BaseModel):
    message: str
    duplicates: list[DuplicateFile]
    collection_name: str
    code: Literal["duplicate_documents"]


class ChunkSample(BaseModel):
    id: str
    text: str
    metadata: dict


class ChunkSampleResponse(BaseModel):
    collection_name: str
    total_count: int
    chunks: list[ChunkSample]


class SourceInfo(BaseModel):
    filename: str
    chunk_count: int


class SourceListResponse(BaseModel):
    collection_name: str
    sources: list[SourceInfo]
    truncated: bool = False
    scanned_chunks: int = 0


class AlertInfoSchema(BaseModel):
    level: str
    metric: str
    current_value: float
    threshold: float
    message: str


class AlertsResponse(BaseModel):
    alerts: list[AlertInfoSchema]
    checked_at: str


class ReportSnapshot(BaseModel):
    timestamp: str
    uptime_seconds: float
    request_count: int
    error_count: int
    llm_call_count: int
    ingest_total_docs: int
    ingest_error_count: int
    retrieval_no_source_count: int


# Every machine-readable error code (src/api/contract.py); a new code is a contract change.
ErrorCode = Literal[
    "missing_filename",
    "invalid_filename",
    "unsupported_file_type",
    "invalid_duplicate_strategy",
    "file_too_large",
    "ingest_failed",
    "llm_timeout",
    "embedding_failure",
    "engine_error",
    "conflicting_history",
    "min_score_unavailable",
    "engine_unavailable",
    "invalid_request",
    "unknown_query",
    "feedback_disabled",
]


class ErrorResponse(BaseModel):
    detail: str
    code: ErrorCode


class ValidationErrorResponse(BaseModel):
    """FastAPI's request-validation body (``detail`` is its error list) plus the code."""

    detail: list[dict[str, Any]]
    code: Literal["invalid_request"]


# Server-sent events of /chat/stream: each `data:` line is one of these, then `data: [DONE]`.
class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    content: str


class SourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    sources: list[SourceCitation]
    # Id for POST /feedback; null when query capture is off or the query was not stored.
    query_id: Optional[str] = None


class VerificationEvent(BaseModel):
    type: Literal["verification"] = "verification"
    result: dict[str, Any]


class PipelineMetadata(BaseModel):
    decomposed_queries: Optional[list[str]] = None
    hyde_used: Optional[bool] = None
    retrieval_confidence: Optional[float] = None
    corrective_triggered: Optional[bool] = None


class MetadataEvent(BaseModel):
    type: Literal["metadata"] = "metadata"
    data: PipelineMetadata


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    detail: str
    code: ErrorCode


StreamEvent = Annotated[
    Union[TokenEvent, SourcesEvent, VerificationEvent, MetadataEvent, ErrorEvent],
    Field(discriminator="type"),
]


class StudyRequest(BaseModel):
    query: str = Field(..., min_length=1)
    collection_name: Optional[str] = None
    k: int = Field(default=10, ge=1, le=50)


class FlashcardsRequest(StudyRequest):
    max_cards: int = Field(default=10, ge=1, le=50)


class SummaryResponse(BaseModel):
    summary: str
    sources: list[SourceCitation]


class GlossaryTerm(BaseModel):
    term: str
    definition: str
    source: Optional[str] = None


class GlossaryResponse(BaseModel):
    terms: list[GlossaryTerm]
    sources: list[SourceCitation]


class Flashcard(BaseModel):
    front: str
    back: str
    source: Optional[str] = None


class FlashcardsResponse(BaseModel):
    cards: list[Flashcard]
    sources: list[SourceCitation]


# --- Admin curation (issue #154): the same options as `python -m eval.curate` ---


class CurationPromoteRequest(BaseModel):
    model_config = {"extra": "forbid"}
    # Cited sources to keep, numbered as in the query detail (e.g. "1,3"); like --sources.
    sources: Optional[str] = None
    # Correct passages as text; replace the cited sources (like --context-file).
    passages: list[str] = []
    distractors: bool = False
    question: Optional[str] = None
    type: Optional[str] = None
    ground_truth: Optional[str] = None
    note: Optional[str] = None


class CurationRejectRequest(BaseModel):
    model_config = {"extra": "forbid"}
    note: Optional[str] = None


class CurationReviewRequest(BaseModel):
    model_config = {"extra": "forbid"}
    accept: bool = False
    retire: bool = False
    # Frozen contexts to keep, numbered as in the case detail; like --sources.
    sources: Optional[str] = None
    passages: list[str] = []
    distractors: bool = False
    question: Optional[str] = None
    note: Optional[str] = None
