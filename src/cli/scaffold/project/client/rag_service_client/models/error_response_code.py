from enum import StrEnum


class ErrorResponseCode(StrEnum):
    DUPLICATE_DOCUMENTS = "duplicate_documents"
    EMBEDDING_FAILURE = "embedding_failure"
    ENGINE_AUTH_FAILED = "engine_auth_failed"
    ENGINE_ERROR = "engine_error"
    ENGINE_INCOMPATIBLE = "engine_incompatible"
    ENGINE_UNAVAILABLE = "engine_unavailable"
    FEEDBACK_DISABLED = "feedback_disabled"
    INGEST_QUEUE_FULL = "ingest_queue_full"
    INVALID_CORPUS = "invalid_corpus"
    INVALID_REQUEST = "invalid_request"
    JOB_RUNNING = "job_running"
    LLM_TIMEOUT = "llm_timeout"
    NOT_FOUND = "not_found"
    SHUTTING_DOWN = "shutting_down"
    UPLOAD_TIMEOUT = "upload_timeout"

    def __str__(self) -> str:
        return str(self.value)
