"""Fixed names of the service API: error codes, headers, event types, statuses.

These are part of the API contract (and of openapi.json), not configuration.
"""

from typing import Final

API_TITLE: Final = "RAG Service API"
API_VERSION: Final = "1.1.0"

HEADER_REQUEST_ID: Final = "X-Request-ID"
HEADER_CLIENT_ID: Final = "X-Client-ID"
HEADER_RETRY_AFTER: Final = "Retry-After"
REQUEST_ID_MAX_CHARS: Final = 128
ANONYMOUS_CLIENT: Final = "anonymous"

# Error codes (spec R4.4)
CODE_EMPTY_RETRIEVAL: Final = "empty_retrieval"
CODE_LLM_TIMEOUT: Final = "llm_timeout"
CODE_EMBEDDING_FAILURE: Final = "embedding_failure"
CODE_INVALID_REQUEST: Final = "invalid_request"
CODE_INVALID_CORPUS: Final = "invalid_corpus"
CODE_UPLOAD_TIMEOUT: Final = "upload_timeout"
CODE_INGEST_QUEUE_FULL: Final = "ingest_queue_full"
CODE_NOT_FOUND: Final = "not_found"
CODE_JOB_RUNNING: Final = "job_running"
CODE_DUPLICATE_DOCUMENTS: Final = "duplicate_documents"
CODE_SHUTTING_DOWN: Final = "shutting_down"
CODE_ENGINE_INCOMPATIBLE: Final = "engine_incompatible"
CODE_ENGINE_UNAVAILABLE: Final = "engine_unavailable"
CODE_ENGINE_AUTH_FAILED: Final = "engine_auth_failed"
CODE_ENGINE_ERROR: Final = "engine_error"
CODE_INTERRUPTED: Final = "interrupted"
CODE_CANCELLED: Final = "cancelled"
CODE_FEEDBACK_DISABLED: Final = "feedback_disabled"
OUTCOME_FEEDBACK_SAVED: Final = "ok"

# Audit outcomes beyond the error codes
OUTCOME_OK: Final = "ok"
OUTCOME_CLIENT_DISCONNECTED: Final = "client_disconnected"

# Audit drop reasons (spec R4.7)
DROP_QUEUE_FULL: Final = "queue_full"
DROP_WRITE_FAILED: Final = "write_failed"
DROP_SHUTDOWN: Final = "shutdown"

# Readiness
STATUS_READY: Final = "ready"
STATUS_NOT_READY: Final = "not_ready"

# Ingest job states (spec R4.12)
JOB_QUEUED: Final = "queued"
JOB_RUNNING: Final = "running"
JOB_SUCCEEDED: Final = "succeeded"
JOB_FAILED: Final = "failed"
JOB_CANCELLED: Final = "cancelled"
TERMINAL_JOB_STATES: Final = frozenset({JOB_SUCCEEDED, JOB_FAILED, JOB_CANCELLED})

# Multipart field names: the only parts POST /ingest accepts
FIELD_FILES: Final = "files"
FIELD_DUPLICATE_STRATEGY: Final = "duplicate_strategy"
DUPLICATE_STRATEGIES: Final = ("check", "replace", "add", "skip")

# Gateway stream event types (spec R4.13)
EVENT_TOKEN: Final = "token"
EVENT_SOURCES: Final = "sources"
EVENT_DONE: Final = "done"
EVENT_ERROR: Final = "error"

# Engine API (document-assistant engine contract, spec R2)
ENGINE_CHAT: Final = "/chat"
ENGINE_CHAT_STREAM: Final = "/chat/stream"
ENGINE_INGEST: Final = "/ingest"
ENGINE_READY: Final = "/ready"
ENGINE_STATUS: Final = "/status"
ENGINE_FEEDBACK: Final = "/feedback"
ENGINE_DONE_SENTINEL: Final = "[DONE]"
ENGINE_EVENT_TOKEN: Final = "token"
ENGINE_EVENT_SOURCES: Final = "sources"
ENGINE_EVENT_VERIFICATION: Final = "verification"
ENGINE_EVENT_METADATA: Final = "metadata"
ENGINE_EVENT_ERROR: Final = "error"
