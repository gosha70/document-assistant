"""Engine HTTP contract constants: the contract version and the machine-readable error codes.

``ENGINE_CONTRACT_VERSION`` is code, not configuration: bump it whenever the
OpenAPI schema of ``/chat``, ``/chat/stream``, ``/ingest``, ``/ready``, ``/status`` or
``/feedback`` changes (``tests/test_engine_contract.py`` enforces this).
"""

from typing import Final

ENGINE_CONTRACT_VERSION: Final = 3

# Routes covered by the contract: coded errors and the schema snapshot.
CONTRACT_PATHS: Final = ("/chat", "/chat/stream", "/ingest", "/ready", "/status", "/feedback")

# OpenAPI descriptions of declared error responses. Without one, FastAPI uses Python's
# HTTP reason phrase, which differs between Python versions (413 and 422 were renamed in
# 3.13), so the schema snapshot would only match the Python that generated it.
DESCRIPTION_BAD_REQUEST: Final = "Rejected upload; see `code`"
DESCRIPTION_TOO_LARGE: Final = "Upload too large; see `code`"
DESCRIPTION_INVALID_REQUEST: Final = "Invalid request; see `code`"
DESCRIPTION_INTERNAL_ERROR: Final = "Internal error; see `code`"
DESCRIPTION_UNAVAILABLE: Final = "Not available; see `code`"
DESCRIPTION_NOT_FOUND: Final = "Not found; see `code`"

# Ingest
CODE_OK: Final = "ok"
CODE_DUPLICATE_DOCUMENTS: Final = "duplicate_documents"
CODE_MISSING_FILENAME: Final = "missing_filename"
CODE_INVALID_FILENAME: Final = "invalid_filename"
CODE_UNSUPPORTED_FILE_TYPE: Final = "unsupported_file_type"
CODE_INVALID_DUPLICATE_STRATEGY: Final = "invalid_duplicate_strategy"
CODE_FILE_TOO_LARGE: Final = "file_too_large"
CODE_INGEST_FAILED: Final = "ingest_failed"

# Chat
CODE_LLM_TIMEOUT: Final = "llm_timeout"
CODE_EMBEDDING_FAILURE: Final = "embedding_failure"
CODE_ENGINE_ERROR: Final = "engine_error"
CODE_CONFLICTING_HISTORY: Final = "conflicting_history"
CODE_MIN_SCORE_UNAVAILABLE: Final = "min_score_unavailable"
CODE_ENGINE_UNAVAILABLE: Final = "engine_unavailable"

# Feedback
CODE_UNKNOWN_QUERY: Final = "unknown_query"
CODE_FEEDBACK_DISABLED: Final = "feedback_disabled"

# Any contract route
CODE_INVALID_REQUEST: Final = "invalid_request"

# Readiness
READY_STATUS: Final = "ready"
NOT_READY_STATUS: Final = "not_ready"
CODE_VECTORSTORE_UNAVAILABLE: Final = "vectorstore_unavailable"
CODE_STARTING: Final = "starting"

# Status
UNKNOWN_LLM_MODEL: Final = "unknown"
