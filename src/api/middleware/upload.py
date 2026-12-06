import os
import logging
from fastapi import UploadFile

from src.api.contract import (
    CODE_FILE_TOO_LARGE,
    CODE_INVALID_FILENAME,
    CODE_MISSING_FILENAME,
    CODE_UNSUPPORTED_FILE_TYPE,
)
from src.api.errors import EngineHTTPException
from src.config.settings import get_settings

logger = logging.getLogger(__name__)


def validate_upload(file: UploadFile) -> None:
    """Validate an uploaded file for extension, size, and path safety."""
    settings = get_settings()

    if not file.filename:
        raise EngineHTTPException(status_code=400, detail="Filename is required", code=CODE_MISSING_FILENAME)

    # Path traversal protection
    basename = os.path.basename(file.filename)
    if basename != file.filename or ".." in file.filename:
        raise EngineHTTPException(status_code=400, detail="Invalid filename", code=CODE_INVALID_FILENAME)

    # Extension check
    ext = basename.rsplit(".", 1)[-1].lower() if "." in basename else ""
    if ext not in settings.upload.allowed_extensions:
        raise EngineHTTPException(
            status_code=400,
            detail=f"File type '.{ext}' is not allowed. Allowed: {settings.upload.allowed_extensions}",
            code=CODE_UNSUPPORTED_FILE_TYPE,
        )

    # Size check (Content-Length header, if available)
    if file.size is not None:
        max_bytes = settings.upload.max_file_size_mb * 1024 * 1024
        if file.size > max_bytes:
            raise EngineHTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {settings.upload.max_file_size_mb} MB",
                code=CODE_FILE_TOO_LARGE,
            )
