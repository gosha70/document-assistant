"""ASGI entry point: ``uvicorn rag_service.main:app``.

Configuration is loaded and validated at import, so a bad config stops the process before it
listens.
"""

from rag_service.app import create_app
from rag_service.config import load_settings
from rag_service.logging_setup import configure_logging

settings = load_settings()
configure_logging(settings.logging.level)
app = create_app(settings)
