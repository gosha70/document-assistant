"""Request IDs (spec R4.6): accept a valid ``X-Request-ID`` or generate one, return it on every
response, expose it to logging and forward it to the engine."""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_service.contract import HEADER_REQUEST_ID, REQUEST_ID_MAX_CHARS

_VALID = re.compile(rf"^[A-Za-z0-9._:\-]{{1,{REQUEST_ID_MAX_CHARS}}}$")
_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def current_request_id() -> str:
    return _request_id.get()


def accept_or_generate(value: str | None) -> str:
    return value if value is not None and _VALID.fullmatch(value) else uuid.uuid4().hex


class RequestIdMiddleware:
    """Pure ASGI middleware (streaming-safe): sets the context variable and the response header."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        header = HEADER_REQUEST_ID.lower().encode()
        supplied = next((value.decode("latin-1") for name, value in scope["headers"] if name == header), None)
        request_id = accept_or_generate(supplied)
        token = _request_id.set(request_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [(n, v) for n, v in message.get("headers", []) if n != header]
                headers.append((header, request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _request_id.reset(token)
