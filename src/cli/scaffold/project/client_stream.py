"""Typed reader for ``POST /query/stream`` (spec R4.13).

The only hand-written client code: the generated client cannot describe server-sent events,
so this helper reads the stream with the generated client's own HTTP client and yields the
generated event models. It enforces the gateway grammar ``token* (sources done | error)``:
after ``done`` or ``error`` it closes the response and stops.

    from rag_service_client import Client
    from rag_service_client.models import QueryRequest
    from client_stream import stream_query

    client = Client(base_url="http://localhost:8080")
    for event in stream_query(client, QueryRequest(question="What is in my documents?")):
        ...
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Optional, Union

from rag_service_client import Client
from rag_service_client.models import DoneEvent, ErrorEvent, ErrorResponse, QueryRequest, SourcesEvent, TokenEvent

STREAM_PATH = "/query/stream"
_DATA_PREFIX = "data:"
_COMMENT_PREFIX = ":"

StreamEvent = Union[TokenEvent, SourcesEvent, DoneEvent, ErrorEvent]
_MODELS: dict[str, Any] = {"token": TokenEvent, "sources": SourcesEvent, "done": DoneEvent, "error": ErrorEvent}


class StreamHTTPError(Exception):
    """The stream was refused with a non-200 status (``error`` is None if the body was unreadable)."""

    def __init__(self, status_code: int, error: Optional[ErrorResponse]):
        super().__init__(f"HTTP {status_code}: {error.code if error else 'unreadable error body'}")
        self.status_code = status_code
        self.error = error


class StreamProtocolError(Exception):
    """The stream broke the gateway grammar."""


def _event(line: str) -> Optional[StreamEvent]:
    if not line or line.startswith(_COMMENT_PREFIX):
        return None
    if not line.startswith(_DATA_PREFIX):
        raise StreamProtocolError(f"unexpected line {line[:40]!r}")
    try:
        payload = json.loads(line[len(_DATA_PREFIX) :].strip())
        model = _MODELS[payload["type"]]
        return model.from_dict(payload)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise StreamProtocolError("malformed event") from e


def stream_query(client: Client, body: QueryRequest, headers: Optional[dict[str, str]] = None) -> Iterator[StreamEvent]:
    """Yield the events of one streamed query; raises StreamHTTPError or StreamProtocolError."""
    http = client.get_httpx_client()
    with http.stream("POST", STREAM_PATH, json=body.to_dict(), headers=headers or {}) as response:
        if response.status_code != 200:
            response.read()
            try:
                error: Optional[ErrorResponse] = ErrorResponse.from_dict(response.json())
            except (ValueError, KeyError, TypeError, AttributeError):
                error = None
            raise StreamHTTPError(response.status_code, error)
        got_sources = False
        for line in response.iter_lines():
            event = _event(line)
            if event is None:
                continue
            if isinstance(event, TokenEvent):
                if got_sources:
                    raise StreamProtocolError("token after sources")
                yield event
            elif isinstance(event, SourcesEvent):
                if got_sources:
                    raise StreamProtocolError("second sources event")
                got_sources = True
                yield event
            elif isinstance(event, DoneEvent):
                if not got_sources:
                    raise StreamProtocolError("done without sources")
                yield event
                return
            else:
                yield event
                return
        raise StreamProtocolError("stream ended before done or error")
