"""Engine stream → gateway stream (spec R4.13).

Engine stream, as consumed: ``token* sources (verification | metadata)* [DONE]``, or an
``error`` at any point. State machine ``STREAMING → GOT_SOURCES → COMPLETE``; ``sources`` is
held until ``[DONE]`` so a client never receives sources from a stream that later fails.
Any violation produces one ``error`` event with ``engine_error`` and ends the stream.

Gateway stream, as produced: ``token* (sources done | error)``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Union

import httpx
from pydantic import ValidationError

from rag_service import contract
from rag_service.citations import to_source
from rag_service.errors import GatewayError, map_engine_response
from rag_service.request_id import current_request_id
from rag_service.schemas import DoneEvent, ErrorEvent, SourcesEvent, TokenEvent

logger = logging.getLogger(__name__)

GatewayEvent = Union[TokenEvent, SourcesEvent, DoneEvent, ErrorEvent]
_DATA_PREFIX = "data:"
_COMMENT_PREFIX = ":"


class _State(Enum):
    STREAMING = "streaming"
    GOT_SOURCES = "got_sources"


@dataclass
class StreamResult:
    """What the stream ended with, for the audit record."""

    outcome: Optional[str] = None
    source_ids: list[str] = field(default_factory=list)
    answer_parts: list[str] = field(default_factory=list)


class _Violation(Exception):
    pass


def error_event(code: str, message: str) -> ErrorEvent:
    return ErrorEvent(type="error", code=code, message=message, request_id=current_request_id())  # type: ignore[arg-type]


def _parse(line: str) -> Union[str, dict[str, Any], None]:
    """``None`` for a line to skip; ``[DONE]``; or the event object. Raises _Violation."""
    if not line or line.startswith(_COMMENT_PREFIX):
        return None
    if not line.startswith(_DATA_PREFIX):
        raise _Violation(f"unexpected line {line[:40]!r}")
    data = line[len(_DATA_PREFIX) :].strip()
    if data == contract.ENGINE_DONE_SENTINEL:
        return data
    try:
        event = json.loads(data)
    except ValueError as e:
        raise _Violation("malformed event JSON") from e
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise _Violation("event without a type")
    return event


async def gateway_events(
    lines: AsyncIterator[str], snippet_chars: int, result: StreamResult
) -> AsyncIterator[GatewayEvent]:
    """Translate engine SSE lines into gateway events; records the outcome in ``result``."""
    state = _State.STREAMING
    held: Optional[SourcesEvent] = None
    try:
        async for line in lines:
            event = _parse(line)
            if event is None:
                continue
            if event == contract.ENGINE_DONE_SENTINEL:
                if state is not _State.GOT_SOURCES or held is None:
                    raise _Violation("[DONE] before sources")
                result.outcome = contract.OUTCOME_OK if held.sources else contract.CODE_EMPTY_RETRIEVAL
                yield held
                yield DoneEvent(type="done", outcome=result.outcome, request_id=current_request_id())  # type: ignore[arg-type]
                return
            assert isinstance(event, dict)
            kind = event["type"]
            if kind == contract.ENGINE_EVENT_TOKEN:
                if state is not _State.STREAMING or not isinstance(event.get("content"), str):
                    raise _Violation("token after sources or without content")
                result.answer_parts.append(event["content"])
                yield TokenEvent(type="token", content=event["content"])
            elif kind == contract.ENGINE_EVENT_SOURCES:
                if state is not _State.STREAMING:
                    raise _Violation("duplicate sources")
                raw = event.get("sources")
                if not isinstance(raw, list):
                    raise _Violation("sources is not a list")
                try:
                    sources = [to_source(item, snippet_chars) for item in raw]
                except (KeyError, TypeError, AttributeError, ValidationError) as e:
                    raise _Violation("malformed source") from e
                query_id = event.get("query_id")
                held = SourcesEvent(
                    type="sources", sources=sources, query_id=query_id if isinstance(query_id, str) else None
                )
                result.source_ids = [source.document_id for source in sources]
                state = _State.GOT_SOURCES
            elif kind in (contract.ENGINE_EVENT_VERIFICATION, contract.ENGINE_EVENT_METADATA):
                if state is _State.STREAMING:
                    raise _Violation(f"{kind} before sources")
            elif kind == contract.ENGINE_EVENT_ERROR:
                error = map_engine_response(500, event)
                result.outcome = error.code
                yield error_event(error.code, error.message)
                return
            else:
                logger.warning("dropping unknown engine stream event", extra={"event_type": kind})
        raise _Violation("engine stream ended without [DONE]")
    except _Violation as violation:
        logger.warning("engine stream violated its grammar", extra={"violation": str(violation)})
        result.outcome = contract.CODE_ENGINE_ERROR
        yield error_event(contract.CODE_ENGINE_ERROR, "The RAG engine sent an invalid stream.")
    except GatewayError as e:
        result.outcome = e.code
        yield error_event(e.code, e.message)
    except httpx.TimeoutException:
        result.outcome = contract.CODE_LLM_TIMEOUT
        yield error_event(contract.CODE_LLM_TIMEOUT, "The language model did not answer in time.")
    except httpx.HTTPError as e:
        # A connection that breaks mid-stream is an engine stream that ended without [DONE].
        logger.warning("engine stream broke", extra={"error": type(e).__name__})
        result.outcome = contract.CODE_ENGINE_ERROR
        yield error_event(contract.CODE_ENGINE_ERROR, "The RAG engine stream broke.")


def sse(event: GatewayEvent) -> str:
    return f"data: {event.model_dump_json()}\n\n"
