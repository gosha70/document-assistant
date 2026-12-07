"""Citation shaping (spec R4.3): engine source → ``Source``, the same shape in /query and in
the stream's ``sources`` event."""

from __future__ import annotations

from typing import Any

from rag_service.schemas import Source

ELLIPSIS = "…"


def truncate(text: str, limit: int) -> str:
    """At most ``limit`` characters of ``text``, cut on a word boundary, plus an ellipsis when cut."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = cut.rfind(" ")
    if boundary > 0:
        cut = cut[:boundary]
    return cut.rstrip() + ELLIPSIS


def to_source(engine_source: dict[str, Any], snippet_chars: int) -> Source:
    return Source(
        document_id=engine_source["file"],
        chunk_id=engine_source.get("chunk_id"),
        page=engine_source.get("page"),
        score=engine_source.get("score"),
        score_type=engine_source.get("score_type"),
        snippet=truncate(engine_source.get("excerpt") or "", snippet_chars),
    )
