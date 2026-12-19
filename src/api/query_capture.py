"""Per-query capture for the feedback loop (specs/rag-feedback-loop, R2).

``/chat`` writes one finalized row before it answers (``record``). ``/chat/stream`` inserts a
pending ``incomplete`` row before the response starts (``insert_pending``); the outcome is then
*claimed* exactly once, synchronously and without touching the database, by ``complete``
(the event generator reached its end state) or ``abandon`` (the client went away). The claimed
outcome is persisted by the store's writer thread, best effort (R2.5a, R2.6).

``CapturingStreamingResponse`` owns the stream's lifecycle: a watcher task on ``receive``
abandons the capture the moment ``http.disconnect`` arrives, without waiting for a blocked
token iterator to return (R2.5, R2.7).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import anyio
import anyio.to_thread
import yaml
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from src.config.settings import Settings
from src.rag.generation import QA_PROMPT_NAME
from src.rag.history import HISTORY_PROMPT_NAME, Turn
from src.rag.vectorstore import VectorStoreBackend
from src.utils.feedback_store import (
    OUTCOME_INCOMPLETE,
    PROVENANCE_DOCUMENT_ID,
    FeedbackStore,
    utc_now,
)

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"
_HTTP_DISCONNECT = "http.disconnect"

PROVENANCE_OBSERVED = "observed"
PROVENANCE_UNKNOWN = "unknown"


@lru_cache(maxsize=None)
def prompt_version(name: str) -> Optional[str]:
    """The ``version`` field of ``prompts/<name>.yaml`` (None when unreadable)."""
    try:
        with open(_PROMPTS_DIR / f"{name}.yaml") as f:
            version = (yaml.safe_load(f) or {}).get("version")
    except (OSError, yaml.YAMLError):
        return None
    return str(version) if version is not None else None


class _ProvenanceCache:
    """Per-collection cache of *observed* embedding provenance (R2.1a); ``None`` is never cached."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[dict, str, float]] = {}
        self._lock = threading.Lock()

    def observe(self, backend: VectorStoreBackend, collection: str, ttl: float) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(collection)
        if entry is not None and now - entry[2] < ttl:
            cached_value, cached_at, _ = entry
            return {"status": PROVENANCE_OBSERVED, "value": cached_value, "observed_at": cached_at, "cached": True}
        observed_at = utc_now()
        value: Optional[dict]
        try:
            value = backend.get_embedding_provenance(collection)
        except Exception as e:
            logger.warning("embedding provenance read failed for %s: %s", collection, e)
            value = None
        if value is None:
            return {"status": PROVENANCE_UNKNOWN, "value": None, "observed_at": observed_at, "cached": False}
        with self._lock:
            self._entries[collection] = (value, observed_at, now)
        return {"status": PROVENANCE_OBSERVED, "value": value, "observed_at": observed_at, "cached": False}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_provenance_cache = _ProvenanceCache()


def reset_provenance_cache() -> None:
    _provenance_cache.clear()


def build_provenance(
    settings: Settings,
    backend: VectorStoreBackend,
    collection: str,
    reranker_scores: bool,
    history_used: bool,
    document_id: Optional[str],
) -> dict[str, Any]:
    """The engine's effective settings for this query plus the collection's observed provenance."""
    qp = settings.query_pipeline
    prompts = {QA_PROMPT_NAME: prompt_version(QA_PROMPT_NAME)}
    if history_used:
        prompts[HISTORY_PROMPT_NAME] = prompt_version(HISTORY_PROMPT_NAME)
    return {
        "query_embedding": {"type": settings.embedding.type, "model_name": settings.embedding.model_name},
        "collection_embedding": _provenance_cache.observe(
            backend, collection, settings.feedback.provenance_cache_seconds
        ),
        "reranker": {
            "enabled": settings.reranker.enabled,
            "model_name": settings.reranker.model_name if settings.reranker.enabled else None,
            "scores": reranker_scores,
        },
        "hybrid": {"enabled": settings.vectorstore.hybrid.enabled, "rrf_k": settings.vectorstore.hybrid.rrf_k},
        "llm": {"backend": settings.llm.backend, "model": settings.llm.model},
        "prompts": prompts,
        PROVENANCE_DOCUMENT_ID: document_id,
        "query_pipeline": {
            "decomposition": qp.decomposition_enabled,
            "hyde": qp.hyde_enabled,
            "corrective": qp.corrective_retrieval_enabled,
            "verification": qp.verification_enabled,
        },
    }


def _sources_record(sources: list[dict], excerpt_chars: int) -> list[dict]:
    return [
        {
            "file": s.get("file"),
            "page": s.get("page"),
            "chunk_id": s.get("chunk_id"),
            "excerpt": (s.get("full_excerpt") or s.get("excerpt") or "")[:excerpt_chars],
            "score": s.get("score"),
            "score_type": s.get("score_type"),
        }
        for s in sources
    ]


def _pipeline_record(metadata: dict) -> dict:
    verification = metadata.get("verification") or {}
    unsupported = verification.get("unsupported_claims")
    return {
        "retrieval_confidence": metadata.get("retrieval_confidence"),
        "corrective_triggered": bool(metadata.get("corrective_triggered")),
        "hyde_used": bool(metadata.get("hyde_used")),
        "decomposed_count": len(metadata.get("decomposed_queries") or []),
        "verified": verification.get("verified"),
        "unsupported_claims_count": len(unsupported) if unsupported is not None else None,
    }


@dataclass(frozen=True)
class QueryContext:
    """What the route knows about a query before it runs."""

    endpoint: str
    question: str
    collection_name: str
    template_type: str
    top_k: Optional[int]
    min_score: Optional[float]
    history_used: bool
    turns: list[Turn]
    provenance: dict[str, Any]


class QueryCapture:
    def __init__(self, store: FeedbackStore, settings: Settings, context: QueryContext):
        self._store = store
        self._feedback = settings.feedback
        self._context = context
        self._start = time.monotonic()
        self._lock = threading.Lock()
        self._claimed: Optional[str] = None
        self._pending_query_id: Optional[str] = None
        self.query_id = uuid.uuid4().hex
        self.cancelled = threading.Event()

    @property
    def claimed_outcome(self) -> Optional[str]:
        return self._claimed

    def _result_fields(
        self, outcome: str, answer: Optional[str], sources: list[dict], metadata: dict, error_code: Optional[str]
    ) -> dict[str, Any]:
        return {
            "finalized_at": utc_now(),
            "outcome": outcome,
            "error_code": error_code,
            "answer": answer if self._feedback.store_answer else None,
            "latency_ms": int((time.monotonic() - self._start) * 1000),
            "sources": _sources_record(sources, self._feedback.excerpt_chars),
            "pipeline": _pipeline_record(metadata),
        }

    def _base_record(self) -> dict[str, Any]:
        c = self._context
        history = [{"role": role, "content": content} for role, content in c.turns]
        return {
            "query_id": self.query_id,
            "created_at": utc_now(),
            "endpoint": c.endpoint,
            "collection_name": c.collection_name,
            "template_type": c.template_type,
            "top_k": c.top_k,
            "min_score": c.min_score,
            "question": c.question,
            "history_used": c.history_used,
            "history": history if c.history_used and self._feedback.store_history else None,
            "provenance": c.provenance,
        }

    def _persist(self, reason: str, write: Callable[[], Any]) -> bool:
        """Run one persistence step; any failure is reported, never raised (R2.8)."""
        try:
            write()
        except Exception as e:
            self._store.report_write_error(reason, e)
            return False
        return True

    def _insert(self, build: Callable[[], dict[str, Any]]) -> Optional[str]:
        if self._persist("insert_failed", lambda: self._store.insert_query(build())):
            return self.query_id
        return None

    def record(
        self,
        outcome: str,
        *,
        answer: Optional[str] = None,
        sources: Optional[list[dict]] = None,
        metadata: Optional[dict] = None,
        error_code: Optional[str] = None,
    ) -> Optional[str]:
        """``/chat``: write the finalized row now; the ``query_id`` only if the write succeeded (R2.3)."""
        with self._lock:
            if self._claimed is not None:
                return None
            self._claimed = outcome
        return self._insert(
            lambda: {
                **self._base_record(),
                **self._result_fields(outcome, answer, sources or [], metadata or {}, error_code),
            }
        )

    def insert_pending(self) -> Optional[str]:
        """``/chat/stream``: insert the pending ``incomplete`` row before the response starts (R2.4)."""
        self._pending_query_id = self._insert(
            lambda: {
                **self._base_record(),
                "finalized_at": None,
                "outcome": OUTCOME_INCOMPLETE,
                "sources": [],
                "pipeline": {},
            }
        )
        return self._pending_query_id

    def _claim(self, outcome: str) -> bool:
        with self._lock:
            if self._claimed is not None:
                return False
            self._claimed = outcome
            return True

    def complete(
        self,
        outcome: str,
        *,
        answer: Optional[str] = None,
        sources: Optional[list[dict]] = None,
        metadata: Optional[dict] = None,
        error_code: Optional[str] = None,
    ) -> bool:
        """The stream reached its end state: claim ``outcome`` and queue its write. Never blocks on the DB."""
        if not self._claim(outcome):
            return False
        query_id = self._pending_query_id
        if query_id is not None:
            self._persist(
                "finalize_failed",
                lambda: self._store.enqueue_finalize(
                    query_id, self._result_fields(outcome, answer, sources or [], metadata or {}, error_code)
                ),
            )
        return True

    def abandon(self) -> bool:
        """The response ended early: set the flag, claim ``incomplete``, queue its write (R2.5a)."""
        self.cancelled.set()
        if not self._claim(OUTCOME_INCOMPLETE):
            return False
        query_id = self._pending_query_id
        if query_id is not None:
            self._persist(
                "finalize_failed",
                lambda: self._store.enqueue_finalize(
                    query_id,
                    {
                        "finalized_at": utc_now(),
                        "outcome": OUTCOME_INCOMPLETE,
                        "latency_ms": int((time.monotonic() - self._start) * 1000),
                    },
                ),
            )
        return True


def _close_quietly(iterator: Iterator[Any]) -> None:
    close = getattr(iterator, "close", None)
    if close is None:
        return
    try:
        close()
    except ValueError:
        pass  # still executing in a worker thread; its loop stops at the next flag check
    except Exception as e:
        logger.warning("closing the token iterator after a disconnect failed: %s", e)


class CapturingStreamingResponse(StreamingResponse):
    """A ``StreamingResponse`` that abandons its capture as soon as the client disconnects.

    Replaces the parent ``__call__`` for HTTP under every ASGI spec version: a stream task
    sends the body while a watcher task reads ``receive``. ``background`` is not supported.
    """

    def __init__(self, content: Any, *, capture: QueryCapture, token_iter: Iterator[Any], **kwargs: Any):
        super().__init__(content, **kwargs)
        self._capture = capture
        self._token_iter = token_iter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return
        client_gone = False
        abandoned = False
        try:
            async with anyio.create_task_group() as task_group:

                async def stream() -> None:
                    nonlocal client_gone, abandoned
                    try:
                        await self.stream_response(send)
                    except OSError:
                        client_gone = True
                        abandoned = self._capture.abandon()
                    task_group.cancel_scope.cancel()

                async def watch() -> None:
                    nonlocal abandoned
                    while True:
                        message = await receive()
                        if message["type"] == _HTTP_DISCONNECT:
                            abandoned = self._capture.abandon()
                            task_group.cancel_scope.cancel()
                            return

                task_group.start_soon(stream)
                task_group.start_soon(watch)
        finally:
            abandoned = self._capture.abandon() or abandoned
            if abandoned:
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(_close_quietly, self._token_iter)
        if client_gone:
            raise ClientDisconnect()
