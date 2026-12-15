"""A programmable stand-in for the document-assistant engine's HTTP API (contract version 3)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

SOURCE = {
    "file": "guide.md",
    "page": 2,
    "excerpt": "The scaffold command generates a runnable service around the engine.",
    "chunk_id": "chunk-1",
    "search_type": "hybrid",
    "full_excerpt": "The scaffold command generates a runnable service around the engine.",
    "score": 0.91,
    "score_type": "reranker",
}


def sse(event: Any) -> str:
    data = event if isinstance(event, str) else json.dumps(event)
    return f"data: {data}\n\n"


def stream_lines(*events: Any) -> list[str]:
    return [sse(event) for event in events]


OK_STREAM = stream_lines(
    {"type": "token", "content": "The scaffold "},
    {"type": "token", "content": "generates a service."},
    {"type": "sources", "sources": [SOURCE]},
    {"type": "metadata", "data": {"hyde_used": True}},
    "[DONE]",
)


class FakeEngine:
    def __init__(self) -> None:
        self.ready_status = 200
        self.status_body: dict[str, Any] = {"contract_version": 3, "llm_model": "fake-llm"}
        self.chat_status = 200
        self.chat_headers: dict[str, str] = {}
        self.chat_delay = 0.0
        self.chat_body: Any = {"answer": "The scaffold generates a service.", "sources": [SOURCE], "metadata": {}}
        self.stream_status = 200
        self.stream_body: Any = None
        self.stream_events: list[str] = list(OK_STREAM)
        self.ingest_status = 200
        self.ingest_body: Any = {
            "message": "Ingested 3 document chunks from 1 file(s)",
            "document_count": 3,
            "collection_name": "c",
            "replaced_count": 0,
            "code": "ok",
        }
        self.feedback_status = 200
        # None: echo the request as the engine does ({query_id, rating, code: "ok"}).
        self.feedback_body: Any = None
        self.ingest_gate: Optional[asyncio.Event] = None
        self.ingest_started: Optional[asyncio.Event] = None
        self.requests: list[dict[str, Any]] = []
        self.app = self._build()

    def transport(self) -> httpx.ASGITransport:
        return httpx.ASGITransport(app=self.app)

    def last(self, path: str) -> dict[str, Any]:
        return [r for r in self.requests if r["path"] == path][-1]

    def _record(self, request: Request, **extra: Any) -> None:
        self.requests.append({"path": request.url.path, "headers": dict(request.headers), **extra})

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.get("/ready")
        async def ready(request: Request) -> Response:
            self._record(request)
            return JSONResponse({"status": "ready", "collection_exists": True}, status_code=self.ready_status)

        @app.get("/status")
        async def status(request: Request) -> Response:
            self._record(request)
            return JSONResponse(self.status_body)

        @app.post("/chat")
        async def chat(request: Request) -> Response:
            self._record(request, json=await request.json())
            if self.chat_delay:
                await asyncio.sleep(self.chat_delay)
            return JSONResponse(self.chat_body, status_code=self.chat_status, headers=self.chat_headers)

        @app.post("/chat/stream")
        async def chat_stream(request: Request) -> Response:
            self._record(request, json=await request.json())
            if self.stream_status != 200:
                return JSONResponse(self.stream_body, status_code=self.stream_status)

            async def body():
                for line in self.stream_events:
                    yield line

            return StreamingResponse(body(), media_type="text/event-stream")

        @app.post("/feedback")
        async def feedback(request: Request) -> Response:
            body = await request.json()
            self._record(request, json=body)
            if self.feedback_body is None and self.feedback_status == 200:
                reply: Any = {"query_id": body.get("query_id"), "rating": body.get("rating"), "code": "ok"}
            else:
                reply = self.feedback_body
            return JSONResponse(reply, status_code=self.feedback_status)

        @app.post("/ingest")
        async def ingest(request: Request) -> Response:
            form = await request.form()
            files = []
            for item in form.getlist("files"):
                files.append({"filename": item.filename, "content": (await item.read()).decode("utf-8", "replace")})
            self._record(request, files=files, duplicate_strategy=form.get("duplicate_strategy"))
            if self.ingest_started is not None:
                self.ingest_started.set()
            if self.ingest_gate is not None:
                await self.ingest_gate.wait()
            return JSONResponse(self.ingest_body, status_code=self.ingest_status)

        return app
