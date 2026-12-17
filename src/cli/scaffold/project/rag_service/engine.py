"""HTTP client for the document-assistant engine (spec R4.1, R4.2, R4.4).

The gateway never holds LLM credentials; it sends only the engine token. Every request
forwards the current request id.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx

from rag_service import contract
from rag_service.config import EngineSettings
from rag_service.errors import GatewayError, map_engine_response, map_transport_error
from rag_service.request_id import current_request_id
from rag_service.schemas import FeedbackRequest, QueryRequest


def engine_query_payload(request: QueryRequest) -> dict[str, Any]:
    """What the gateway sends: only what the client sent, history when non-empty, never
    ``use_history``, and always ``score_sources: true`` (spec R4.2)."""
    payload: dict[str, Any] = {"question": request.question, "score_sources": True}
    if request.history:
        payload["history"] = [turn.model_dump() for turn in request.history]
    if request.top_k is not None:
        payload["top_k"] = request.top_k
    if request.min_score is not None:
        payload["min_score"] = request.min_score
    return payload


async def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


class EngineClient:
    def __init__(self, settings: EngineSettings, transport: Optional[httpx.AsyncBaseTransport] = None):
        headers = {"Authorization": f"Bearer {settings.token}"} if settings.token else {}
        self._settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.url,
            headers=headers,
            timeout=httpx.Timeout(settings.timeout_seconds, connect=settings.connect_timeout_seconds),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _headers() -> dict[str, str]:
        return {contract.HEADER_REQUEST_ID: current_request_id()}

    async def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return await self._client.request(method, path, headers=self._headers(), **kwargs)
        except httpx.HTTPError as e:
            raise map_transport_error(e) from e

    async def ready(self) -> bool:
        response = await self._send("GET", contract.ENGINE_READY, timeout=self._settings.ready_timeout_seconds)
        return response.status_code == 200

    async def status(self) -> dict[str, Any]:
        response = await self._send("GET", contract.ENGINE_STATUS, timeout=self._settings.ready_timeout_seconds)
        body = await _json(response)
        if response.status_code != 200 or not isinstance(body, dict):
            raise map_engine_response(response.status_code, body, response.headers.get(contract.HEADER_RETRY_AFTER))
        return body

    async def chat(self, request: QueryRequest) -> dict[str, Any]:
        response = await self._send("POST", contract.ENGINE_CHAT, json=engine_query_payload(request))
        body = await _json(response)
        if response.status_code != 200:
            raise map_engine_response(response.status_code, body, response.headers.get(contract.HEADER_RETRY_AFTER))
        if (
            not isinstance(body, dict)
            or not isinstance(body.get("answer"), str)
            or not isinstance(body.get("sources"), list)
        ):
            raise GatewayError(502, contract.CODE_ENGINE_ERROR, "The RAG engine returned an unexpected response.")
        return body

    async def feedback(self, request: FeedbackRequest) -> dict[str, Any]:
        """Forward a rating to the engine ``/feedback``; raise a mapped GatewayError on failure."""
        response = await self._send("POST", contract.ENGINE_FEEDBACK, json=request.model_dump(exclude_none=True))
        body = await _json(response)
        if response.status_code != 200:
            raise map_engine_response(response.status_code, body, response.headers.get(contract.HEADER_RETRY_AFTER))
        if not isinstance(body, dict) or body.get("query_id") != request.query_id:
            raise GatewayError(502, contract.CODE_ENGINE_ERROR, "The RAG engine returned an unexpected response.")
        return body

    @asynccontextmanager
    async def chat_stream(self, request: QueryRequest) -> AsyncIterator[httpx.Response]:
        """Open the engine stream; raise a mapped GatewayError unless it answers 200."""
        stream = self._client.stream(
            "POST", contract.ENGINE_CHAT_STREAM, json=engine_query_payload(request), headers=self._headers()
        )
        try:
            response = await stream.__aenter__()
        except httpx.HTTPError as e:
            raise map_transport_error(e) from e
        try:
            if response.status_code != 200:
                try:
                    await response.aread()
                except httpx.HTTPError as e:
                    raise map_transport_error(e) from e
                raise map_engine_response(
                    response.status_code, await _json(response), response.headers.get(contract.HEADER_RETRY_AFTER)
                )
            yield response
        finally:
            await stream.__aexit__(None, None, None)

    async def ingest(
        self, files: Sequence[tuple[str, Path]], duplicate_strategy: Optional[str], timeout: float
    ) -> tuple[int, Any]:
        """Forward stored files to the engine ``/ingest``; returns (status, JSON body)."""
        handles = [path.open("rb") for _, path in files]
        try:
            parts = [(contract.FIELD_FILES, (name, handle)) for (name, _), handle in zip(files, handles)]
            data = {contract.FIELD_DUPLICATE_STRATEGY: duplicate_strategy} if duplicate_strategy else None
            response = await self._send("POST", contract.ENGINE_INGEST, files=parts, data=data, timeout=timeout)
            return response.status_code, await _json(response)
        finally:
            for handle in handles:
                handle.close()
