"""A deterministic OpenAI-compatible chat-completions stub for smoke tests (spec R5.1).

Standard library only, so it runs from this package or as a plain script in a
``python:3.11-slim`` container::

    python stub_llm.py --host 0.0.0.0 --port 9000

It answers every chat completion with "Smoke test answer: " followed by the first sentence of
the context in the prompt, so the answer is non-empty and grounded in the retrieved text.
Streaming (``"stream": true``) and non-streaming requests are both supported.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "smoke-stub"
ANSWER_PREFIX = "Smoke test answer: "
FALLBACK_CHARS = 160
CONTEXT_MARKER = "Context:"
USER_MARKER = "User:"
SENTENCE_ENDS = ".!?"


def _context(text: str) -> str:
    """The text after ``Context:`` up to the first line that starts with ``User:`` (linear scan;
    the prompt is caller-supplied, so no backtracking regex is used)."""
    start = text.find(CONTEXT_MARKER)
    if start < 0:
        return text
    kept = []
    for index, line in enumerate(text[start + len(CONTEXT_MARKER) :].split("\n")):
        if index > 0 and line.lstrip().startswith(USER_MARKER):
            break
        kept.append(line)
    return "\n".join(kept)


def _first_sentence(text: str) -> str:
    """Up to the first ``.``, ``!`` or ``?`` followed by whitespace or the end; else a prefix."""
    for index, char in enumerate(text):
        if char in SENTENCE_ENDS and (index + 1 == len(text) or text[index + 1].isspace()):
            return text[: index + 1]
    return text[:FALLBACK_CHARS]


def answer_for(messages: list[dict[str, Any]]) -> str:
    """The deterministic reply for a chat request."""
    text = ""
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            text = content
            break
    excerpt = _first_sentence(" ".join(_context(text).split()))
    return ANSWER_PREFIX + (excerpt or "no context was provided.")


def _completion(text: str, prompt_chars: int) -> dict[str, Any]:
    return {
        "id": "chatcmpl-smoke",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_chars // 4, "completion_tokens": len(text) // 4, "total_tokens": 0},
    }


def _chunk(delta: dict[str, Any], finish_reason: str | None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-smoke",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "smoke-stub-llm"

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path.rstrip("/") in ("/health", ""):
            self._send_json(200, {"status": "ok"})
        elif self.path.rstrip("/").endswith("/models"):
            self._send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "smoke"}]})
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send_json(400, {"error": {"message": "invalid JSON"}})
            return
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send_json(404, {"error": {"message": "not found"}})
            return
        messages = request.get("messages") or []
        text = answer_for(messages)
        if not request.get("stream"):
            self._send_json(200, _completion(text, sum(len(str(m.get("content", ""))) for m in messages)))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = [_chunk({"role": "assistant", "content": ""}, None)]
        events += [_chunk({"content": piece}, None) for piece in re.findall(r"\S+\s*", text)]
        events.append(_chunk({}, "stop"))
        for event in events:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
        sys.stderr.write("stub-llm: " + (format % args) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic OpenAI-compatible stub LLM for smoke tests.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    sys.stderr.write(f"stub-llm: listening on {args.host}:{args.port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
