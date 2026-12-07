"""Authentication placeholder (spec R4.11).

The service ships without client authentication. This pass-through middleware is the hook
where it belongs: verify the caller here (for example a bearer token or mTLS identity) and
reject with 401 before the request reaches a route. See the README section "Authentication".
"""

from __future__ import annotations

from starlette.types import ASGIApp, Receive, Scope, Send


class AuthPlaceholderMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.app(scope, receive, send)
