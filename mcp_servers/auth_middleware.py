from __future__ import annotations

import hmac
from typing import Any, Awaitable, Callable

from starlette.responses import JSONResponse

from engine.config import settings


class MCPBearerAuthMiddleware:
    """
    ASGI Bearer-Token verification middleware protecting MCP HTTP servers
    (mcp-readonly :8101 & mcp-settlement :8102) against unauthenticated internal calls.
    """

    def __init__(self, app: Callable[..., Awaitable[Any]]) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        auth = headers.get("authorization", "")
        expected = settings.mcp_internal_token
        if not auth.startswith("Bearer ") or not expected:
            resp = JSONResponse(
                {"error": "UNAUTHORIZED", "detail": "Missing Bearer MCP internal token"},
                status_code=401,
            )
            await resp(scope, receive, send)
            return

        provided = auth[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, expected):
            resp = JSONResponse(
                {"error": "FORBIDDEN", "detail": "Invalid MCP internal token"},
                status_code=403,
            )
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)
