from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from engine.config import settings
from infra.db import ArbitrationRepository
from mcp_servers.readonly_gateway import READONLY_TOOL_HANDLERS
from mcp_servers.settlement_mcp import (
    tool_execute_settlement_refund,
    tool_preview_settlement_dry_run,
)

SETTLEMENT_TOOL_HANDLERS = {
    "preview_settlement_dry_run": tool_preview_settlement_dry_run,
    "execute_settlement_refund": tool_execute_settlement_refund,
}


class _SimpleCircuitBreaker:
    """Protects upstream orchestrator from cascading stalls when a remote MCP server degrades."""

    def __init__(self, fail_threshold: int = 5, reset_sec: float = 30.0) -> None:
        self.fail_threshold = fail_threshold
        self.reset_sec = reset_sec
        self.failures = 0
        self.opened_at: float | None = None

    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if (time.monotonic() - self.opened_at) >= self.reset_sec:
            self.failures = 0
            self.opened_at = None
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.fail_threshold:
            self.opened_at = time.monotonic()


class MCPClientPool:
    """
    Physically separates Read-Only MCP calls from Write-Guarded Settlement MCP calls.
    Includes call timeout protection, internal Bearer auth headers, and circuit breaker isolation.
    """

    def __init__(self, repo: ArbitrationRepository | None = None) -> None:
        self.repo = repo
        self._breakers: dict[str, _SimpleCircuitBreaker] = {
            "readonly": _SimpleCircuitBreaker(),
            "settlement": _SimpleCircuitBreaker(),
        }

    async def _call_http_mcp(self, channel: str, server_url: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        breaker = self._breakers[channel]
        if breaker.is_open():
            return {"status": "CIRCUIT_OPEN", "error": f"MCP channel '{channel}' circuit breaker open"}

        from mcp.client.session import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        headers = {"Authorization": f"Bearer {settings.mcp_internal_token}"}

        async def _invoke() -> dict[str, Any]:
            async with streamablehttp_client(server_url, headers=headers) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments=arguments)
                    if result.content:
                        text = getattr(result.content[0], "text", "")
                        try:
                            return json.loads(text)
                        except Exception:
                            return {"raw_text": text}
                    return {}

        try:
            res = await asyncio.wait_for(_invoke(), timeout=settings.mcp_call_timeout_sec)
            breaker.record_success()
            return res
        except asyncio.TimeoutError:
            breaker.record_failure()
            return {"status": "TIMEOUT", "error": f"MCP tool {tool_name} exceeded {settings.mcp_call_timeout_sec}s"}
        except Exception as exc:
            breaker.record_failure()
            return {"status": "ERROR", "error": str(exc)}

    async def call_readonly(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Strictly only dispatches tools registered in mcp-readonly."""
        if tool_name not in READONLY_TOOL_HANDLERS:
            return {"status": "BLOCKED", "error": f"TOOL_NOT_PERMITTED_IN_READONLY: {tool_name}"}

        if settings.mcp_transport_mode == "http":
            return await self._call_http_mcp("readonly", settings.mcp_readonly_url, tool_name, arguments)

        handler = READONLY_TOOL_HANDLERS[tool_name]
        return await asyncio.wait_for(handler(**arguments, repo=self.repo), timeout=settings.mcp_call_timeout_sec)

    async def call_settlement(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dedicated write-guarded channel for financial settlement (never exposed to NativeAgentLoop)."""
        if tool_name not in SETTLEMENT_TOOL_HANDLERS:
            return {"status": "BLOCKED", "error": f"UNKNOWN_SETTLEMENT_TOOL: {tool_name}"}

        if settings.mcp_transport_mode == "http":
            return await self._call_http_mcp("settlement", settings.mcp_settlement_url, tool_name, arguments)

        handler = SETTLEMENT_TOOL_HANDLERS[tool_name]
        return await asyncio.wait_for(handler(**arguments, repo=self.repo), timeout=settings.mcp_call_timeout_sec)
