from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from engine.context_budget import ContextBudgetManager
from engine.model_router import ModelRouter
from engine.telemetry import TelemetryTracer
from mcp_servers.client_pool import MCPClientPool

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class AgentLoopMetrics:
    steps: int = 0
    tool_calls_executed: int = 0
    blocked_tool_attempts: int = 0
    total_tokens: int = 0
    hit_budget_fuse: bool = False
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


class NativeAgentLoop:
    """
    Pure native Function-Calling Agent Loop (Zero LangChain/LangGraph dependency):
    - Hard read-only tool whitelist (physically blocks financial write tools).
    - Concurrent read-only tool execution via asyncio.gather.
    - Context budget compaction & oversized tool output spilling.
    - Hard step & token fuse protection.
    """

    def __init__(
        self,
        router: ModelRouter,
        mcp_pool: MCPClientPool,
        budget: ContextBudgetManager,
        tracer: TelemetryTracer,
    ) -> None:
        self.router = router
        self.mcp_pool = mcp_pool
        self.budget = budget
        self.tracer = tracer

    async def run_investigation(
        self,
        system_prompt: str,
        initial_blackboard: dict[str, Any],
        allowed_readonly_tools: list[dict[str, Any]],
        output_schema: type[TModel],
        mock_output_builder: Callable[[], TModel] | None = None,
        max_steps: int = 6,
        max_tokens_budget: int = 12000,
    ) -> tuple[TModel, AgentLoopMetrics]:
        allowed_names = {t["function"]["name"] for t in allowed_readonly_tools}
        metrics = AgentLoopMetrics()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(initial_blackboard, ensure_ascii=False)},
        ]

        for step in range(1, max_steps + 1):
            metrics.steps = step
            messages = self.budget.compact_if_needed(messages, token_limit=6000)

            with self.tracer.span(f"native_agent_step_{step}", {"step": step, "msg_count": len(messages)}) as sp:
                resp = await self.router.chat_complete(
                    task_tier="REASONING",
                    messages=messages,
                    tools=allowed_readonly_tools,
                )
                step_tokens = getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0
                metrics.total_tokens += int(step_tokens)
                msg = resp.choices[0].message
                messages.append(msg.model_dump(exclude_none=True))
                sp.output = {"step_tokens": step_tokens, "has_tool_calls": bool(msg.tool_calls)}

                if not msg.tool_calls:
                    result = await self.router.parse_structured(
                        messages=messages,
                        response_format=output_schema,
                        task_tier="REASONING",
                        mock_builder=mock_output_builder,
                    )
                    return result, metrics

                async def _exec_one(tc: Any) -> tuple[str, str, dict[str, Any]]:
                    fn_name = tc.function.name
                    if fn_name not in allowed_names:
                        metrics.blocked_tool_attempts += 1
                        return tc.id, fn_name, {"error": "TOOL_NOT_PERMITTED", "tool": fn_name}
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        args = {}
                    raw_res = await self.mcp_pool.call_readonly(fn_name, args)
                    compact = self.budget.truncate_tool_output(raw_res, max_chars=1500)
                    metrics.tool_calls_executed += 1
                    return tc.id, fn_name, compact

                results = await asyncio.gather(*[_exec_one(tc) for tc in msg.tool_calls])
                for tc_id, fn_name, content in results:
                    metrics.tool_trace.append({"step": step, "tool": fn_name, "blocked": "error" in content})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": json.dumps(content, ensure_ascii=False),
                        }
                    )

            if metrics.total_tokens >= max_tokens_budget:
                metrics.hit_budget_fuse = True
                break

        metrics.hit_budget_fuse = metrics.hit_budget_fuse or (metrics.steps >= max_steps)
        messages.append(
            {
                "role": "user",
                "content": "已触发步数或 Token 预算上限，请立即基于现有证据输出保守结构化裁决结论。",
            }
        )
        result = await self.router.parse_structured(
            messages=messages,
            response_format=output_schema,
            task_tier="REASONING",
            mock_builder=mock_output_builder,
        )
        return result, metrics
