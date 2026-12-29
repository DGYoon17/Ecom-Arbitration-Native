from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from infra.db import ArbitrationRepository

_ORDER_ID_RE = re.compile(r"\b(ORD-[A-Z0-9\-]{3,32})\b", re.IGNORECASE)


def extract_order_id_from_text(text: str) -> str | None:
    if not text:
        return None
    m = _ORDER_ID_RE.search(text)
    return m.group(1).upper() if m else None


class FrontDoorSessionMemoryService:
    """
    Lightweight TTL-scoped Multi-Turn Working Memory for Front-Door Routing:
    Solves stateless clarification dead-ends (e.g., Turn 1: '帮我查快递' -> Clarification asks for order_id;
    Turn 2: 'ORD-1001' -> automatically merges Turn 1 pending context + Turn 2 order_id slot).
    """

    DEFAULT_TTL_MINUTES = 15
    MAX_HISTORY_TURNS = 6

    def __init__(self, repo: ArbitrationRepository, ttl_minutes: int = DEFAULT_TTL_MINUTES) -> None:
        self.repo = repo
        self.ttl_minutes = ttl_minutes

    async def enrich_request(
        self,
        session_id: str | None,
        message: str,
        order_id: str | None,
        buyer_id: str | None = None,
    ) -> tuple[str, str | None, dict[str, Any] | None]:
        """Merge pending clarification slots from active session if the user supplies missing slot info."""
        if not session_id:
            return message, order_id, None

        sess = await self.repo.get_frontdoor_session(session_id)
        if not sess:
            return message, order_id, None

        merged_order_id = order_id or extract_order_id_from_text(message) or sess.get("collected_slots", {}).get("order_id")
        merged_message = message

        pending_msg = (sess.get("pending_message") or "").strip()
        if pending_msg and (order_id or extract_order_id_from_text(message)):
            # Combine previous pending request with current follow-up message (e.g. bare "ORD-1001")
            if pending_msg not in message:
                merged_message = f"{pending_msg}（补充信息：{message}）"

        return merged_message, merged_order_id, sess

    async def record_turn(
        self,
        session_id: str | None,
        buyer_id: str | None,
        raw_message: str,
        resolved_order_id: str | None,
        intent: str,
        hard_flags: list[str],
        answer_preview: str,
    ) -> dict[str, Any] | None:
        if not session_id:
            return None

        prev = await self.repo.get_frontdoor_session(session_id) or {}
        slots = dict(prev.get("collected_slots") or {})
        if resolved_order_id:
            slots["order_id"] = resolved_order_id

        history = list(prev.get("turn_history") or [])
        history.append(
            {
                "user": raw_message[:120],
                "intent": intent,
                "order_id": resolved_order_id,
                "assistant": answer_preview[:120],
                "ts": datetime.now(timezone.utc).isoformat(),
            }
        )
        history = history[-self.MAX_HISTORY_TURNS :]

        # Keep pending context when clarification is waiting for missing slot (e.g. order_id)
        if intent == "CLARIFICATION_NEEDED" and "MISSING_ORDER_ID" in hard_flags:
            pending_intent = "PENDING_MISSING_ORDER_ID"
            pending_message = prev.get("pending_message") or raw_message
        else:
            pending_intent = None
            pending_message = None

        expires_at = datetime.now(timezone.utc) + timedelta(minutes=self.ttl_minutes)
        return await self.repo.upsert_frontdoor_session(
            {
                "session_id": session_id,
                "buyer_id": buyer_id or prev.get("buyer_id"),
                "pending_intent": pending_intent,
                "pending_message": pending_message,
                "collected_slots": slots,
                "turn_history": history,
                "expires_at": expires_at,
            }
        )
