from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, AsyncIterator


class ProgressEventBus:
    """
    Real-time progress stream bus backing GET /api/disputes/{dispute_id}/stream (SSE).
    Stores the ordered history of stages per dispute so late subscribers catch up immediately.
    """

    def __init__(self, max_disputes: int = 300) -> None:
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._order: list[str] = []
        self._max_disputes = max_disputes

    def publish(self, dispute_id: str, stage: str, message: str, data: dict[str, Any] | None = None, done: bool = False) -> None:
        event = {
            "dispute_id": dispute_id,
            "stage": stage,
            "message": message,
            "data": data or {},
            "done": done,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if dispute_id not in self._history:
            self._history[dispute_id] = []
            self._order.append(dispute_id)
            if len(self._order) > self._max_disputes:
                old = self._order.pop(0)
                self._history.pop(old, None)
                self._subscribers.pop(old, None)
        self._history[dispute_id].append(event)

        for q in list(self._subscribers.get(dispute_id, [])):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def get_history(self, dispute_id: str) -> list[dict[str, Any]]:
        return list(self._history.get(dispute_id, []))

    async def subscribe_sse(self, dispute_id: str, timeout_sec: float = 30.0) -> AsyncIterator[str]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.setdefault(dispute_id, []).append(q)
        try:
            # Flush already-emitted stages immediately
            seen = 0
            for ev in self.get_history(dispute_id):
                seen += 1
                yield f"event: {ev['stage']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if ev.get("done"):
                    return

            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=timeout_sec)
                except asyncio.TimeoutError:
                    yield f"event: KEEPALIVE\ndata: {json.dumps({'dispute_id': dispute_id, 'done': True})}\n\n"
                    return
                if seen > 0:
                    # Deduplicate if already sent in history snapshot
                    hist = self._history.get(dispute_id, [])
                    if ev in hist[:seen]:
                        continue
                yield f"event: {ev['stage']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if ev.get("done"):
                    return
        finally:
            subs = self._subscribers.get(dispute_id, [])
            if q in subs:
                subs.remove(q)


progress_bus = ProgressEventBus()
