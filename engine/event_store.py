from __future__ import annotations

from typing import Any

from infra.db import ArbitrationRepository


class EventStore:
    """Reads immutable workflow_events and supports deterministic Time-Travel replay."""

    def __init__(self, repo: ArbitrationRepository) -> None:
        self.repo = repo

    async def get_timeline(self, dispute_id: str) -> list[dict[str, Any]]:
        return await self.repo.get_workflow_events(dispute_id)

    async def replay_to_seq(self, dispute_id: str, target_seq: int | None = None) -> dict[str, Any]:
        """Reconstruct exact workflow state snapshot at any historical seq_no."""
        events = await self.repo.get_workflow_events(dispute_id)
        if not events:
            raise KeyError(f"No events found for dispute {dispute_id}")

        state: dict[str, Any] = {}
        last_event = events[0]
        applied: list[dict[str, Any]] = []

        for ev in events:
            if target_seq is not None and ev["seq_no"] > target_seq:
                break
            diff = ev.get("payload_diff") or {}
            if isinstance(diff, dict):
                state.update(diff)
            last_event = ev
            applied.append(ev)

        return {
            "dispute_id": dispute_id,
            "replayed_seq_no": last_event["seq_no"],
            "total_events": len(events),
            "status_at_seq": last_event["to_status"],
            "event_type": last_event["event_type"],
            "actor": last_event["actor"],
            "timestamp": last_event["created_at"],
            "reconstructed_state": state,
            "applied_event_count": len(applied),
        }
