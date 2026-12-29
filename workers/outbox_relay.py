from __future__ import annotations

from typing import Any

from infra.db import ArbitrationRepository, get_repo


async def relay_pending_outbox_events(
    ctx: dict[str, Any] | None = None,
    repo: ArbitrationRepository | None = None,
    max_retries: int = 3,
    limit: int = 50,
) -> dict[str, Any]:
    """
    Transactional Outbox Relay Worker:
    Guarantees at-least-once delivery of post-settlement consolidation tasks even if Redis/Worker
    transiently fails; moves permanently failing events into DEAD_LETTER after max_retries.
    """
    repo = repo or await get_repo()
    pending = await repo.list_pending_outbox_events(limit=limit)
    sent_ids: list[str] = []
    dead_letter_ids: list[str] = []
    retried_ids: list[str] = []

    from workers.consolidation_worker import consolidate_closed_dispute

    for ev in pending:
        outbox_id = ev["outbox_id"]
        try:
            if ev["topic"] == "CONSOLIDATE_DISPUTE":
                await consolidate_closed_dispute({}, ev["payload"], repo=repo)
            await repo.mark_outbox_sent(outbox_id)
            sent_ids.append(outbox_id)
        except Exception as exc:
            new_status = await repo.record_outbox_failure(outbox_id, str(exc), max_retries=max_retries)
            if new_status == "DEAD_LETTER":
                dead_letter_ids.append(outbox_id)
            else:
                retried_ids.append(outbox_id)

    return {
        "scanned": len(pending),
        "sent": sent_ids,
        "retried": retried_ids,
        "dead_letter": dead_letter_ids,
    }
