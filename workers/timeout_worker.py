from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from engine.fsm import DisputeStatus, DurableArbitrationFSM, OptimisticLockError
from infra.db import ArbitrationRepository, get_repo


async def scan_expired_disputes(
    ctx: dict[str, Any] | None = None,
    repo: ArbitrationRepository | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """
    Scheduled timeout worker:
    Scans WAITING_EVIDENCE disputes past 24h wait_deadline and escalates to WAITING_HITL
    using optimistic locking (safely yields if buyer simultaneously uploads supplemental evidence).
    """
    repo = repo or await get_repo()
    fsm = DurableArbitrationFSM(repo)
    check_time = now or datetime.now(timezone.utc)
    expired = await repo.list_expired_waiting_workflows(check_time)

    escalated: list[str] = []
    lock_conflicts: list[str] = []

    for inst in expired:
        dispute_id = inst["dispute_id"]
        try:
            await fsm.transition(
                dispute_id=dispute_id,
                expected_version=inst["version"],
                to_status=DisputeStatus.WAITING_HITL,
                state_patch={
                    "timeout_escalated_at": check_time.isoformat(),
                    "timeout_reason": "超过24小时未补充凭证或未确认协商方案，系统自动升级人工仲裁",
                },
                event_type="WAIT_DEADLINE_TIMEOUT_ESCALATED",
                actor="TIMEOUT_WORKER",
            )
            escalated.append(dispute_id)
        except OptimisticLockError:
            lock_conflicts.append(dispute_id)

    return {
        "scanned": len(expired),
        "escalated": escalated,
        "optimistic_lock_conflicts": lock_conflicts,
    }
