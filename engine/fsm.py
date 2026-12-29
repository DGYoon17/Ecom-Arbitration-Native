from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from infra.db import ArbitrationRepository, OptimisticLockError


class DisputeStatus(str, Enum):
    INIT = "INIT"
    INVESTIGATING = "INVESTIGATING"
    WAITING_EVIDENCE = "WAITING_EVIDENCE"
    WAITING_HITL = "WAITING_HITL"
    SETTLING = "SETTLING"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


class IllegalTransitionError(ValueError):
    """Raised when attempting an unauthorized workflow state jump."""


ALLOWED_TRANSITIONS: dict[DisputeStatus, set[DisputeStatus]] = {
    DisputeStatus.INIT: {DisputeStatus.INVESTIGATING},
    DisputeStatus.INVESTIGATING: {
        DisputeStatus.WAITING_EVIDENCE,
        DisputeStatus.WAITING_HITL,
        DisputeStatus.SETTLING,
        DisputeStatus.CLOSED,
        DisputeStatus.FAILED,
    },
    DisputeStatus.WAITING_EVIDENCE: {
        DisputeStatus.INVESTIGATING,
        DisputeStatus.WAITING_HITL,
        DisputeStatus.SETTLING,
        DisputeStatus.CLOSED,
    },
    DisputeStatus.WAITING_HITL: {
        DisputeStatus.SETTLING,
        DisputeStatus.CLOSED,
    },
    DisputeStatus.SETTLING: {
        DisputeStatus.CLOSED,
        DisputeStatus.FAILED,
    },
    DisputeStatus.FAILED: {
        DisputeStatus.WAITING_HITL,
        DisputeStatus.CLOSED,
    },
    DisputeStatus.CLOSED: set(),
}


class DurableArbitrationFSM:
    """
    Framework-free Durable Finite State Machine:
    - Enforces explicit legal state transition matrix (cannot bypass HITL/risk gate).
    - Guarantees concurrency safety via database optimistic locking (version column).
    - Atomically appends immutable Event Sourcing entries on every transition.
    """

    def __init__(self, repo: ArbitrationRepository) -> None:
        self.repo = repo

    async def create_instance(
        self,
        dispute_id: str,
        order_id: str,
        initial_state: dict[str, Any],
        actor: str = "BUYER",
    ) -> dict[str, Any]:
        return await self.repo.create_workflow_instance(
            dispute_id=dispute_id,
            order_id=order_id,
            status=DisputeStatus.INIT.value,
            state_json=initial_state,
            actor=actor,
        )

    async def get_instance(self, dispute_id: str) -> dict[str, Any] | None:
        return await self.repo.get_workflow_instance(dispute_id)

    async def list_instances(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return await self.repo.list_workflow_instances(status=status, limit=limit)

    async def transition(
        self,
        dispute_id: str,
        expected_version: int,
        to_status: DisputeStatus,
        state_patch: dict[str, Any],
        event_type: str,
        actor: str,
        wait_deadline: datetime | None = None,
        outbox_event: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        inst = await self.repo.get_workflow_instance(dispute_id)
        if inst is None:
            raise KeyError(f"Dispute {dispute_id} not found")

        cur_status = DisputeStatus(inst["status"])
        if to_status not in ALLOWED_TRANSITIONS.get(cur_status, set()):
            raise IllegalTransitionError(f"非法状态跳转: {cur_status.value} -> {to_status.value}")

        merged_state = dict(inst["state_json"])
        merged_state.update(state_patch)

        new_version = await self.repo.transition_workflow_optimistic(
            dispute_id=dispute_id,
            expected_version=expected_version,
            from_status=cur_status.value,
            to_status=to_status.value,
            new_state=merged_state,
            event_type=event_type,
            payload_diff=state_patch,
            actor=actor,
            wait_deadline=wait_deadline,
            outbox_event=outbox_event,
        )
        return {
            "dispute_id": dispute_id,
            "order_id": inst["order_id"],
            "status": to_status.value,
            "state_json": merged_state,
            "version": new_version,
            "wait_deadline": wait_deadline.isoformat() if wait_deadline else None,
        }


__all__ = [
    "ALLOWED_TRANSITIONS",
    "DisputeStatus",
    "DurableArbitrationFSM",
    "IllegalTransitionError",
    "OptimisticLockError",
]
