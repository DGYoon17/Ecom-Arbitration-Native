from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol


class OptimisticLockError(Exception):
    """Raised when a workflow state transition collides on optimistic lock version."""


class ArbitrationRepository(Protocol):
    async def init_schema(self) -> None: ...
    async def close(self) -> None: ...

    # Business data
    async def upsert_order(self, order: dict[str, Any]) -> None: ...
    async def get_order(self, order_id: str) -> dict[str, Any] | None: ...
    async def list_orders(self) -> list[dict[str, Any]]: ...

    async def upsert_logistics(self, record: dict[str, Any]) -> None: ...
    async def get_logistics_by_order(self, order_id: str) -> list[dict[str, Any]]: ...

    async def insert_im_message(self, order_id: str, sender_role: str, content: str, created_at: datetime | None = None) -> None: ...
    async def clear_im_messages(self, order_id: str) -> None: ...
    async def get_im_messages(self, order_id: str, keyword: str | None = None) -> list[dict[str, Any]]: ...

    # Policy & Knowledge Base RAG
    async def upsert_policy_chunk(self, chunk: dict[str, Any]) -> None: ...
    async def search_policies_hybrid(
        self,
        category: str | None,
        tokenized_query: str,
        query_embedding: list[float],
        top_k: int = 4,
        retrieval_mode: str = "hybrid",
    ) -> list[dict[str, Any]]: ...
    async def get_policy_kb_stats(self) -> dict[str, Any]: ...
    async def get_active_policy_version(self, category: str) -> str: ...
    async def upgrade_policy_version(
        self,
        category: str,
        new_version: str,
        effective_from: datetime | None = None,
        approved_by: str = "POLICY_ADMIN",
    ) -> int: ...

    # Visual fingerprints
    async def save_image_fingerprint(self, fp: dict[str, Any]) -> None: ...
    async def get_image_fingerprint(self, image_id: str) -> dict[str, Any] | None: ...
    async def list_other_image_fingerprints(self, exclude_order_id: str) -> list[dict[str, Any]]: ...
    async def search_similar_image_fingerprints(
        self,
        exclude_order_id: str,
        query_embedding: list[float],
        top_k: int = 20,
    ) -> list[dict[str, Any]]: ...

    # Entity risk memory
    async def upsert_entity_risk_memory(self, mem: dict[str, Any]) -> dict[str, Any]: ...
    async def supersede_entity_risk_memory(self, old_memory_id: str, new_mem: dict[str, Any]) -> dict[str, Any]: ...
    async def query_entity_risk_memories(
        self,
        entity_pairs: list[tuple[str, str]],
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]: ...
    async def invalidate_entity_memory(self, memory_id: str, reason: str) -> bool: ...
    async def list_entity_memories(self, limit: int = 100) -> list[dict[str, Any]]: ...
    async def archive_entity_memories(self, memory_ids: list[str], reason: str) -> int: ...
    async def erase_buyer_data_rtbf(self, buyer_id: str, reason: str) -> dict[str, int]: ...
    async def count_recent_orders_for_entity(
        self, entity_type: str, entity_id: str, window_days: int = 30
    ) -> int: ...

    # Precedent procedural memory
    async def save_precedent_skill(self, skill: dict[str, Any]) -> dict[str, Any]: ...
    async def search_active_precedents(
        self,
        category: str,
        tokenized_query: str,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[dict[str, Any]]: ...
    async def update_precedent_status(self, skill_id: str, status: str) -> bool: ...
    async def record_precedent_feedback(
        self,
        skill_id: str,
        hit_delta: int = 0,
        accepted_delta: int = 0,
        overridden_delta: int = 0,
        auto_suspend_min_hits: int = 5,
        auto_suspend_override_rate: float = 0.30,
    ) -> dict[str, Any] | None: ...
    async def mark_precedents_stale_by_policy(
        self,
        category: str,
        active_policy_version: str,
        affected_clause_ids: list[str] | None = None,
    ) -> int: ...
    async def list_precedent_skills(self, status: str | None = None) -> list[dict[str, Any]]: ...

    # Lightweight Front-Door Multi-Turn Session Memory
    async def get_frontdoor_session(self, session_id: str, now: datetime | None = None) -> dict[str, Any] | None: ...
    async def upsert_frontdoor_session(self, session: dict[str, Any]) -> dict[str, Any]: ...
    async def delete_expired_frontdoor_sessions(self, now: datetime | None = None) -> int: ...

    # Settlement ledger (Idempotent + Cumulative Cap + Payment Reconciliation)
    async def insert_settlement_idempotent(
        self,
        idempotency_key: str,
        dispute_id: str,
        order_id: str,
        action_type: str,
        amount: Decimal,
        shipping_payer: str,
        approved_by: str,
        approval_sig: str | None = None,
        external_payment_id: str | None = None,
        reconciliation_status: str = "PENDING_CALLBACK",
    ) -> tuple[bool, dict[str, Any]]: ...
    async def get_order_cumulative_refunded(self, order_id: str) -> Decimal: ...
    async def reconcile_payment_callback(
        self,
        external_payment_id: str,
        callback_amount: Decimal,
        callback_status: str,
    ) -> dict[str, Any]: ...
    async def get_reconciliation_summary(self) -> dict[str, Any]: ...
    async def list_settlements(self, dispute_id: str | None = None) -> list[dict[str, Any]]: ...

    # Durable FSM & Event Sourcing
    async def create_workflow_instance(
        self,
        dispute_id: str,
        order_id: str,
        status: str,
        state_json: dict[str, Any],
        actor: str = "SYSTEM",
    ) -> dict[str, Any]: ...
    async def get_workflow_instance(self, dispute_id: str) -> dict[str, Any] | None: ...
    async def list_workflow_instances(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]: ...
    async def transition_workflow_optimistic(
        self,
        dispute_id: str,
        expected_version: int,
        from_status: str,
        to_status: str,
        new_state: dict[str, Any],
        event_type: str,
        payload_diff: dict[str, Any],
        actor: str,
        wait_deadline: datetime | None = None,
        outbox_event: dict[str, Any] | None = None,
    ) -> int: ...
    async def get_workflow_events(self, dispute_id: str) -> list[dict[str, Any]]: ...
    async def list_expired_waiting_workflows(self, now: datetime) -> list[dict[str, Any]]: ...

    # Transactional Outbox & Dead-Letter Queue
    async def list_pending_outbox_events(self, limit: int = 50) -> list[dict[str, Any]]: ...
    async def mark_outbox_sent(self, outbox_id: str) -> None: ...
    async def record_outbox_failure(self, outbox_id: str, error: str, max_retries: int = 3) -> str: ...
    async def list_outbox_events(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]: ...

    # Durable Async Jobs Queue
    async def create_async_job(
        self,
        job_id: str,
        job_type: str,
        aggregate_id: str,
        payload: dict[str, Any],
        max_retries: int = 3,
    ) -> dict[str, Any]: ...
    async def get_async_job(self, job_id: str) -> dict[str, Any] | None: ...
    async def list_async_jobs(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]: ...
    async def update_async_job(
        self,
        job_id: str,
        status: str,
        attempts: int | None = None,
        result: dict[str, Any] | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any] | None: ...

    # Immutable Governance & Compliance Audit Logs
    async def append_audit_log(
        self,
        actor_role: str,
        actor_id: str,
        action: str,
        resource_type: str,
        resource_id: str,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    async def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]: ...

    # 2-Hop Fraud Ring Entity Graph Helper (SQL-scoped local traversal + Super-Node Hub Pruning)
    async def list_order_entity_edges(self) -> list[dict[str, str]]: ...
    async def query_local_2hop_entity_neighbors(
        self,
        buyer_id: str,
        address_hash: str,
        phone_hash: str,
        window_days: int = 90,
        hub_degree_limit: int = 15,
    ) -> dict[str, Any]: ...


_repo_instance: ArbitrationRepository | None = None


async def get_repo() -> ArbitrationRepository:
    global _repo_instance
    if _repo_instance is not None:
        return _repo_instance

    from engine.config import settings

    settings.ensure_dirs()
    if settings.storage_backend == "postgres":
        from infra.postgres_store import PostgresArbitrationStore

        store: ArbitrationRepository = PostgresArbitrationStore(settings.database_url)
    else:
        from infra.sqlite_store import SQLiteArbitrationStore

        store = SQLiteArbitrationStore(settings.sqlite_path)

    await store.init_schema()
    _repo_instance = store
    return _repo_instance


async def reset_repo_singleton() -> None:
    global _repo_instance
    if _repo_instance is not None:
        await _repo_instance.close()
        _repo_instance = None
