from __future__ import annotations

from typing import Any

from arq import cron
from arq.connections import RedisSettings

from engine.config import settings
from engine.context_budget import ContextBudgetManager
from infra.db import ArbitrationRepository, get_repo
from memory.entity_memory import EntityRiskMemoryService
from memory.precedent_memory import PrecedentMemoryService
from workers.job_worker import process_async_job
from workers.outbox_relay import relay_pending_outbox_events
from workers.timeout_worker import scan_expired_disputes


async def consolidate_closed_dispute(
    ctx: dict[str, Any],
    payload: dict[str, Any],
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    """
    Async Sleep-time Memory Consolidation Worker (V3 Causal & Idempotent):
    1. Causal Fraud Gate: ONLY writes fraud entity memory when fraud is confirmed (never penalizes
       false-positive flags that a human specialist cleared & approved; prevents echo-chamber loop).
    2. Dispute-level idempotency via source_dispute_id (safe under Outbox at-least-once retries).
    3. Merchant Accountability Loop: records BAD_MERCHANT memory when merchant fault / broken IM promise causes refund.
    4. Precedent Feedback Loop: updates hit/accepted/overridden metrics & auto-suspends degrading precedents.
    5. Distills CANDIDATE/MERGED/CONFLICT_REVIEW precedent skill with clause-granular provenance.
    """
    repo = repo or await get_repo()
    inst = payload["final_instance"]
    dispute_id = inst["dispute_id"]
    state = inst["state_json"]
    order_snap = state.get("order_snapshot") or {}
    risk_gate = state.get("risk_gate") or {}
    hard_flags: list[str] = risk_gate.get("hard_flags") or []
    human_dec = state.get("human_decision") or {}
    proposed = state.get("proposed_ruling") or {}
    settlement = state.get("settlement_result") or {}

    em_svc = EntityRiskMemoryService(repo)
    pm_svc = PrecedentMemoryService(repo)

    entity_updates: list[dict[str, Any]] = []
    precedent_feedback: list[dict[str, Any]] = []
    distilled_skill: dict[str, Any] | None = None
    false_positive_cleared = False

    buyer_id = order_snap.get("buyer_id")
    merchant_id = order_snap.get("merchant_id")
    addr_hash = order_snap.get("address_hash")
    phone_hash = order_snap.get("buyer_phone_hash")
    order_id = order_snap.get("order_id", inst.get("order_id", ""))

    # Direct objective fraud flags (excluding pure echo of prior HIGH_RISK_ENTITY_MEMORY)
    direct_fraud_flags = [f for f in hard_flags if not f.startswith("HIGH_RISK_ENTITY_MEMORY")]

    # Causal Fraud Confirmation Check:
    # If a human reviewed the dispute and explicitly approved payout (not REJECT_CLAIM) without confirm_fraud=True,
    # treat triggered hard_flags as a false positive clearance — DO NOT penalize buyer/address/phone!
    human_reviewed = bool(human_dec)
    human_rejected_claim = (not human_dec.get("approved", True)) or (human_dec.get("final_action") == "REJECT_CLAIM")
    human_confirmed_fraud = bool(human_dec.get("confirm_fraud") is True or human_rejected_claim)

    if hard_flags and human_reviewed and not human_confirmed_fraud:
        false_positive_cleared = True
    elif direct_fraud_flags and buyer_id and (not human_reviewed or human_confirmed_fraud):
        if any("IMAGE_DUPLICATE" in f for f in direct_fraud_flags):
            tag = "IMAGE_FRAUD"
        elif any("WEIGHT_MISMATCH" in f for f in direct_fraud_flags):
            tag = "EMPTY_PARCEL"
        elif any("INJECTION_ATTEMPT" in f for f in direct_fraud_flags):
            tag = "INJECTION_ATTEMPT"
        else:
            tag = "SERIAL_REFUNDER"

        summary = f"工单 {dispute_id}(订单 {order_id}) 经终审确认为高危欺诈: {', '.join(direct_fraud_flags)}"
        op, mem = await em_svc.upsert_risk_fact(
            "BUYER", buyer_id, tag, summary, source_dispute_id=dispute_id
        )
        entity_updates.append({"op": op, "entity_type": "BUYER", "memory_id": mem["memory_id"], "risk_tag": mem["risk_tag"]})
        if addr_hash:
            op2, mem2 = await em_svc.upsert_risk_fact(
                "ADDRESS_HASH", addr_hash, tag, summary, source_dispute_id=dispute_id
            )
            entity_updates.append({"op": op2, "entity_type": "ADDRESS_HASH", "memory_id": mem2["memory_id"], "risk_tag": mem2["risk_tag"]})
        if phone_hash:
            op3, mem3 = await em_svc.upsert_risk_fact(
                "PHONE_HASH", phone_hash, tag, summary, source_dispute_id=dispute_id
            )
            entity_updates.append({"op": op3, "entity_type": "PHONE_HASH", "memory_id": mem3["memory_id"], "risk_tag": mem3["risk_tag"]})
    elif buyer_id and addr_hash and settlement.get("status") == "SUCCESS":
        # Track normal return frequency on address_hash (sliding window + return rate gated)
        summary = f"订单 {order_id} 正常售后退款结案"
        op, mem = await em_svc.upsert_risk_fact(
            "ADDRESS_HASH", addr_hash, "NORMAL_RETURN", summary, source_dispute_id=dispute_id
        )
        entity_updates.append({"op": op, "entity_type": "ADDRESS_HASH", "memory_id": mem["memory_id"], "risk_tag": mem["risk_tag"]})

    # 2. Merchant Accountability Memory (BAD_MERCHANT closed loop)
    visual_facts = state.get("visual_facts") or []
    im_promises = state.get("im_promises") or []
    merchant_at_fault = (
        settlement.get("status") == "SUCCESS"
        and proposed.get("liability_party") == "MERCHANT"
        and (
            bool(im_promises)
            or any(v.get("defect_type") in ("SEVERE_DAMAGE", "EXPIRED", "WRONG_ITEM") for v in visual_facts)
        )
    )
    if merchant_id and merchant_at_fault:
        m_reason = "严重商品破损/变质" if any(v.get("defect_type") in ("SEVERE_DAMAGE", "EXPIRED") for v in visual_facts) else "未兑现站内IM售后承诺"
        m_summary = f"工单 {dispute_id}(订单 {order_id}) 判定商家全责({m_reason})，赔付 ¥{settlement.get('settled_amount', '0.00')}"
        op_m, mem_m = await em_svc.upsert_risk_fact(
            "MERCHANT", merchant_id, "BAD_MERCHANT", m_summary, source_dispute_id=dispute_id
        )
        entity_updates.append({"op": op_m, "entity_type": "MERCHANT", "memory_id": mem_m["memory_id"], "risk_tag": mem_m["risk_tag"]})

    # 3. Online Feedback Loop for Cited Active Precedents (auto-suspends if override rate > 30% at >= 5 hits)
    cited_prec_ids: list[str] = proposed.get("cited_precedent_ids") or []
    for pid in cited_prec_ids:
        fb = await pm_svc.record_outcome_feedback(
            skill_id=pid,
            was_overridden=bool(human_dec.get("overridden")),
        )
        if fb:
            precedent_feedback.append(fb)

    # 4. Precedent Procedural Memory distillation on human specialist override
    if human_dec.get("overridden") and human_dec.get("override_reason"):
        source_clause_ids = list(proposed.get("cited_policy_ids") or [])
        if not source_clause_ids:
            source_clause_ids = [p["clause_id"] for p in (state.get("matched_policies") or [])[:2]]
        distilled_skill = await pm_svc.distill_from_override(
            dispute_id=dispute_id,
            category=order_snap.get("category", "general"),
            buyer_claim=state.get("buyer_claim", ""),
            proposed_ruling=proposed,
            human_decision=human_dec,
            source_clause_ids=source_clause_ids,
        )

    return {
        "dispute_id": dispute_id,
        "false_positive_cleared": false_positive_cleared,
        "entity_updates": entity_updates,
        "precedent_feedback": precedent_feedback,
        "distilled_candidate_skill_id": distilled_skill["skill_id"] if distilled_skill else None,
        "distilled_status": distilled_skill.get("status") if distilled_skill else None,
    }


async def run_memory_gc_job(
    ctx: dict[str, Any] | None = None,
    repo: ArbitrationRepository | None = None,
    min_score: float = 0.05,
    min_age_days: int = 180,
    spill_max_age_hours: int = 24,
) -> dict[str, Any]:
    """Scheduled Memory Lifecycle GC: archives decayed memories, deletes expired sessions, cleans old spill files."""
    repo = repo or await get_repo()
    em_gc = await EntityRiskMemoryService(repo).archive_decayed_memories(
        min_score=min_score, min_age_days=min_age_days
    )
    expired_sessions = await repo.delete_expired_frontdoor_sessions()
    cleaned_spills = ContextBudgetManager().cleanup_expired_spills(max_age_hours=spill_max_age_hours)
    return {
        "entity_memory_gc": em_gc,
        "expired_sessions_deleted": expired_sessions,
        "expired_spill_files_deleted": cleaned_spills,
    }


class WorkerSettings:
    """ARQ Redis Worker entrypoint: `arq workers.consolidation_worker.WorkerSettings`"""

    functions = [consolidate_closed_dispute, relay_pending_outbox_events, run_memory_gc_job, process_async_job]
    cron_jobs = [
        cron(scan_expired_disputes, minute=None),         # Every minute: 24h timeout escalation
        cron(relay_pending_outbox_events, minute=None),   # Every minute: Outbox reliable relay
        cron(run_memory_gc_job, hour=3, minute=15),       # Daily 03:15: Memory GC + Session/Spill cleanup
    ]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
