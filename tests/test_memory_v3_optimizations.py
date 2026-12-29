from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

from httpx import ASGITransport, AsyncClient

from api.main import app
from data_seed.seed_business_db import seed_all
from domain.handlers import FrontDoorDispatcher
from domain.router import FrontDoorRequest
from engine.config import settings
from engine.context_budget import ContextBudgetManager
from infra.db import reset_repo_singleton
from infra.sqlite_store import SQLiteArbitrationStore
from mcp_servers.client_pool import MCPClientPool
from memory.entity_memory import EntityRiskMemoryService, compute_decayed_risk_score
from memory.precedent_memory import PrecedentMemoryService
from workers.consolidation_worker import consolidate_closed_dispute


async def test_causal_consolidation_false_positive_clearance_idempotency_and_merchant_memory(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "mem_v3_causal.db"))
    await store.init_schema()
    em = EntityRiskMemoryService(store)

    # 1. Human clears a false-positive WEIGHT_MISMATCH flag and approves refund -> MUST NOT write fraud tag!
    fp_payload = {
        "final_instance": {
            "dispute_id": "DSP-FP-01",
            "order_id": "ORD-FP-01",
            "state_json": {
                "order_snapshot": {
                    "order_id": "ORD-FP-01",
                    "buyer_id": "BUYER_INNOCENT",
                    "merchant_id": "MERCH_FAULTY_01",
                    "address_hash": "ADDR_INNOCENT",
                    "buyer_phone_hash": "PHONE_INNOCENT",
                    "category": "electronics",
                },
                "risk_gate": {"hard_flags": ["WEIGHT_MISMATCH_SHIP_500g_RET_100g_DIFF_80%"]},
                "human_decision": {
                    "approved": True,
                    "overridden": False,
                    "final_action": "FULL_REFUND",
                    "final_refund_amount": "199.00",
                },
                "proposed_ruling": {"liability_party": "MERCHANT"},
                "visual_facts": [{"defect_type": "SEVERE_DAMAGE"}],
                "settlement_result": {"status": "SUCCESS", "settled_amount": "199.00"},
            },
        }
    }
    res_fp = await consolidate_closed_dispute({}, fp_payload, repo=store)
    assert res_fp["false_positive_cleared"] is True
    buyer_mems = await em.query_profile("BUYER_INNOCENT", "MERCH_FAULTY_01", "ADDR_INNOCENT", "PHONE_INNOCENT")
    # Innocent buyer MUST have zero fraud tags
    assert not any(m["entity_type"] in ("BUYER", "ADDRESS_HASH", "PHONE_HASH") for m in buyer_mems)
    # Faulty merchant MUST receive BAD_MERCHANT accountability memory!
    assert any(m["entity_type"] == "MERCHANT" and m["risk_tag"] == "BAD_MERCHANT" for m in buyer_mems)

    # 2. Confirmed fraud (human REJECT_CLAIM) writes fraud tag AND is strictly idempotent under outbox retries
    fraud_payload = {
        "final_instance": {
            "dispute_id": "DSP-CONFIRMED-FRAUD",
            "order_id": "ORD-CF-01",
            "state_json": {
                "order_snapshot": {
                    "order_id": "ORD-CF-01",
                    "buyer_id": "BUYER_SCAMMER",
                    "merchant_id": "MERCH_OK",
                    "address_hash": "ADDR_SCAM",
                    "buyer_phone_hash": "PHONE_SCAM",
                    "category": "fresh",
                },
                "risk_gate": {"hard_flags": ["IMAGE_DUPLICATE_FRAUD_MATCH_ORD-HIST-001"]},
                "human_decision": {
                    "approved": False,
                    "overridden": False,
                    "final_action": "REJECT_CLAIM",
                },
                "settlement_result": {"status": "REJECTED_NO_PAYOUT"},
            },
        }
    }
    r1 = await consolidate_closed_dispute({}, fraud_payload, repo=store)
    r2 = await consolidate_closed_dispute({}, fraud_payload, repo=store)
    assert any(u["op"] == "ADD" for u in r1["entity_updates"])
    assert all(u["op"] == "NOOP_IDEMPOTENT" for u in r2["entity_updates"])

    scammer_mems = await em.query_profile("BUYER_SCAMMER", "MERCH_OK", "ADDR_SCAM", "PHONE_SCAM")
    buyer_mem = next(m for m in scammer_mems if m["entity_type"] == "BUYER")
    assert buyer_mem["risk_tag"] == "IMAGE_FRAUD"
    assert buyer_mem["occurrence_count"] == 1
    await store.close()


async def test_entity_memory_version_chain_per_event_decay_and_vip_return_rate(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "mem_v3_entity.db"))
    await store.init_schema()
    em = EntityRiskMemoryService(store)
    now = datetime.now(timezone.utc)

    # 1. Append-only version chain (supersedes_id) + per-event exponential decay
    t_old = now - timedelta(days=200)
    _, m1 = await em.upsert_risk_fact(
        "BUYER", "B_DECAY", "NORMAL_RETURN", "200天前退货", source_dispute_id="D-OLD", occurred_at=t_old
    )
    op2, m2 = await em.upsert_risk_fact(
        "BUYER", "B_DECAY", "NORMAL_RETURN", "今天退货", source_dispute_id="D-NEW", occurred_at=now
    )
    assert op2 == "UPDATE"
    assert m2["memory_id"] != m1["memory_id"]
    assert m2["supersedes_id"] == m1["memory_id"]
    assert len(m2["event_timestamps"]) == 2

    # Compare against two returns both occurring today: old+new must score strictly lower than today+today!
    _, m_today1 = await em.upsert_risk_fact(
        "BUYER", "B_TODAY", "NORMAL_RETURN", "今日退货1", source_dispute_id="DT-1", occurred_at=now
    )
    _, m_today2 = await em.upsert_risk_fact(
        "BUYER", "B_TODAY", "NORMAL_RETURN", "今日退货2", source_dispute_id="DT-2", occurred_at=now
    )
    assert compute_decayed_risk_score(m2, now=now) < compute_decayed_risk_score(m_today2, now=now)

    # 2. VIP buyer with 10 orders in 30 days and 3 normal returns (30% < 40%) MUST NOT escalate to SERIAL_REFUNDER!
    for i in range(10):
        await store.upsert_order(
            {
                "order_id": f"VIP-ORD-{i}",
                "buyer_id": "BUYER_VIP_BIG",
                "buyer_phone_hash": "PH_VIP",
                "address_hash": "ADDR_VIP",
                "merchant_id": "M1",
                "category": "apparel",
                "paid_amount": "120.00",
                "product_snapshot": {"title": f"衣服{i}"},
                "delivered_at": now - timedelta(days=5),
            }
        )
    for i in range(3):
        _, vip_mem = await em.upsert_risk_fact(
            "ADDRESS_HASH", "ADDR_VIP", "NORMAL_RETURN", f"VIP正常退货{i}", source_dispute_id=f"VIP-D-{i}", occurred_at=now
        )
    assert vip_mem["risk_tag"] == "NORMAL_RETURN"
    assert vip_mem["occurrence_count"] == 3

    # 3. High-rate abuser (3 orders in 30 days, 3 returns -> 100% >= 40%) MUST escalate!
    for i in range(3):
        await store.upsert_order(
            {
                "order_id": f"ABU-ORD-{i}",
                "buyer_id": "BUYER_ABUSER",
                "buyer_phone_hash": "PH_ABU",
                "address_hash": "ADDR_ABU",
                "merchant_id": "M1",
                "category": "apparel",
                "paid_amount": "120.00",
                "product_snapshot": {"title": f"衣服{i}"},
                "delivered_at": now - timedelta(days=2),
            }
        )
    for i in range(3):
        _, abu_mem = await em.upsert_risk_fact(
            "ADDRESS_HASH", "ADDR_ABU", "NORMAL_RETURN", f"频繁退货{i}", source_dispute_id=f"ABU-D-{i}", occurred_at=now
        )
    assert abu_mem["risk_tag"] == "SERIAL_REFUNDER"
    await store.close()


async def test_2hop_fraud_ring_hub_pruning_protects_campus_parcel_locker(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "mem_v3_hub.db"))
    await store.init_schema()
    em = EntityRiskMemoryService(store)
    now = datetime.now(timezone.utc)

    # Seed 18 distinct students all sharing one public campus locker address (degree 18 > 15 -> Super-Node Hub!)
    for i in range(18):
        await store.upsert_order(
            {
                "order_id": f"CAMPUS-ORD-{i}",
                "buyer_id": f"STUDENT_{i}",
                "buyer_phone_hash": f"PHONE_STU_{i}",
                "address_hash": "ADDR_CAMPUS_LOCKER",
                "merchant_id": "M1",
                "category": "fresh",
                "paid_amount": "25.00",
                "product_snapshot": {"title": "零食"},
                "delivered_at": now - timedelta(days=3),
            }
        )

    # One bad student committed fraud
    await em.upsert_risk_fact("BUYER", "STUDENT_0", "IMAGE_FRAUD", "盗图欺诈", source_dispute_id="D-BAD-STU")

    # Innocent STUDENT_17 at the same campus locker MUST NOT be falsely tainted by 2-hop address contagion!
    ring = await em.detect_fraud_ring_2hop("STUDENT_17", "ADDR_CAMPUS_LOCKER", "PHONE_STU_17")
    assert ring["ring_detected"] is False
    assert "ADDR_CAMPUS_LOCKER" in ring["pruned_hubs"]
    await store.close()


async def test_precedent_pii_scrub_threshold_dedup_conflict_feedback_and_clause_stale(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "mem_v3_prec.db"))
    await store.init_schema()
    await seed_all(store)
    pm = PrecedentMemoryService(store)

    # 1. Deterministic PII scrubbing before saving into public precedent table
    sk1 = await pm.distill_from_override(
        dispute_id="DSP-PII-1",
        category="apparel",
        buyer_claim="鞋盒运输压扁变形，鞋子完好，联系手机 13812345678 要求仅退款",
        proposed_ruling={"recommended_action": "PARTIAL_REFUND", "cited_policy_ids": ["APP-1.3"]},
        human_decision={
            "final_action": "RETURN_REFUND",
            "shipping_payer": "INSURANCE",
            "override_reason": "鞋盒压损不支持仅退款，支持退货退款，勿联系 13999998888",
        },
        source_clause_ids=["APP-1.3"],
    )
    assert "13812345678" not in sk1["trigger_condition"]
    assert "13999998888" not in sk1["ruling_guideline"]
    assert sk1["source_clause_ids"] == ["APP-1.3"]
    assert sk1["dedup_action"] == "CREATED"

    # 2. Dedup merge on identical trigger + same action -> support_count increments to 2
    sk1_dup = await pm.distill_from_override(
        dispute_id="DSP-PII-2",
        category="apparel",
        buyer_claim="鞋盒运输压扁变形，鞋子完好，申请仅退款",
        proposed_ruling={"recommended_action": "PARTIAL_REFUND"},
        human_decision={
            "final_action": "RETURN_REFUND",
            "shipping_payer": "INSURANCE",
            "override_reason": "鞋盒压损不影响鞋体穿着，支持退货退款",
        },
        source_clause_ids=["APP-1.3"],
    )
    assert sk1_dup["dedup_action"] == "MERGED"
    assert sk1_dup["skill_id"] == sk1["skill_id"]
    assert sk1_dup["support_count"] == 2

    # 3. Conflict detection on same trigger + conflicting action -> status == CONFLICT_REVIEW
    sk_conf = await pm.distill_from_override(
        dispute_id="DSP-CONF-1",
        category="apparel",
        buyer_claim="鞋盒运输压扁变形，鞋子完好，要求仅退款",
        proposed_ruling={"recommended_action": "RETURN_REFUND"},
        human_decision={
            "final_action": "FULL_REFUND",
            "shipping_payer": "NONE",
            "override_reason": "鞋盒压扁直接全额仅退款",
        },
    )
    assert sk_conf["dedup_action"] == "CONFLICT_FLAGGED"
    assert sk_conf["status"] == "CONFLICT_REVIEW"
    assert sk_conf["conflict_with_skill_id"] == sk1["skill_id"]

    # 4. Dual-threshold relevance gate: matching query hits, unrelated apparel query returns []!
    await pm.activate_skill(sk1["skill_id"])
    hit_shoebox = await pm.search_active("apparel", "鞋盒压扁变形，鞋子完好")
    assert any(h["skill_id"] == sk1["skill_id"] for h in hit_shoebox)

    unrelated_zipper = await pm.search_active("apparel", "羽绒服拉链卡死脱线开裂")
    assert unrelated_zipper == []

    # 5. Clause-granular staleness: upgrading APP-9.9 MUST NOT stale APP-1.3 precedent; upgrading APP-1.3 MUST!
    sk_other = await pm.distill_from_override(
        dispute_id="DSP-ZIP-1",
        category="apparel",
        buyer_claim="羽绒服防盗扣被剪无法二次销售",
        proposed_ruling={"recommended_action": "RETURN_REFUND"},
        human_decision={
            "final_action": "REJECT_CLAIM",
            "shipping_payer": "NONE",
            "override_reason": "防盗扣拆除不支持无理由退货",
        },
        source_clause_ids=["APP-2.2"],
    )
    await pm.activate_skill(sk_other["skill_id"])

    up1 = await pm.upgrade_policy_and_invalidate_stale(
        "apparel", "apparel_v2.0", affected_clause_ids=["APP-2.2"]
    )
    assert up1["marked_stale_precedents"] == 1
    active_after = {s["skill_id"] for s in await store.list_precedent_skills(status="ACTIVE")}
    assert sk1["skill_id"] in active_after
    assert sk_other["skill_id"] not in active_after

    # 6. Online feedback auto-suspension when hit_count >= 5 and override_rate > 30%
    for _ in range(3):
        fb = await pm.record_outcome_feedback(sk1["skill_id"], was_overridden=False)
    for _ in range(2):
        fb = await pm.record_outcome_feedback(sk1["skill_id"], was_overridden=True)
    assert fb is not None
    assert fb["hit_count"] == 5
    assert fb["overridden_count"] == 2
    assert fb["status"] == "SUSPENDED"
    assert fb["auto_suspended"] is True
    await store.close()


async def test_frontdoor_session_memory_recovers_missing_order_id_across_turns(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "mem_v3_sess.db"))
    await store.init_schema()
    await seed_all(store)
    dispatcher = FrontDoorDispatcher(store)

    # Turn 1: Missing order_id -> CLARIFICATION_NEEDED, stored in session_id="sess_logistics_01"
    t1 = await dispatcher.dispatch(
        FrontDoorRequest(message="帮我查一下我的快递到哪了", session_id="sess_logistics_01", buyer_id="BUYER_VIP_01")
    )
    assert t1["route_decision"]["intent"] == "CLARIFICATION_NEEDED"
    assert "MISSING_ORDER_ID" in t1["route_decision"]["hard_flags"]

    # Turn 2: User replies ONLY with bare order_id -> SessionMemory seamlessly recovers ORDER_LOGISTICS_QUERY!
    t2 = await dispatcher.dispatch(
        FrontDoorRequest(message="ORD-1001", session_id="sess_logistics_01", buyer_id="BUYER_VIP_01")
    )
    assert t2["session_recovered"] is True
    assert t2["effective_order_id"] == "ORD-1001"
    assert t2["route_decision"]["intent"] == "ORDER_LOGISTICS_QUERY"
    assert t2["handler"] == "OrderQueryHandler"
    assert t2["result"]["found"] is True
    await store.close()


async def test_spill_readback_incremental_vlm_cache_gc_and_rtbf(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "mem_v3_api.db"))
    monkeypatch.setattr(settings, "tool_spill_dir", str(tmp_path / "spills"))
    monkeypatch.setattr(settings, "queue_backend", "inprocess")
    monkeypatch.setattr(settings, "mcp_transport_mode", "inprocess")
    monkeypatch.setattr(settings, "mock_llm", True)
    monkeypatch.setattr(settings, "rbac_enforced", True)
    monkeypatch.setattr(settings, "rbac_api_secret", "memv3-test-secret-2026-strong")
    await reset_repo_singleton()

    # 1. ContextBudgetManager spill PII masking + paginated read_spill_slice + path-traversal guard + TTL GC
    cbm = ContextBudgetManager(spill_dir=str(tmp_path / "spills"))
    big_payload = {"detail": ("物流明细记录 " + "13812345678 ") * 200}
    spilled = cbm.truncate_tool_output(big_payload, max_chars=400)
    assert spilled["truncated"] is True
    spill_id = spilled["spill_id"]

    # Read back via MCP readonly pool
    pool = MCPClientPool()
    sl = await pool.call_readonly("read_spill_slice", {"spill_id": spill_id, "offset": 0, "limit": 500})
    assert sl["found"] is True
    assert "13812345678" not in sl["content"]
    assert "<PHONE_1>" in sl["content"]
    assert sl["has_more"] is True

    # Path traversal blocked
    bad_sl = await pool.call_readonly("read_spill_slice", {"spill_id": "../secret.json", "offset": 0, "limit": 200})
    assert bad_sl["found"] is False
    assert bad_sl["error"] == "INVALID_SPILL_ID"

    # Age spill file > 24h and verify cleanup
    old_ts = time.time() - 30 * 3600
    os.utime(tmp_path / "spills" / spill_id, (old_ts, old_ts))

    headers = {"X-Role": "SYSTEM", "X-API-Secret": "memv3-test-secret-2026-strong"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=headers) as ac:
        await ac.post("/api/seed")

        # 2. Incremental VLM cache on evidence resume
        r1 = await ac.post(
            "/api/disputes/start",
            json={
                "dispute_id": "V3-VLM-CACHE",
                "order_id": "ORD-2002",
                "buyer_claim": "杯子碎了申请退款",
                "uploaded_image_ids": ["img_blurry_outer_box"],
            },
        )
        assert r1.status_code == 200
        assert r1.json()["state_json"]["vlm_cache_hits"] == 0

        r2 = await ac.post(
            "/api/disputes/V3-VLM-CACHE/evidence",
            json={
                "action": "UPLOAD_EVIDENCE",
                "new_image_ids": ["img_clear_item_cracked"],
                "buyer_note": "补传清晰图",
            },
        )
        assert r2.status_code == 200
        # Existing img_blurry_outer_box served from visual_facts_by_id cache!
        assert r2.json()["state_json"]["vlm_cache_hits"] == 1

        # 3. Memory GC endpoint cleans expired spill + archives old decayed non-severe memory
        from infra.db import get_repo

        repo = await get_repo()
        em = EntityRiskMemoryService(repo)
        await em.upsert_risk_fact(
            "BUYER",
            "BUYER_OLD_GC",
            "NORMAL_RETURN",
            "250天前正常退货",
            occurred_at=datetime.now(timezone.utc) - timedelta(days=250),
        )
        gc_resp = await ac.post("/api/memory/gc")
        assert gc_resp.status_code == 200
        gc_body = gc_resp.json()
        assert gc_body["entity_memory_gc"]["archived_count"] >= 1
        assert gc_body["expired_spill_files_deleted"] >= 1

        # 4. RTBF erasure endpoint deletes buyer memories & sessions
        await em.upsert_risk_fact("BUYER", "BUYER_RTBF_01", "NORMAL_RETURN", "待遗忘记录")
        await ac.post(
            "/api/chat/dispatch",
            json={"message": "帮我查一下我的快递到哪了", "session_id": "sess_rtbf", "buyer_id": "BUYER_RTBF_01"},
        )
        rtbf_resp = await ac.post("/api/memory/rtbf/BUYER_RTBF_01", json={"reason": "USER_ACCOUNT_DELETION"})
        assert rtbf_resp.status_code == 200
        rtbf_body = rtbf_resp.json()
        assert rtbf_body["erased_entity_memories"] >= 1
        assert rtbf_body["erased_sessions"] >= 1
        assert (await ac.get("/api/memory/sessions/sess_rtbf")).status_code == 404

    await reset_repo_singleton()
