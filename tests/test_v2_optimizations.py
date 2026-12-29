from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from api.main import app
from domain.guardrails import sanitize_buyer_message
from domain.pii import mask_pii_text
from engine.config import settings
from infra.db import reset_repo_singleton
from infra.sqlite_store import SQLiteArbitrationStore
from memory.entity_memory import EntityRiskMemoryService, hash_normalized_address, normalize_address


def test_pii_masking_before_external_llm():
    raw = "买家张三手机 13812345678，身份证 33010619950512123X，住址 杭州市余杭区文一西路3栋201室，邮箱 test@example.com"
    masked, mapping = mask_pii_text(raw)
    assert "13812345678" not in masked
    assert "33010619950512123X" not in masked
    assert "test@example.com" not in masked
    assert "<PHONE_1>" in masked
    assert "<IDCARD_1>" in masked
    assert len(mapping) >= 4


def test_anti_probing_buyer_message_sanitizer():
    leaky = "拒绝退款：因为你的退货称重偏差 77% 超过 35% 阈值，且命中 pHash 盗图和地址哈希黑名单！"
    safe, leaks = sanitize_buyer_message(leaky)
    assert len(leaks) >= 2
    assert "35%" not in safe
    assert "pHash" not in safe
    assert "黑名单" not in safe

    normal = "已为您办理部分补偿 ¥30.00，款项将原路退回。"
    same, no_leaks = sanitize_buyer_message(normal)
    assert same == normal
    assert no_leaks == []


def test_chinese_address_normalization_defeats_minor_fraud_edits():
    a1 = "杭州市余杭区 未来科技城 3栋 201室"
    a2 = "杭州市余杭区-未来科技城，3幢201房"
    a3 = "杭州市余杭区未来科技城3号楼201房间"
    assert normalize_address(a1) == normalize_address(a2) == normalize_address(a3)
    assert hash_normalized_address(a1) == hash_normalized_address(a2) == hash_normalized_address(a3)


async def test_2hop_fraud_ring_detection(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "ring.db"))
    await store.init_schema()
    # Account A (blacklisted addr_A + phone_1)
    # Account B (addr_A + phone_2)  -- 1 hop from A via addr_A
    # Account C (addr_C + phone_2)  -- 2 hops from A via phone_2 -> B -> addr_A!
    base_snap = {"title": "测试商品", "seven_day_return": True}
    await store.upsert_order({"order_id": "R-1", "buyer_id": "ACC_A", "address_hash": "ADDR_A", "buyer_phone_hash": "PHONE_1", "merchant_id": "M1", "category": "fresh", "paid_amount": "30.00", "product_snapshot": base_snap})
    await store.upsert_order({"order_id": "R-2", "buyer_id": "ACC_B", "address_hash": "ADDR_A", "buyer_phone_hash": "PHONE_2", "merchant_id": "M1", "category": "fresh", "paid_amount": "30.00", "product_snapshot": base_snap})
    await store.upsert_order({"order_id": "R-3", "buyer_id": "ACC_C", "address_hash": "ADDR_C", "buyer_phone_hash": "PHONE_2", "merchant_id": "M2", "category": "fresh", "paid_amount": "30.00", "product_snapshot": base_snap})

    svc = EntityRiskMemoryService(store)
    await svc.upsert_risk_fact("ADDRESS_HASH", "ADDR_A", "IMAGE_FRAUD", "实锤盗图欺诈地址")

    # Account C shares NO direct address with ADDR_A, but is 2 hops away via PHONE_2 -> ACC_B -> ADDR_A!
    ring = await svc.detect_fraud_ring_2hop("ACC_C", "ADDR_C", "PHONE_2")
    assert ring["ring_detected"] is True
    assert any(r["entity_id"] == "ADDR_A" and r["risk_tag"] == "IMAGE_FRAUD" for r in ring["inherited_risks"])
    await store.close()


async def test_v2_api_rbac_outbox_sse_mediation_and_shadow_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "v2_api.db"))
    monkeypatch.setattr(settings, "queue_backend", "inprocess")
    monkeypatch.setattr(settings, "mcp_transport_mode", "inprocess")
    monkeypatch.setattr(settings, "mock_llm", True)
    monkeypatch.setattr(settings, "rbac_enforced", True)
    monkeypatch.setattr(settings, "rbac_api_secret", "test-secret-999")
    await reset_repo_singleton()

    spec_headers = {"X-Role": "SPECIALIST", "X-API-Secret": "test-secret-999"}
    admin_headers = {"X-Role": "MEMORY_ADMIN", "X-API-Secret": "test-secret-999"}
    buyer_headers = {"X-Role": "BUYER", "X-API-Secret": "test-secret-999"}
    sys_headers = {"X-Role": "SYSTEM", "X-API-Secret": "test-secret-999"}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        await ac.post("/api/seed", headers=sys_headers)

        # 1. Dynamic Multi-Turn L2 Mediation: ORD-2001 initial offer -> buyer counter ¥60 (above ceiling -> final counter) -> buyer accepts or counters ¥45 (auto settles!)
        r_med = await ac.post(
            "/api/disputes/start",
            headers=buyer_headers,
            json={
                "dispute_id": "V2-MED-1",
                "order_id": "ORD-2001",
                "buyer_claim": "跑鞋轻微溢胶，申请处理",
                "uploaded_image_ids": ["img_shoe_minor_glue"],
            },
        )
        assert r_med.status_code == 200
        assert r_med.json()["status"] == "WAITING_EVIDENCE"

        # Counter above merchant ceiling (¥80) -> Mediation Agent sends best-and-final counter (stays WAITING_EVIDENCE)
        r_c1 = await ac.post(
            "/api/disputes/V2-MED-1/evidence",
            headers=buyer_headers,
            json={"action": "COUNTER_OFFER", "counter_offer_amount": "80.00"},
        )
        assert r_c1.status_code == 200
        assert r_c1.json()["status"] == "WAITING_EVIDENCE"

        # Buyer counters ¥45.00 (within authorized ceiling <= ¥50) -> Auto accepts & settles atomically with Outbox!
        r_c2 = await ac.post(
            "/api/disputes/V2-MED-1/evidence",
            headers=buyer_headers,
            json={"action": "COUNTER_OFFER", "counter_offer_amount": "45.00"},
        )
        assert r_c2.status_code == 200
        assert r_c2.json()["status"] == "CLOSED"
        assert r_c2.json()["state_json"]["settlement_result"]["settled_amount"] == "45.00"

        # Verify Transactional Outbox recorded and relayed to SENT!
        obx = (await ac.get("/api/outbox", headers=spec_headers)).json()["outbox_events"]
        assert any(e["aggregate_id"] == "V2-MED-1" and e["status"] == "SENT" for e in obx)

        # 2. SSE Progress Stream check on completed dispute history
        sse_resp = await ac.get("/api/disputes/V2-MED-1/stream", headers=buyer_headers)
        assert sse_resp.status_code == 200
        assert "event: FETCHING_FACTS" in sse_resp.text
        assert "event: RISK_GATE" in sse_resp.text
        assert "event: COMPLETED" in sse_resp.text

        # 3. RBAC enforcement on L3 human-ruling + Shadow Canary Precedent Gate
        r_gray = await ac.post(
            "/api/disputes/start",
            headers=buyer_headers,
            json={
                "dispute_id": "V2-GRAY-1",
                "order_id": "ORD-5001",
                "buyer_claim": "鞋盒压扁，要求仅退款",
                "uploaded_image_ids": ["img_shoebox_crushed_shoe_ok"],
            },
        )
        assert r_gray.json()["status"] == "WAITING_HITL"

        ruling_payload = {
            "approver_id": "SPEC_007",
            "approved": True,
            "overridden": True,
            "final_action": "RETURN_REFUND",
            "final_refund_amount": "459.00",
            "shipping_payer": "INSURANCE",
            "override_reason": "鞋盒运输压损不支持仅退款，支持退货退款且由运费险承担运费。",
        }
        # No credentials -> 401
        assert (await ac.post("/api/disputes/V2-GRAY-1/human-ruling", json=ruling_payload)).status_code == 401
        # Wrong role (BUYER) -> 403
        assert (await ac.post("/api/disputes/V2-GRAY-1/human-ruling", json=ruling_payload, headers=buyer_headers)).status_code == 403
        # Valid SPECIALIST -> 200
        ok_r = await ac.post("/api/disputes/V2-GRAY-1/human-ruling", json=ruling_payload, headers=spec_headers)
        assert ok_r.status_code == 200

        # Shadow Canary Regression Gate before activating distilled CANDIDATE precedent!
        cands = (await ac.get("/api/memory/precedents", params={"status": "CANDIDATE"}, headers=admin_headers)).json()["precedents"]
        assert len(cands) >= 1
        sid = cands[0]["skill_id"]
        sh = await ac.post(f"/api/memory/precedents/{sid}/shadow-eval", headers=admin_headers)
        assert sh.status_code == 200
        sh_body = sh.json()
        assert sh_body["gate_passed"] is True
        assert sh_body["target_cases_improved"] >= 1
        assert sh_body["collateral_regressions"] == 0

    await reset_repo_singleton()
