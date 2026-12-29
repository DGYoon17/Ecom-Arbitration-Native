from __future__ import annotations

import time
from decimal import Decimal
import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from api.main import app
from data_seed.seed_business_db import seed_all
from domain.orchestrator import ArbitrationOrchestrator
from domain.schemas import DisputeStartRequest
from engine.config import Settings, settings
from engine.model_router import model_router
from eval.calibrate_thresholds import run_threshold_calibration
from eval.rag_eval import run_rag_ablation_benchmark
from infra.db import reset_repo_singleton
from infra.logistics_sandbox import evaluate_carrier_weight_anomaly
from infra.payment_sandbox import sign_payment_webhook
from infra.sqlite_store import SQLiteArbitrationStore
from mcp_servers.auth_middleware import MCPBearerAuthMiddleware
from mcp_servers.settlement_mcp import sign_approval_token, tool_execute_settlement_refund, verify_approval_token_detailed
from workers.job_worker import process_async_job


async def test_p0_security_defaults_failfast_cors_rbac_and_mcp_bearer_auth(tmp_path, monkeypatch):
    # 1. Verify secure defaults
    assert settings.rbac_enforced is True
    assert "*" not in settings.cors_allowed_origins
    assert len(settings.rbac_api_secret) >= 24
    assert len(settings.settlement_signing_secret) >= 24
    assert len(settings.mcp_internal_token) >= 24

    # 2. Production mode MUST fail fast on weak/missing secrets, wildcard CORS, or disabled RBAC
    with pytest.raises(ValueError, match="SECURITY_MISCONFIG"):
        Settings(app_env="production", rbac_enforced=False)
    with pytest.raises(ValueError, match="SECURITY_MISCONFIG"):
        Settings(app_env="production", cors_allowed_origins=["*"])
    with pytest.raises(ValueError, match="SECURITY_MISCONFIG"):
        Settings(
            app_env="production",
            rbac_api_secret="dev-rbac-secret-2026",
            settlement_signing_secret="x" * 32,
            mcp_internal_token="y" * 32,
            payment_webhook_secret="z" * 32,
        )

    # 3. MCP Bearer Auth Middleware blocks missing (401) & wrong (403) tokens, allows valid token (200)
    async def _ping(_request):
        return JSONResponse({"ok": True})

    protected_mcp = MCPBearerAuthMiddleware(Starlette(routes=[Route("/mcp", _ping)]))
    monkeypatch.setattr(settings, "mcp_internal_token", "mcp-strong-token-for-ci-test-123456")
    async with AsyncClient(transport=ASGITransport(app=protected_mcp), base_url="http://mcp") as mc:
        assert (await mc.get("/mcp")).status_code == 401
        assert (await mc.get("/mcp", headers={"Authorization": "Bearer wrong"})).status_code == 403
        ok = await mc.get("/mcp", headers={"Authorization": "Bearer mcp-strong-token-for-ci-test-123456"})
        assert ok.status_code == 200
        assert ok.json()["ok"] is True

    # 4. Sensitive API endpoints enforce RBAC by default (401 without secret, 403 wrong role)
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "sec_api.db"))
    monkeypatch.setattr(settings, "rbac_api_secret", "api-strong-secret-for-test-123456")
    await reset_repo_singleton()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        assert (await ac.get("/health")).status_code == 200
        assert (await ac.get("/api/settlements")).status_code == 401
        assert (await ac.post("/api/seed")).status_code == 401
        assert (
            await ac.get(
                "/api/settlements",
                headers={"X-Role": "BUYER", "X-API-Secret": "api-strong-secret-for-test-123456"},
            )
        ).status_code == 403
    await reset_repo_singleton()


async def test_p0_durable_async_jobs_retry_and_dead_letter(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "jobs.db"))
    monkeypatch.setattr(settings, "queue_backend", "inprocess")
    monkeypatch.setattr(settings, "mcp_transport_mode", "inprocess")
    monkeypatch.setattr(settings, "mock_llm", True)
    monkeypatch.setattr(settings, "rbac_api_secret", "jobs-test-secret-1234567890")
    await reset_repo_singleton()

    headers = {"X-Role": "SYSTEM", "X-API-Secret": "jobs-test-secret-1234567890"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=headers) as ac:
        await ac.post("/api/seed")

        # 1. Durable async dispute submission -> persists SUCCEEDED job record
        resp = await ac.post(
            "/api/disputes/start-async",
            json={
                "dispute_id": "JOB-DSP-01",
                "order_id": "ORD-1001",
                "buyer_claim": "草莓压烂流汁，申请全额退款",
                "uploaded_image_ids": ["img_l1_damaged_berry"],
            },
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["job_id"].startswith("job_")
        assert body["job_status"] == "SUCCEEDED"

        job_detail = (await ac.get(f"/api/jobs/{body['job_id']}")).json()
        assert job_detail["status"] == "SUCCEEDED"
        assert job_detail["attempts"] == 1
        assert job_detail["result"]["dispute_id"] == "JOB-DSP-01"

        # 2. Failed job transitions through RETRYING -> DEAD_LETTER after max_retries
        from infra.db import get_repo

        repo = await get_repo()
        bad_job = await repo.create_async_job(
            job_id="job_bad_order",
            job_type="START_DISPUTE",
            aggregate_id="DSP-MISSING",
            payload={"dispute_id": "DSP-MISSING", "order_id": "ORD-NON-EXISTENT", "buyer_claim": "test"},
            max_retries=2,
        )
        dead = await process_async_job({}, bad_job["job_id"], repo=repo)
        assert dead["status"] == "DEAD_LETTER"
        assert dead["attempts"] == 2
        assert "不存在" in (dead["last_error"] or "")

    await reset_repo_singleton()


async def test_p0_settlement_cumulative_cap_expiring_token_and_payment_reconciliation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "settle_hard.db"))
    monkeypatch.setattr(settings, "rbac_api_secret", "settle-test-secret-1234567890")
    monkeypatch.setattr(settings, "settlement_signing_secret", "hmac-sign-secret-1234567890abcdef")
    monkeypatch.setattr(settings, "payment_webhook_secret", "pay-webhook-secret-1234567890abcdef")
    await reset_repo_singleton()

    store = SQLiteArbitrationStore(str(tmp_path / "settle_unit.db"))
    await store.init_schema()
    await store.upsert_order(
        {
            "order_id": "ORD-CUM-100",
            "buyer_id": "B1",
            "buyer_phone_hash": "P1",
            "address_hash": "A1",
            "merchant_id": "M1",
            "category": "apparel",
            "paid_amount": "100.00",
            "shipping_fee": "0.00",
            "product_snapshot": {"title": "夹克"},
        }
    )

    # 1. Expiring HMAC token rejects expired timestamp
    old_tok = sign_approval_token("DSP-EXP-1", "60.00", "SPEC_1", ttl_sec=60, issued_at=int(time.time()) - 120)
    ok_exp, code_exp = verify_approval_token_detailed("DSP-EXP-1", "60.00", "SPEC_1", old_tok)
    assert ok_exp is False
    assert code_exp == "APPROVAL_TOKEN_EXPIRED"

    exp_res = await tool_execute_settlement_refund(
        dispute_id="DSP-EXP-1",
        order_id="ORD-CUM-100",
        action_type="PARTIAL_REFUND",
        refund_amount_str="60.00",
        idempotency_key="settle:DSP-EXP-1",
        dry_run=False,
        approver_id="SPEC_1",
        approval_token=old_tok,
        repo=store,
    )
    assert exp_res["status"] == "AUTH_REQUIRED"
    assert exp_res["code"] == "APPROVAL_TOKEN_EXPIRED"

    # 2. First dispute refunds ¥60.00 with valid fresh token -> SUCCESS with external_payment_id
    tok1 = sign_approval_token("DSP-CUM-1", "60.00", "SPEC_1")
    r1 = await tool_execute_settlement_refund(
        dispute_id="DSP-CUM-1",
        order_id="ORD-CUM-100",
        action_type="PARTIAL_REFUND",
        refund_amount_str="60.00",
        idempotency_key="settle:DSP-CUM-1",
        dry_run=False,
        approver_id="SPEC_1",
        approval_token=tok1,
        repo=store,
    )
    assert r1["status"] == "SUCCESS"
    assert r1["external_payment_id"].startswith("PAY-SBX-")

    # 3. Second dispute on SAME order tries to refund ¥50.00 (60 + 50 = 110 > 100) -> BLOCKED!
    r2 = await tool_execute_settlement_refund(
        dispute_id="DSP-CUM-2",
        order_id="ORD-CUM-100",
        action_type="PARTIAL_REFUND",
        refund_amount_str="50.00",
        idempotency_key="settle:DSP-CUM-2",
        dry_run=False,
        approver_id="AUTO_L1",
        repo=store,
    )
    assert r2["status"] == "BLOCKED"
    assert r2["code"] == "EXCEEDS_CUMULATIVE_ORDER_CAP"

    # 4. Remaining ¥40.00 succeeds cleanly (60 + 40 == 100)
    r3 = await tool_execute_settlement_refund(
        dispute_id="DSP-CUM-3",
        order_id="ORD-CUM-100",
        action_type="PARTIAL_REFUND",
        refund_amount_str="40.00",
        idempotency_key="settle:DSP-CUM-3",
        dry_run=False,
        approver_id="AUTO_L1",
        repo=store,
    )
    assert r3["status"] == "SUCCESS"
    assert await store.get_order_cumulative_refunded("ORD-CUM-100") == Decimal("100.00")
    await store.close()

    # 5. End-to-end Payment Sandbox Webhook Callback & Reconciliation API
    headers = {"X-Role": "SYSTEM", "X-API-Secret": "settle-test-secret-1234567890"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=headers) as ac:
        await ac.post("/api/seed")
        d = await ac.post(
            "/api/disputes/start",
            json={
                "dispute_id": "PAY-REC-01",
                "order_id": "ORD-1001",
                "buyer_claim": "草莓烂了申请全额退",
                "uploaded_image_ids": ["img_l1_damaged_berry"],
            },
        )
        ext_id = d.json()["state_json"]["settlement_result"]["external_payment_id"]
        assert ext_id.startswith("PAY-SBX-")

        # Invalid signature -> 401
        bad_cb = await ac.post(
            "/api/payments/callback",
            json={"external_payment_id": ext_id, "order_id": "ORD-1001", "amount": "39.90", "status": "SUCCESS"},
            headers={"X-Payment-Signature": "forged"},
        )
        assert bad_cb.status_code == 401

        # Valid signed callback -> RECONCILED
        sig = sign_payment_webhook(ext_id, "ORD-1001", "39.90", "SUCCESS")
        ok_cb = await ac.post(
            "/api/payments/callback",
            json={"external_payment_id": ext_id, "order_id": "ORD-1001", "amount": "39.90", "status": "SUCCESS"},
            headers={"X-Payment-Signature": sig},
        )
        assert ok_cb.status_code == 200
        assert ok_cb.json()["reconciliation_status"] == "RECONCILED"

        rec_sum = (await ac.get("/api/payments/reconcile")).json()
        assert rec_sum["counts"]["RECONCILED"] >= 1
        assert rec_sum["mismatch_rate"] == 0.0
    await reset_repo_singleton()


async def test_p0_model_failure_degrades_to_hitl_with_call_records(tmp_path, monkeypatch):
    store = SQLiteArbitrationStore(str(tmp_path / "model_fail.db"))
    await store.init_schema()
    await seed_all(store)

    # Simulate live mode where external LLM/VLM endpoint is down
    monkeypatch.setattr(settings, "mock_llm", False)
    monkeypatch.setattr(settings, "llm_api_key", "sk-live-simulated-failure-key")

    class _FailingCompletions:
        async def create(self, *args, **kwargs):
            raise TimeoutError("Simulated upstream LLM 504 timeout")

    class _FailingEmbeddings:
        async def create(self, *args, **kwargs):
            raise TimeoutError("Simulated upstream Embedding timeout")

    class _FailingClient:
        chat = type("Chat", (), {"completions": _FailingCompletions()})()
        embeddings = _FailingEmbeddings()

    monkeypatch.setattr(model_router, "_get_client", lambda capability="TEXT": _FailingClient())

    orch = ArbitrationOrchestrator(store)
    inst = await orch.start_dispute(
        DisputeStartRequest(
            dispute_id="DSP-MODEL-FAIL",
            order_id="ORD-1001",
            buyer_claim="草莓压烂流汁，申请全额退款",
            uploaded_image_ids=["img_l1_damaged_berry"],
        )
    )
    # MUST NEVER auto-settle when model failed! Must degrade to L3 WAITING_HITL with fallback records!
    assert inst["status"] == "WAITING_HITL"
    state = inst["state_json"]
    assert state["risk_gate"]["tier"] == "L3_HUMAN_HITL"
    assert any("MODEL_FAILURE_FALLBACK" in f for f in state["risk_gate"]["hard_flags"])
    assert len(state["model_fallback_reasons"]) >= 1
    assert any(r["status"] == "FALLBACK" for r in state["model_call_records"])
    assert "settlement_result" not in state
    await store.close()


async def test_p1_carrier_tolerance_calibration_rag_abstention_and_policy_governance(tmp_path, monkeypatch):
    # 1. Carrier-calibrated logistics tolerance: YT 26% variance is normal; SF 77% drop is anomaly
    yt_ok = evaluate_carrier_weight_anomaly(["YT-9001-OUT", "YT-9001-RET"], ship_weight_g=500, return_weight_g=370, category="apparel")
    assert yt_ok["carrier_code"] == "YT"
    assert yt_ok["is_weight_anomaly"] is False

    sf_fraud = evaluate_carrier_weight_anomaly(["SF-3001-OUT", "SF-3001-RET"], ship_weight_g=480, return_weight_g=110, category="electronics")
    assert sf_fraud["carrier_code"] == "SF"
    assert sf_fraud["is_weight_anomaly"] is True

    # 2. Offline threshold calibration produces grid + recommended operating points
    cal = run_threshold_calibration(save_path=str(tmp_path / "cal.json"))
    assert cal["phash_hamming"]["recommended"]["f1"] >= 0.85
    assert cal["weight_diff_ratio"]["recommended"]["fpr_false_kill_rate"] == 0.0
    assert cal["entity_risk_score"]["recommended"]["f1"] >= 0.90

    # 3. RAG QA grounding & out-of-scope abstention rate
    rag_rep = await run_rag_ablation_benchmark(save_path=str(tmp_path / "rag_eval.json"))
    assert rag_rep["eval_mode"] == "MOCK_DETERMINISTIC"
    qa = rag_rep["qa_grounding_and_abstention"]
    assert qa["available"] is True
    assert qa["answer_correctness_rate"] >= 0.80
    assert qa["citation_accuracy_rate"] >= 0.80
    assert qa["abstention_rate_on_oos"] >= 0.85

    # 4. Policy governance metadata (effective_from + approved_by) + Audit log
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "pol_gov.db"))
    monkeypatch.setattr(settings, "rbac_api_secret", "pol-gov-secret-1234567890")
    await reset_repo_singleton()
    headers = {"X-Role": "MEMORY_ADMIN", "X-API-Secret": "pol-gov-secret-1234567890"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=headers) as ac:
        await ac.post("/api/seed")
        up = await ac.post(
            "/api/policies/upgrade",
            json={
                "category": "apparel",
                "new_version": "apparel_v2.1",
                "effective_from": "2026-12-30T00:00:00+00:00",
                "approved_by": "RISK_DIRECTOR_LIN",
            },
        )
        assert up.status_code == 200
        assert up.json()["approved_by"] == "RISK_DIRECTOR_LIN"
        logs = (await ac.get("/api/audit/logs")).json()["audit_logs"]
        assert any(lg["action"] == "POLICY_UPGRADE" and lg["actor_id"] == "RISK_DIRECTOR_LIN" for lg in logs)
    await reset_repo_singleton()


async def test_p2_shadow_canary_prometheus_metrics_and_rtbf_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_backend", "sqlite")
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "p2_ops.db"))
    monkeypatch.setattr(settings, "mock_llm", True)
    monkeypatch.setattr(settings, "shadow_mode_enabled", True)
    monkeypatch.setattr(settings, "rbac_api_secret", "p2-ops-secret-1234567890")
    await reset_repo_singleton()

    headers = {"X-Role": "SYSTEM", "X-API-Secret": "p2-ops-secret-1234567890"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=headers) as ac:
        await ac.post("/api/seed")

        # 1. Shadow Mode intercepts L1 auto-settlement into WAITING_HITL with shadow preview recorded!
        r = await ac.post(
            "/api/disputes/start",
            json={
                "dispute_id": "SHADOW-L1-01",
                "order_id": "ORD-1001",
                "buyer_claim": "草莓压烂流汁，申请全额退款",
                "uploaded_image_ids": ["img_l1_damaged_berry"],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "WAITING_HITL"
        assert body["state_json"]["shadow_canary"]["intercepted_by_shadow_canary"] is True
        assert body["state_json"]["shadow_canary"]["shadow_proposed_amount"] == "39.90"
        assert "settlement_result" not in body["state_json"]

        # 2. Prometheus /metrics exposition format check
        m = await ac.get("/metrics")
        assert m.status_code == 200
        assert "arbitration_disputes_total" in m.text
        assert "arbitration_pipeline_latency_p95_ms" in m.text

        # 3. RTBF returns statutory retention boundaries & appends immutable audit log
        rtbf = await ac.post("/api/memory/rtbf/BUYER_VIP_01", json={"reason": "ACCOUNT_CLOSURE"})
        assert rtbf.status_code == 200
        assert "retention_boundaries" in rtbf.json()
        logs = (await ac.get("/api/audit/logs")).json()["audit_logs"]
        assert any(lg["action"] == "RTBF_ERASURE" and lg["resource_id"] == "BUYER_VIP_01" for lg in logs)
    await reset_repo_singleton()
