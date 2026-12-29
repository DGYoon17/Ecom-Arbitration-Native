from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from typing import Any
import uuid

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.auth import require_roles
from data_seed.seed_business_db import seed_all
from domain.handlers import FrontDoorDispatcher
from domain.orchestrator import ArbitrationOrchestrator
from domain.router import FrontDoorRequest, IntentRouter
from domain.schemas import (
    DisputeStartRequest,
    EvidenceResumeRequest,
    HumanRulingRequest,
    MemoryInvalidateRequest,
    MemoryRTBFRequest,
    PaymentCallbackRequest,
    PolicyUpgradeRequest,
)
from engine.config import settings
from engine.event_store import EventStore
from engine.fsm import IllegalTransitionError, OptimisticLockError
from engine.metrics import metrics_registry
from engine.progress_bus import progress_bus
from engine.telemetry import local_trace_store
from infra.db import get_repo, reset_repo_singleton
from infra.payment_sandbox import verify_payment_webhook
from memory.entity_memory import EntityRiskMemoryService, compute_decayed_risk_score
from memory.precedent_memory import PrecedentMemoryService
from vision.storage import image_storage
from workers.consolidation_worker import run_memory_gc_job
from workers.job_worker import enqueue_start_dispute_job, process_async_job
from workers.outbox_relay import relay_pending_outbox_events
from workers.timeout_worker import scan_expired_disputes


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    repo = await get_repo()
    orders = await repo.list_orders()
    if not orders:
        await seed_all(repo)
    yield
    await reset_repo_singleton()


app = FastAPI(
    title="E-commerce Return & Exchange Arbitration Agent API",
    version="0.2.0",
    description="Framework-Free Durable FSM + Event Sourcing + MCP + Three-Layer Memory Arbitration API (Reference Prototype)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Role", "X-API-Secret", "X-Payment-Signature", "Authorization"],
)

settings.ensure_dirs()
app.mount("/static/images", StaticFiles(directory=settings.image_storage_dir), name="images")

_ALL_AUTH_ROLES = ("BUYER", "MERCHANT", "SPECIALIST", "MEMORY_ADMIN", "SYSTEM")
_OPS_ROLES = ("SPECIALIST", "MEMORY_ADMIN", "SYSTEM")


@app.get("/health")
async def health() -> dict[str, Any]:
    repo = await get_repo()
    orders = await repo.list_orders()
    disputes = await repo.list_workflow_instances(limit=200)
    precedents = await repo.list_precedent_skills()
    entities = await repo.list_entity_memories(limit=200)
    return {
        "status": "ok",
        "app_env": settings.app_env,
        "rbac_enforced": settings.rbac_enforced,
        "storage_backend": settings.storage_backend,
        "queue_backend": settings.queue_backend,
        "mcp_transport_mode": settings.mcp_transport_mode,
        "mock_llm": settings.mock_llm,
        "shadow_mode_enabled": settings.shadow_mode_enabled,
        "canary_auto_settle_ratio": settings.canary_auto_settle_ratio,
        "max_auto_refund_amount": str(settings.max_auto_refund_amount),
        "counts": {
            "orders": len(orders),
            "disputes_total": len(disputes),
            "waiting_hitl": sum(1 for d in disputes if d["status"] == "WAITING_HITL"),
            "waiting_evidence": sum(1 for d in disputes if d["status"] == "WAITING_EVIDENCE"),
            "closed": sum(1 for d in disputes if d["status"] == "CLOSED"),
            "precedents_active": sum(1 for p in precedents if p["status"] == "ACTIVE"),
            "precedents_candidate": sum(1 for p in precedents if p["status"] == "CANDIDATE"),
            "entity_risk_memories": len(entities),
        },
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics() -> str:
    """Prometheus text exposition metrics endpoint (requests, latency P95, model fallbacks/cost, settlements, jobs)."""
    return metrics_registry.render_prometheus_text()


@app.get("/api/metrics/summary")
async def metrics_summary(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    return metrics_registry.summary()


@app.post("/api/seed")
async def trigger_seed(role: str = Depends(require_roles("MEMORY_ADMIN", "SYSTEM"))) -> dict[str, Any]:
    repo = await get_repo()
    summary = await seed_all(repo)
    await repo.append_audit_log(role, role, "SEED_DATABASE", "SYSTEM", "seed", summary)
    return {"status": "seeded", "summary": summary}


@app.get("/api/orders")
async def list_orders(_role: str = Depends(require_roles(*_ALL_AUTH_ROLES))) -> dict[str, Any]:
    repo = await get_repo()
    orders = await repo.list_orders()
    serialized = []
    for o in orders:
        item = dict(o)
        item["paid_amount"] = str(o["paid_amount"])
        item["shipping_fee"] = str(o["shipping_fee"])
        serialized.append(item)

    img_dir = Path(settings.image_storage_dir)
    sample_images = sorted([p.stem for p in img_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    return {"orders": serialized, "available_images": sample_images}


@app.post("/api/images/upload")
async def upload_evidence_image(
    file: UploadFile = File(...),
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")
    orig_name = Path(file.filename or "upload.png")
    ext = orig_name.suffix.lstrip(".") or "png"
    safe_stem = "".join(c for c in orig_name.stem if c.isalnum() or c in ("_", "-"))[:24] or "upload"
    image_id = f"up_{safe_stem}_{uuid.uuid4().hex[:6]}"
    saved_path = image_storage.save_bytes(image_id, ext, content)
    return {
        "image_id": image_id,
        "file_path": str(saved_path),
        "file_url": f"/static/images/{saved_path.name}",
    }


@app.post("/api/chat/route")
async def preview_intent_route(
    req: FrontDoorRequest,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    """Dry-run 3-stage IntentRouter inspection (pure read-only decision, ZERO side effects)."""
    decision = await IntentRouter().route(req)
    return decision.model_dump()


@app.post("/api/chat/dispatch")
async def dispatch_frontdoor_message(
    req: FrontDoorRequest,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    """Unified customer-service front door: IntentRouter -> HANDLER_REGISTRY decoupled execution."""
    repo = await get_repo()
    dispatcher = FrontDoorDispatcher(repo)
    try:
        return await dispatcher.dispatch(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/disputes/start")
async def start_dispute(
    req: DisputeStartRequest,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    orch = ArbitrationOrchestrator(repo)
    try:
        return await orch.start_dispute(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OptimisticLockError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/disputes/start-async", status_code=202)
async def start_dispute_async(
    req: DisputeStartRequest,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    """
    Durable async dispute submission (replaces fragile bare asyncio.create_task):
    Persists job row in async_jobs (QUEUED -> RUNNING -> SUCCEEDED | RETRYING -> DEAD_LETTER)
    and dispatches to ARQ (prod) or durable inline worker (inprocess).
    """
    repo = await get_repo()
    order = await repo.get_order(req.order_id)
    if not order:
        raise HTTPException(status_code=400, detail=f"订单 {req.order_id} 不存在")
    job = await enqueue_start_dispute_job(repo, req)
    return {
        "job_id": job["job_id"],
        "dispute_id": job["aggregate_id"],
        "job_status": job["status"],
        "status": "ACCEPTED",
        "job_url": f"/api/jobs/{job['job_id']}",
        "stream_url": f"/api/disputes/{job['aggregate_id']}/stream",
    }


@app.get("/api/jobs")
async def list_async_jobs(
    status: str | None = None,
    limit: int = 100,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    return {"jobs": await repo.list_async_jobs(status=status, limit=limit)}


@app.get("/api/jobs/{job_id}")
async def get_async_job(
    job_id: str,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    job = await repo.get_async_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Async job {job_id} not found")
    return job


@app.post("/api/jobs/{job_id}/retry")
async def retry_async_job_endpoint(
    job_id: str,
    role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    job = await repo.get_async_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Async job {job_id} not found")
    await repo.update_async_job(job_id, status="QUEUED", attempts=0, last_error=None)
    result = await process_async_job({}, job_id, repo=repo)
    await repo.append_audit_log(role, role, "RETRY_ASYNC_JOB", "ASYNC_JOB", job_id, {"status": result.get("status")})
    return result


@app.get("/api/disputes/{dispute_id}/stream")
async def stream_dispute_progress(
    dispute_id: str,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> StreamingResponse:
    """Server-Sent Events (SSE) live progress stream for long-running VLM + reasoning pipelines."""
    return StreamingResponse(
        progress_bus.subscribe_sse(dispute_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/disputes")
async def list_disputes(
    status: str | None = None,
    limit: int = 100,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    items = await repo.list_workflow_instances(status=status, limit=limit)
    return {"disputes": items}


@app.get("/api/disputes/{dispute_id}")
async def get_dispute_detail(
    dispute_id: str,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    inst = await repo.get_workflow_instance(dispute_id)
    if not inst:
        raise HTTPException(status_code=404, detail=f"Dispute {dispute_id} not found")
    events = await repo.get_workflow_events(dispute_id)
    settlements = await repo.list_settlements(dispute_id=dispute_id)
    spans = local_trace_store.get_trace(dispute_id)
    return {
        "instance": inst,
        "events": events,
        "settlements": settlements,
        "trace_spans": spans,
        "langfuse_url": f"{settings.langfuse_host}/traces/{dispute_id}" if settings.langfuse_enabled else None,
    }


@app.post("/api/disputes/{dispute_id}/evidence")
async def submit_buyer_evidence_or_negotiation(
    dispute_id: str,
    req: EvidenceResumeRequest,
    _role: str = Depends(require_roles(*_ALL_AUTH_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    orch = ArbitrationOrchestrator(repo)
    try:
        return await orch.resume_from_buyer_response(dispute_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, IllegalTransitionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OptimisticLockError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/disputes/{dispute_id}/human-ruling")
async def submit_human_ruling(
    dispute_id: str,
    req: HumanRulingRequest,
    role: str = Depends(require_roles("SPECIALIST")),
) -> dict[str, Any]:
    repo = await get_repo()
    orch = ArbitrationOrchestrator(repo)
    try:
        res = await orch.apply_human_ruling(dispute_id, req)
        await repo.append_audit_log(
            role,
            req.approver_id,
            "HUMAN_RULING",
            "DISPUTE",
            dispute_id,
            {
                "approved": req.approved,
                "overridden": req.overridden,
                "final_action": req.final_action,
                "final_refund_amount": req.final_refund_amount,
            },
        )
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, IllegalTransitionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OptimisticLockError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/disputes/{dispute_id}/replay")
async def replay_dispute_state(
    dispute_id: str,
    seq_no: int | None = Query(default=None),
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    store = EventStore(repo)
    try:
        return await store.replay_to_seq(dispute_id, target_seq=seq_no)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/workers/scan-timeouts")
async def run_timeout_scan(
    simulate_advance_hours: int = 0,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    now = datetime.now(timezone.utc) + timedelta(hours=simulate_advance_hours)
    return await scan_expired_disputes(repo=repo, now=now)


@app.get("/api/outbox")
async def list_outbox_events(
    status: str | None = None,
    limit: int = 100,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    return {"outbox_events": await repo.list_outbox_events(status=status, limit=limit)}


@app.post("/api/workers/relay-outbox")
async def trigger_outbox_relay(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    repo = await get_repo()
    return await relay_pending_outbox_events(repo=repo)


# ---- Payment Sandbox Callback & Reconciliation Endpoints ----
@app.post("/api/payments/callback")
async def payment_sandbox_callback(
    req: PaymentCallbackRequest,
    x_payment_signature: str | None = Header(default=None, alias="X-Payment-Signature"),
) -> dict[str, Any]:
    """HMAC-verified webhook endpoint simulating external payment gateway settlement confirmation & reconciliation."""
    if not verify_payment_webhook(req.external_payment_id, req.order_id, req.amount, req.status, x_payment_signature):
        raise HTTPException(status_code=401, detail="无效的支付回调签名 (X-Payment-Signature)")
    try:
        amt = Decimal(req.amount).quantize(Decimal("0.01"))
    except InvalidOperation as exc:
        raise HTTPException(status_code=400, detail=f"非法回调金额: {req.amount}") from exc

    repo = await get_repo()
    res = await repo.reconcile_payment_callback(req.external_payment_id, amt, req.status)
    metrics_registry.inc("payment_reconcile_total", labels={"status": res.get("reconciliation_status", "UNKNOWN")})
    await repo.append_audit_log(
        "PAYMENT_GATEWAY",
        "SANDBOX_WEBHOOK",
        "PAYMENT_RECONCILE",
        "SETTLEMENT",
        req.external_payment_id,
        res,
    )
    if not res.get("found"):
        raise HTTPException(status_code=404, detail=f"External payment {req.external_payment_id} not found")
    return res


@app.get("/api/payments/reconcile")
async def get_payment_reconciliation(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    repo = await get_repo()
    return await repo.get_reconciliation_summary()


# ---- Memory Governance & Compliance Endpoints ----
@app.get("/api/memory/precedents")
async def list_precedents(
    status: str | None = None,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    return {"precedents": await repo.list_precedent_skills(status=status)}


@app.post("/api/memory/precedents/{skill_id}/shadow-eval")
async def shadow_eval_precedent(
    skill_id: str,
    _role: str = Depends(require_roles("MEMORY_ADMIN", "SPECIALIST")),
) -> dict[str, Any]:
    repo = await get_repo()
    try:
        return await PrecedentMemoryService(repo).run_shadow_canary_eval(skill_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/memory/precedents/{skill_id}/activate")
async def activate_precedent(
    skill_id: str,
    role: str = Depends(require_roles("MEMORY_ADMIN")),
) -> dict[str, Any]:
    repo = await get_repo()
    ok = await PrecedentMemoryService(repo).activate_skill(skill_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Precedent {skill_id} not found")
    await repo.append_audit_log(role, role, "PRECEDENT_ACTIVATE", "PRECEDENT", skill_id, {"status": "ACTIVE"})
    return {"skill_id": skill_id, "status": "ACTIVE"}


@app.post("/api/memory/precedents/{skill_id}/reject")
async def reject_precedent(
    skill_id: str,
    role: str = Depends(require_roles("MEMORY_ADMIN")),
) -> dict[str, Any]:
    repo = await get_repo()
    ok = await PrecedentMemoryService(repo).reject_skill(skill_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Precedent {skill_id} not found")
    await repo.append_audit_log(role, role, "PRECEDENT_REJECT", "PRECEDENT", skill_id, {"status": "REJECTED"})
    return {"skill_id": skill_id, "status": "REJECTED"}


@app.post("/api/policies/upgrade")
async def upgrade_policy_version(
    req: PolicyUpgradeRequest,
    role: str = Depends(require_roles("MEMORY_ADMIN")),
) -> dict[str, Any]:
    repo = await get_repo()
    eff_dt = datetime.fromisoformat(req.effective_from) if req.effective_from else None
    res = await PrecedentMemoryService(repo).upgrade_policy_and_invalidate_stale(
        req.category,
        req.new_version,
        affected_clause_ids=req.affected_clause_ids,
        effective_from=eff_dt,
        approved_by=req.approved_by,
    )
    await repo.append_audit_log(role, req.approved_by, "POLICY_UPGRADE", "POLICY", req.category, res)
    return res


@app.get("/api/memory/entities")
async def list_entity_memories(
    limit: int = 100,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    rows = await repo.list_entity_memories(limit=limit)
    for r in rows:
        r["effective_risk_score"] = compute_decayed_risk_score(r) if r["is_active"] else 0.0
    return {"memories": rows}


@app.post("/api/memory/entities/{memory_id}/invalidate")
async def invalidate_entity_memory(
    memory_id: str,
    req: MemoryInvalidateRequest,
    role: str = Depends(require_roles("MEMORY_ADMIN", "SPECIALIST")),
) -> dict[str, Any]:
    repo = await get_repo()
    ok = await EntityRiskMemoryService(repo).invalidate_memory(memory_id, req.reason)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Active memory {memory_id} not found")
    await repo.append_audit_log(role, role, "ENTITY_MEMORY_INVALIDATE", "ENTITY_MEMORY", memory_id, {"reason": req.reason})
    return {"memory_id": memory_id, "is_active": False, "reason": req.reason}


@app.post("/api/memory/gc")
async def run_memory_gc_endpoint(
    min_score: float = 0.05,
    min_age_days: int | None = None,
    spill_max_age_hours: int = 24,
    role: str = Depends(require_roles("MEMORY_ADMIN")),
) -> dict[str, Any]:
    repo = await get_repo()
    age_days = min_age_days if min_age_days is not None else settings.entity_memory_retention_days
    res = await run_memory_gc_job(
        repo=repo,
        min_score=min_score,
        min_age_days=age_days,
        spill_max_age_hours=spill_max_age_hours,
    )
    await repo.append_audit_log(role, role, "MEMORY_GC", "MEMORY", "gc_run", res)
    return res


@app.post("/api/memory/rtbf/{buyer_id}")
async def erase_buyer_rtbf_endpoint(
    buyer_id: str,
    req: MemoryRTBFRequest,
    role: str = Depends(require_roles("MEMORY_ADMIN")),
) -> dict[str, Any]:
    """GDPR / PIPL Right-to-be-Forgotten erasure with explicit statutory financial-ledger retention boundary."""
    repo = await get_repo()
    res = await EntityRiskMemoryService(repo).erase_buyer_data_rtbf(buyer_id, req.reason)
    res["retention_boundaries"] = {
        "entity_memory_retention_days": settings.entity_memory_retention_days,
        "retained_for_statutory_compliance": [
            f"settlement_ledger ({settings.ledger_retention_days}d statutory financial/tax retention)",
            "audit_logs (immutable compliance record without raw PII)",
        ],
    }
    await repo.append_audit_log(role, role, "RTBF_ERASURE", "BUYER", buyer_id, res)
    return res


@app.get("/api/memory/sessions/{session_id}")
async def get_frontdoor_session_endpoint(
    session_id: str,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    sess = await repo.get_frontdoor_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    return sess


@app.get("/api/audit/logs")
async def list_audit_logs_endpoint(
    limit: int = 100,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    return {"audit_logs": await repo.list_audit_logs(limit=limit)}


@app.get("/api/settlements")
async def list_settlements(
    dispute_id: str | None = None,
    _role: str = Depends(require_roles(*_OPS_ROLES)),
) -> dict[str, Any]:
    repo = await get_repo()
    return {"settlements": await repo.list_settlements(dispute_id=dispute_id)}


# ---- Knowledge Base & Evaluation Endpoints ----
@app.get("/api/kb/stats")
async def get_kb_stats(_role: str = Depends(require_roles(*_ALL_AUTH_ROLES))) -> dict[str, Any]:
    repo = await get_repo()
    return await repo.get_policy_kb_stats()


@app.post("/api/eval/run")
async def run_benchmark_endpoint(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    from eval.run_eval import run_full_benchmark

    return await run_full_benchmark()


@app.get("/api/eval/latest")
async def get_latest_benchmark(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    report_path = Path("eval/reports/latest_benchmark.json")
    if not report_path.exists():
        return {"available": False, "report": None}
    return {"available": True, "report": json.loads(report_path.read_text(encoding="utf-8"))}


@app.post("/api/eval/rag/run")
async def run_rag_benchmark_endpoint(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    from eval.rag_eval import run_rag_ablation_benchmark

    return await run_rag_ablation_benchmark()


@app.get("/api/eval/rag/latest")
async def get_latest_rag_benchmark(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    report_path = Path("eval/reports/latest_rag_benchmark.json")
    if not report_path.exists():
        return {"available": False, "report": None}
    return {"available": True, "report": json.loads(report_path.read_text(encoding="utf-8"))}


@app.post("/api/eval/router/run")
async def run_router_benchmark_endpoint(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    from eval.router_eval import run_router_benchmark

    return await run_router_benchmark()


@app.get("/api/eval/router/latest")
async def get_latest_router_benchmark(_role: str = Depends(require_roles(*_OPS_ROLES))) -> dict[str, Any]:
    report_path = Path("eval/reports/latest_router_benchmark.json")
    if not report_path.exists():
        return {"available": False, "report": None}
    return {"available": True, "report": json.loads(report_path.read_text(encoding="utf-8"))}
