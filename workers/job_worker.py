from __future__ import annotations

import asyncio
import uuid
from typing import Any

from domain.schemas import DisputeStartRequest
from engine.config import settings
from engine.metrics import metrics_registry
from engine.progress_bus import progress_bus
from infra.db import ArbitrationRepository, get_repo


async def process_async_job(
    ctx: dict[str, Any] | None,
    job_id: str,
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    """
    Durable Async Job Executor with persisted state transitions & retry protection:
    QUEUED -> RUNNING -> SUCCEEDED | RETRYING -> DEAD_LETTER
    """
    repo = repo or await get_repo()
    job = await repo.get_async_job(job_id)
    if not job:
        return {"found": False, "job_id": job_id}
    if job["status"] == "SUCCEEDED":
        return job

    from domain.orchestrator import ArbitrationOrchestrator

    attempts = int(job["attempts"])
    max_retries = int(job["max_retries"])

    while attempts < max_retries:
        attempts += 1
        await repo.update_async_job(job_id, status="RUNNING", attempts=attempts)
        try:
            if job["job_type"] == "START_DISPUTE":
                req = DisputeStartRequest(**job["payload"])
                orch = ArbitrationOrchestrator(repo)
                inst = await orch.start_dispute(req)
                res_summary = {
                    "dispute_id": inst["dispute_id"],
                    "status": inst["status"],
                    "version": inst["version"],
                }
                updated = await repo.update_async_job(
                    job_id, status="SUCCEEDED", attempts=attempts, result=res_summary
                )
                metrics_registry.inc("async_jobs_total", labels={"status": "SUCCEEDED"})
                return updated or job
            raise ValueError(f"Unsupported job_type: {job['job_type']}")
        except Exception as exc:
            err_msg = f"attempt {attempts}/{max_retries}: {exc}"
            if attempts < max_retries:
                await repo.update_async_job(job_id, status="RETRYING", attempts=attempts, last_error=err_msg)
                metrics_registry.inc("async_jobs_total", labels={"status": "RETRYING"})
                await asyncio.sleep(0.05)
            else:
                updated = await repo.update_async_job(
                    job_id, status="DEAD_LETTER", attempts=attempts, last_error=err_msg
                )
                metrics_registry.inc("async_jobs_total", labels={"status": "DEAD_LETTER"})
                progress_bus.publish(job["aggregate_id"], "ERROR", err_msg, done=True)
                return updated or job

    return await repo.get_async_job(job_id) or job


async def enqueue_start_dispute_job(
    repo: ArbitrationRepository,
    req: DisputeStartRequest,
    max_retries: int = 3,
    execute_immediately_inprocess: bool = True,
) -> dict[str, Any]:
    """
    Replaces bare asyncio.create_task():
    1. Persists the job atomically in async_jobs BEFORE dispatch (survives crash/restart).
    2. In 'arq' mode: enqueues job_id to Redis ARQ worker pool.
    3. In 'inprocess' mode: executes via tracked durable worker with persisted status & retries.
    """
    dispute_id = req.dispute_id or f"DSP-{uuid.uuid4().hex[:8].upper()}"
    bound_req = req.model_copy(update={"dispute_id": dispute_id})
    job_id = f"job_{uuid.uuid4().hex[:12]}"

    job = await repo.create_async_job(
        job_id=job_id,
        job_type="START_DISPUTE",
        aggregate_id=dispute_id,
        payload=bound_req.model_dump(),
        max_retries=max_retries,
    )
    metrics_registry.inc("async_jobs_total", labels={"status": "QUEUED"})

    if settings.queue_backend == "arq":
        from arq import create_pool
        from arq.connections import RedisSettings

        pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        try:
            await pool.enqueue_job("process_async_job", job_id)
        finally:
            await pool.aclose()
        return job

    if execute_immediately_inprocess:
        return await process_async_job({}, job_id, repo=repo)
    return job
