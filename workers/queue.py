from __future__ import annotations

from typing import Any

from engine.config import settings
from infra.db import ArbitrationRepository


async def enqueue_consolidation_job(
    final_instance: dict[str, Any],
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    """
    Dispatch post-settlement memory consolidation:
    - 'arq': pushes async job into Redis for ARQ worker (zero online latency impact).
    - 'inprocess': executes consolidation directly for zero-Docker local mode.
    """
    payload = {"final_instance": final_instance}
    if settings.queue_backend == "arq":
        from arq import create_pool
        from arq.connections import RedisSettings

        pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        try:
            job = await pool.enqueue_job("consolidate_closed_dispute", payload)
            return {"dispatched": "arq", "job_id": job.job_id if job else None}
        finally:
            await pool.aclose()

    from workers.consolidation_worker import consolidate_closed_dispute

    result = await consolidate_closed_dispute({}, payload, repo=repo)
    return {"dispatched": "inprocess", "result": result}
