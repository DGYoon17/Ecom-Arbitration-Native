from __future__ import annotations

import hmac
from typing import Callable

from fastapi import Header, HTTPException

from engine.config import settings

VALID_ROLES = {"BUYER", "MERCHANT", "SPECIALIST", "MEMORY_ADMIN", "SYSTEM"}


def require_roles(*allowed_roles: str) -> Callable[..., str]:
    """
    Shared-Secret Header RBAC Dependency (NOT JWT — explicit X-API-Secret + X-Role verification):
    - Enforced by default (settings.rbac_enforced=True).
    - Strictly compares X-API-Secret via constant-time hmac.compare_digest and validates X-Role.
    - When settings.rbac_enforced=False (explicit local dev override only): still rejects
      forbidden X-Role headers if supplied.
    """
    allowed_set = set(allowed_roles)

    async def _dependency(
        x_role: str | None = Header(default=None, alias="X-Role"),
        x_api_secret: str | None = Header(default=None, alias="X-API-Secret"),
    ) -> str:
        role = (x_role or "").upper().strip()
        if not settings.rbac_enforced:
            if role and role not in allowed_set and role != "SYSTEM":
                raise HTTPException(
                    status_code=403,
                    detail=f"角色 {role} 无权访问此接口（需要 {sorted(allowed_set)}）",
                )
            return role or next(iter(allowed_set), "SYSTEM")

        if not settings.rbac_api_secret or not x_api_secret or not hmac.compare_digest(
            x_api_secret, settings.rbac_api_secret
        ):
            raise HTTPException(status_code=401, detail="缺少或无效的 RBAC 鉴权凭证 (X-API-Secret)")
        if role not in allowed_set and role != "SYSTEM":
            raise HTTPException(
                status_code=403,
                detail=f"角色 {role or 'ANONYMOUS'} 越权访问，允许角色：{sorted(allowed_set)}",
            )
        return role

    return _dependency
