from __future__ import annotations

import os
from typing import Any

import httpx

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def _auth_headers() -> dict[str, str]:
    headers: dict[str, str] = {"X-Role": os.getenv("CONSOLE_ROLE", "SYSTEM")}
    secret = os.getenv("RBAC_API_SECRET", "")
    if secret:
        headers["X-API-Secret"] = secret
    return headers


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE_URL, headers=_auth_headers(), timeout=60.0)


def api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    with _client() as c:
        r = c.get(path, params=params)
        r.raise_for_status()
        return r.json()


def api_post(path: str, json_body: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    with _client() as c:
        r = c.post(path, json=json_body, params=params)
        r.raise_for_status()
        return r.json()


def api_upload_image(filename: str, data: bytes) -> dict[str, Any]:
    with _client() as c:
        r = c.post("/api/images/upload", files={"file": (filename, data, "image/png")})
        r.raise_for_status()
        return r.json()
