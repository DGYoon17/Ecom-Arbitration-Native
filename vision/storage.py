from __future__ import annotations

from pathlib import Path
from typing import Protocol

from engine.config import settings


class StorageBackend(Protocol):
    def save_bytes(self, image_id: str, ext: str, data: bytes) -> Path: ...
    def resolve_path(self, image_id_or_path: str) -> Path | None: ...


class LocalImageStorage:
    """Local volume image store (swappable for MinIO / S3 via StorageBackend)."""

    def __init__(self, base_dir: str | None = None) -> None:
        self.base_dir = Path(base_dir or settings.image_storage_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_bytes(self, image_id: str, ext: str, data: bytes) -> Path:
        clean_ext = ext.lower().lstrip(".") or "png"
        if clean_ext not in {"png", "jpg", "jpeg", "webp"}:
            clean_ext = "png"
        path = self.base_dir / f"{image_id}.{clean_ext}"
        path.write_bytes(data)
        return path

    def resolve_path(self, image_id_or_path: str) -> Path | None:
        p = Path(image_id_or_path)
        if p.exists() and p.is_file():
            return p
        for ext in ("png", "jpg", "jpeg", "webp"):
            cand = self.base_dir / f"{image_id_or_path}.{ext}"
            if cand.exists():
                return cand
        direct = self.base_dir / image_id_or_path
        if direct.exists():
            return direct
        return None


image_storage = LocalImageStorage()
