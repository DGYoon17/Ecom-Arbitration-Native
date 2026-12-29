from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image

from engine.config import settings
from infra.db import ArbitrationRepository


@dataclass
class DuplicateCheckResult:
    is_duplicate: bool
    phash: str
    visual_embedding: list[float]
    best_hamming: int | None = None
    best_cosine: float | None = None
    matched_image_id: str | None = None
    matched_dispute_id: str | None = None
    matched_order_id: str | None = None
    matched_file_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_duplicate": self.is_duplicate,
            "phash": self.phash,
            "best_hamming": self.best_hamming,
            "best_cosine": self.best_cosine,
            "matched_image_id": self.matched_image_id,
            "matched_dispute_id": self.matched_dispute_id,
            "matched_order_id": self.matched_order_id,
            "matched_file_path": self.matched_file_path,
        }


def compute_phash(image_path: Path) -> str:
    with Image.open(image_path) as img:
        return str(imagehash.phash(img.convert("RGB")))


def phash_hamming_distance(h1: str, h2: str) -> int:
    return int(imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2))


def compute_visual_embedding(image_path: Path) -> list[float]:
    """
    Pure-CPU 64-dim zero-mean spatial-color & edge visual fingerprint.
    Zero-mean normalization eliminates false high cosine similarity from shared light backgrounds,
    while remaining robust to slight cropping and JPEG re-compression.
    """
    with Image.open(image_path) as raw:
        rgb = raw.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

        # 4x4 spatial RGB grid centered per channel -> 48 dims
        grid = arr.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3))
        grid = grid - grid.mean(axis=(0, 1), keepdims=True)
        grid_flat = grid.reshape(-1)

        # Horizontal & vertical edge-energy 4x2 summary -> 16 dims
        gray = arr.mean(axis=2)
        gx = np.abs(np.diff(gray, axis=1))[:, :63]
        gy = np.abs(np.diff(gray, axis=0))[:63, :]
        edge = (gx[:60, :60] + gy[:60, :60]).reshape(4, 15, 4, 15).mean(axis=(1, 3)).reshape(-1)
        edge = edge - edge.mean()

        feat = np.concatenate([grid_flat, edge * 1.5])
        norm = float(np.linalg.norm(feat))
        if norm > 0:
            feat /= norm
        return [round(float(x), 6) for x in feat[:64]]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


async def check_image_duplicate(
    repo: ArbitrationRepository,
    image_path: Path,
    current_order_id: str,
) -> DuplicateCheckResult:
    """Two-stage image dedup: DB-level ANN vector coarse recall (Top-20) -> exact pHash Hamming refinement."""
    phash = compute_phash(image_path)
    emb = compute_visual_embedding(image_path)
    others = await repo.search_similar_image_fingerprints(
        exclude_order_id=current_order_id,
        query_embedding=emb,
        top_k=20,
    )

    best_match: dict[str, Any] | None = None
    best_hamming: int | None = None
    best_cosine: float | None = None

    for item in others:
        ham = phash_hamming_distance(phash, item["phash"])
        cos = cosine_similarity(emb, item["visual_embedding"])
        hit = (ham <= settings.phash_hamming_threshold) or (
            cos >= settings.clip_similarity_threshold and ham <= 14
        )
        if hit:
            if best_match is None or ham < (best_hamming or 999) or cos > (best_cosine or -1.0):
                best_match = item
                best_hamming = ham
                best_cosine = round(cos, 4)

    if best_match is not None:
        return DuplicateCheckResult(
            is_duplicate=True,
            phash=phash,
            visual_embedding=emb,
            best_hamming=best_hamming,
            best_cosine=best_cosine,
            matched_image_id=best_match["image_id"],
            matched_dispute_id=best_match["dispute_id"],
            matched_order_id=best_match["order_id"],
            matched_file_path=best_match["file_path"],
        )

    return DuplicateCheckResult(
        is_duplicate=False,
        phash=phash,
        visual_embedding=emb,
    )
