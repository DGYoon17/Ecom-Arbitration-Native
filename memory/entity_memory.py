from __future__ import annotations

import hashlib
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from infra.db import ArbitrationRepository

# Differentiated decay rates (lambda per day):
# Normal returns decay quickly (~14d half-life); confirmed fraud decays very slowly (~346d half-life).
RISK_DECAY_LAMBDA: dict[str, float] = {
    "IMAGE_FRAUD": 0.002,
    "EMPTY_PARCEL": 0.002,
    "SERIAL_REFUNDER": 0.005,
    "INJECTION_ATTEMPT": 0.003,
    "BAD_MERCHANT": 0.008,
    "NORMAL_RETURN": 0.05,
}

RISK_BASE_SALIENCE: dict[str, float] = {
    "IMAGE_FRAUD": 2.5,
    "EMPTY_PARCEL": 2.5,
    "SERIAL_REFUNDER": 2.0,
    "INJECTION_ATTEMPT": 2.2,
    "BAD_MERCHANT": 1.6,
    "NORMAL_RETURN": 0.5,
}


def normalize_address(raw_addr: str) -> str:
    """Normalize Chinese street/building variations (栋/幢/号楼, 室/房, punctuation) so fraud edits collapse."""
    s = (raw_addr or "").strip().lower()
    s = re.sub(r"[\s\-_,，。.;；#()（）]+", "", s)
    s = re.sub(r"(号楼|幢|座)", "栋", s)
    s = re.sub(r"(房间|房)$", "室", s)
    return s


def hash_normalized_address(raw_addr: str) -> str:
    return hashlib.sha256(normalize_address(raw_addr).encode("utf-8")).hexdigest()[:16]


def _parse_iso_dt(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(raw))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def compute_decayed_risk_score(mem: dict[str, Any], now: datetime | None = None) -> float:
    """
    Per-Event Exponential Time Decay:
    Instead of resetting old occurrences to valid_from=now, decays each historical occurrence
    independently from its own timestamp:
      EffectiveRisk = salience * sum_i(weight_i * exp(-lambda * age_days_i))
    where newest event has weight 1.0 and each additional historical event contributes 0.35.
    """
    now = now or datetime.now(timezone.utc)
    salience = float(mem.get("salience", 1.0))
    lam = float(mem.get("decay_lambda", 0.05))

    raw_timestamps = mem.get("event_timestamps") or []
    parsed_dts = [dt for dt in (_parse_iso_dt(ts) for ts in raw_timestamps) if dt is not None]

    if parsed_dts:
        parsed_dts.sort(reverse=True)
        weighted_decay = 0.0
        for idx, dt in enumerate(parsed_dts):
            age_days = max((now - dt).total_seconds() / 86400.0, 0.0)
            weight = 1.0 if idx == 0 else 0.35
            weighted_decay += weight * math.exp(-lam * age_days)
        return round(salience * weighted_decay, 4)

    # Legacy fallback when event_timestamps is absent
    vf = _parse_iso_dt(mem.get("valid_from"))
    age_days = max((now - vf).total_seconds() / 86400.0, 0.0) if vf else 0.0
    occ = max(int(mem.get("occurrence_count", 1)), 1)
    freq_boost = 1.0 + 0.35 * (occ - 1)
    return round(salience * freq_boost * math.exp(-lam * age_days), 4)


class EntityRiskMemoryService:
    """
    Cross-order Entity Risk Memory (V3 Production Hardened):
    - Append-only bi-temporal version chain (supersedes_id + valid_to audit trail).
    - Strict dispute-level idempotency (source_dispute_ids prevents at-least-once double counting).
    - Per-event exponential time decay + bounded summary (eliminates summary bloat & zombie embeddings).
    - Sliding-window + return-rate dual gate for NORMAL_RETURN -> SERIAL_REFUNDER escalation.
    - SQL-pushed 2-Hop Fraud Ring Graph with Super-Node (Campus/Parcel Hub) degree pruning.
    - Memory GC archival & GDPR/PIPL RTBF erasure.
    """

    SERIAL_ESCALATION_WINDOW_DAYS = 30
    SERIAL_ESCALATION_MIN_RETURNS = 3
    SERIAL_ESCALATION_MIN_RETURN_RATE = 0.40

    def __init__(self, repo: ArbitrationRepository) -> None:
        self.repo = repo

    async def query_profile(
        self,
        buyer_id: str,
        merchant_id: str,
        address_hash: str = "",
        phone_hash: str = "",
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        pairs: list[tuple[str, str]] = [("BUYER", buyer_id), ("MERCHANT", merchant_id)]
        if address_hash:
            pairs.append(("ADDRESS_HASH", address_hash))
        if phone_hash:
            pairs.append(("PHONE_HASH", phone_hash))

        rows = await self.repo.query_entity_risk_memories(pairs, include_inactive=include_inactive)
        enriched = []
        for r in rows:
            item = dict(r)
            item["effective_risk_score"] = compute_decayed_risk_score(r) if r["is_active"] else 0.0
            enriched.append(item)
        enriched.sort(key=lambda x: x["effective_risk_score"], reverse=True)
        return enriched

    async def upsert_risk_fact(
        self,
        entity_type: str,
        entity_id: str,
        risk_tag: str,
        fact_summary: str,
        source_dispute_id: str | None = None,
        occurred_at: datetime | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """
        Conflict-aware, idempotent, append-only versioned write:
        - If source_dispute_id was already recorded on the active memory -> NOOP_IDEMPOTENT.
        - Otherwise supersedes existing active memory (closing old version & linking supersedes_id)
          or adds a new record. Zero wasted embedding calls on exact-key risk facts.
        """
        now = occurred_at or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now_iso = now.isoformat()

        existing = await self.repo.query_entity_risk_memories([(entity_type, entity_id)], include_inactive=False)
        matched = next((m for m in existing if m["risk_tag"] == risk_tag), None)
        # If normal return already escalated to SERIAL_REFUNDER, attach subsequent normal returns to it if active
        if matched is None and risk_tag == "NORMAL_RETURN":
            matched = next((m for m in existing if m["risk_tag"] == "SERIAL_REFUNDER"), None)

        if matched is not None:
            prev_disputes = list(matched.get("source_dispute_ids") or [])
            if source_dispute_id and source_dispute_id in prev_disputes:
                return "NOOP_IDEMPOTENT", matched

            prev_ts = list(matched.get("event_timestamps") or [])
            if not prev_ts and matched.get("valid_from"):
                prev_ts = [str(matched["valid_from"])]
            new_ts = (prev_ts + [now_iso])[-20:]  # Bounded window of last 20 event timestamps

            new_disputes = (prev_disputes + ([source_dispute_id] if source_dispute_id else []))[-50:]
            new_occ = int(matched["occurrence_count"]) + 1
            new_tag = matched["risk_tag"]

            # Sliding-window + return-rate dual gate for NORMAL_RETURN -> SERIAL_REFUNDER escalation
            if risk_tag == "NORMAL_RETURN" and new_tag == "NORMAL_RETURN":
                cutoff = now - timedelta(days=self.SERIAL_ESCALATION_WINDOW_DAYS)
                recent_returns = sum(
                    1 for ts in new_ts if (dt := _parse_iso_dt(ts)) is not None and dt >= cutoff
                )
                recent_orders = await self.repo.count_recent_orders_for_entity(
                    entity_type, entity_id, window_days=self.SERIAL_ESCALATION_WINDOW_DAYS
                )
                # When order table has >= 1 order for entity, require return_rate >= 40%;
                # otherwise fall back to sliding-window return count >= 3.
                effective_rate = (recent_returns / max(recent_orders, recent_returns)) if recent_orders > 0 else 1.0
                if (
                    recent_returns >= self.SERIAL_ESCALATION_MIN_RETURNS
                    and effective_rate >= self.SERIAL_ESCALATION_MIN_RETURN_RATE
                ):
                    new_tag = "SERIAL_REFUNDER"

            # Bounded summary (keep concise latest fact + count, never unbounded concatenation)
            compact_summary = f"[累计{new_occ}次 · 最新] {fact_summary[:180]}"
            new_mem_id = f"em_{uuid.uuid4().hex[:12]}"
            updated = {
                "memory_id": new_mem_id,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "fact_summary": compact_summary,
                "risk_tag": new_tag,
                "occurrence_count": new_occ,
                "salience": max(float(matched["salience"]), RISK_BASE_SALIENCE.get(new_tag, 1.0)),
                "decay_lambda": RISK_DECAY_LAMBDA.get(new_tag, 0.05),
                "is_active": True,
                "archived": False,
                "valid_from": now,
                "valid_to": None,
                "supersedes_id": matched["memory_id"],
                "invalidation_note": None,
                "event_timestamps": new_ts,
                "source_dispute_ids": new_disputes,
                "embedding": None,
            }
            saved = await self.repo.supersede_entity_risk_memory(matched["memory_id"], updated)
            return "UPDATE", saved

        mem_id = f"em_{uuid.uuid4().hex[:12]}"
        new_mem = {
            "memory_id": mem_id,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "fact_summary": fact_summary[:200],
            "risk_tag": risk_tag,
            "occurrence_count": 1,
            "salience": RISK_BASE_SALIENCE.get(risk_tag, 1.0),
            "decay_lambda": RISK_DECAY_LAMBDA.get(risk_tag, 0.05),
            "is_active": True,
            "archived": False,
            "valid_from": now,
            "valid_to": None,
            "supersedes_id": None,
            "invalidation_note": None,
            "event_timestamps": [now_iso],
            "source_dispute_ids": [source_dispute_id] if source_dispute_id else [],
            "embedding": None,
        }
        await self.repo.upsert_entity_risk_memory(new_mem)
        return "ADD", new_mem

    async def invalidate_memory(self, memory_id: str, reason: str) -> bool:
        """Soft-invalidate a risk memory upon appeal clearance (preserves audit trail)."""
        return await self.repo.invalidate_entity_memory(memory_id, reason)

    async def archive_decayed_memories(
        self,
        min_score: float = 0.05,
        min_age_days: int = 180,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Memory GC: archive low-score decayed non-severe memories to cold state."""
        now = now or datetime.now(timezone.utc)
        rows = await self.repo.list_entity_memories(limit=500)
        to_archive: list[str] = []
        for m in rows:
            if not m.get("is_active") or m.get("archived"):
                continue
            if m.get("risk_tag") in {"IMAGE_FRAUD", "EMPTY_PARCEL", "INJECTION_ATTEMPT"}:
                continue
            vf = _parse_iso_dt(m.get("valid_from"))
            age_days = max((now - vf).total_seconds() / 86400.0, 0.0) if vf else 0.0
            score = compute_decayed_risk_score(m, now=now)
            if age_days >= min_age_days and score < min_score:
                to_archive.append(m["memory_id"])
        archived_count = await self.repo.archive_entity_memories(
            to_archive, reason=f"GC_DECAYED_ARCHIVED(score<{min_score},age>={min_age_days}d)"
        )
        return {"scanned": len(rows), "archived_count": archived_count, "archived_ids": to_archive}

    async def erase_buyer_data_rtbf(self, buyer_id: str, reason: str) -> dict[str, Any]:
        """GDPR / PIPL Right-to-be-Forgotten erasure for a buyer's memories, fingerprints & sessions."""
        counts = await self.repo.erase_buyer_data_rtbf(buyer_id, reason)
        return {"buyer_id": buyer_id, "reason": reason, **counts}

    async def detect_fraud_ring_2hop(
        self,
        buyer_id: str,
        address_hash: str,
        phone_hash: str,
        window_days: int = 90,
        hub_degree_limit: int = 15,
    ) -> dict[str, Any]:
        """
        SQL-pushed 2-Hop Fraud Ring Graph Traversal (BUYER <-> ADDRESS_HASH <-> PHONE_HASH):
        - Scoped to recent window_days (no full-table scan).
        - Prunes public Super-Node Hub addresses (e.g., university parcel lockers / office lobbies
          whose distinct buyer degree > hub_degree_limit) to prevent mass false-positive contagion.
        """
        graph = await self.repo.query_local_2hop_entity_neighbors(
            buyer_id=buyer_id,
            address_hash=address_hash,
            phone_hash=phone_hash,
            window_days=window_days,
            hub_degree_limit=hub_degree_limit,
        )
        linked_only = graph.get("linked_entities") or []
        pruned_hubs = graph.get("pruned_hubs") or []
        if not linked_only:
            return {
                "ring_detected": False,
                "linked_nodes": 0,
                "pruned_hubs": pruned_hubs,
                "inherited_risks": [],
            }

        linked_mems = await self.repo.query_entity_risk_memories(linked_only, include_inactive=False)
        high_risks = [
            {
                "entity_type": m["entity_type"],
                "entity_id": m["entity_id"],
                "risk_tag": m["risk_tag"],
                "effective_risk_score": compute_decayed_risk_score(m),
                "fact_summary": m["fact_summary"],
            }
            for m in linked_mems
            if m["risk_tag"] in {"SERIAL_REFUNDER", "IMAGE_FRAUD", "EMPTY_PARCEL", "INJECTION_ATTEMPT"}
            and compute_decayed_risk_score(m) >= 1.0
        ]
        return {
            "ring_detected": len(high_risks) > 0,
            "linked_nodes": len(linked_only),
            "pruned_hubs": pruned_hubs,
            "inherited_risks": high_risks[:5],
        }
