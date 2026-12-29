from __future__ import annotations

import asyncio
import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from infra.db import OptimisticLockError


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_iso(dt: datetime | str | None) -> str | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _bm25_score(query_tokens: list[str], doc_tokens: list[str], avg_dl: float, df_map: dict[str, int], total_docs: int) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    k1 = 1.5
    b = 0.75
    dl = len(doc_tokens)
    tf_map: dict[str, int] = {}
    for t in doc_tokens:
        tf_map[t] = tf_map.get(t, 0) + 1
    score = 0.0
    for qt in set(query_tokens):
        tf = tf_map.get(qt, 0)
        if tf == 0:
            continue
        df = df_map.get(qt, 0)
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
        score += idf * (tf * (k1 + 1.0)) / max(denom, 1e-6)
    return score


def _rrf_rank(
    rows: list[dict[str, Any]],
    tokenized_query: str,
    query_embedding: list[float],
    text_field: str,
    top_k: int,
    retrieval_mode: str = "hybrid",
) -> list[dict[str, Any]]:
    if not rows:
        return []
    q_tokens = [t for t in tokenized_query.split() if t.strip()]
    docs_tokens = [[t for t in str(r.get(text_field, "")).split() if t.strip()] for r in rows]
    avg_dl = sum(len(dt) for dt in docs_tokens) / max(len(docs_tokens), 1)
    df_map: dict[str, int] = {}
    for dt in docs_tokens:
        for tok in set(dt):
            df_map[tok] = df_map.get(tok, 0) + 1

    bm25_scores = [
        _bm25_score(q_tokens, dt, avg_dl, df_map, len(rows))
        for dt in docs_tokens
    ]
    vec_scores = [
        _cosine_similarity(query_embedding, json.loads(r["embedding_json"]))
        for r in rows
    ]

    bm25_order = sorted(range(len(rows)), key=lambda i: bm25_scores[i], reverse=True)
    vec_order = sorted(range(len(rows)), key=lambda i: vec_scores[i], reverse=True)
    bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
    vec_ranks = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

    scored: list[tuple[float, int]] = []
    for idx in range(len(rows)):
        if retrieval_mode == "vector":
            score = vec_scores[idx]
        elif retrieval_mode == "bm25":
            score = bm25_scores[idx]
        else:
            score = (1.0 / (60.0 + bm25_ranks[idx])) + (1.0 / (60.0 + vec_ranks[idx]))
            if bm25_scores[idx] > 0:
                score += 0.004 * min(bm25_scores[idx], 6.0)
        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, idx in scored[:top_k]:
        item = dict(rows[idx])
        item.pop("embedding_json", None)
        item["rrf_score"] = round(score, 6)
        item["bm25_score"] = round(bm25_scores[idx], 4)
        item["vector_score"] = round(vec_scores[idx], 4)
        results.append(item)
    return results


SQLITE_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS orders (
    order_id          TEXT PRIMARY KEY,
    buyer_id          TEXT NOT NULL,
    buyer_phone_hash  TEXT NOT NULL,
    address_hash      TEXT NOT NULL,
    merchant_id       TEXT NOT NULL,
    category          TEXT NOT NULL,
    paid_amount       TEXT NOT NULL,
    shipping_fee      TEXT DEFAULT '0.00',
    has_return_insur  INTEGER DEFAULT 0,
    product_snapshot  TEXT NOT NULL,
    delivered_at      TEXT
);

CREATE TABLE IF NOT EXISTS logistics_records (
    waybill_no        TEXT PRIMARY KEY,
    order_id          TEXT NOT NULL,
    direction         TEXT NOT NULL,
    weight_grams      INTEGER NOT NULL,
    tracking_events   TEXT NOT NULL DEFAULT '[]',
    signed_at         TEXT
);

CREATE TABLE IF NOT EXISTS im_messages (
    message_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id          TEXT NOT NULL,
    sender_role       TEXT NOT NULL,
    content           TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_chunks (
    clause_id         TEXT PRIMARY KEY,
    category          TEXT NOT NULL,
    doc_type          TEXT NOT NULL DEFAULT 'policy',
    policy_version    TEXT NOT NULL,
    parent_id         TEXT NOT NULL DEFAULT '',
    parent_title      TEXT NOT NULL DEFAULT '',
    parent_context    TEXT NOT NULL DEFAULT '',
    source_file       TEXT NOT NULL DEFAULT '',
    title             TEXT NOT NULL,
    content           TEXT NOT NULL,
    tokenized_content TEXT NOT NULL,
    embedding_json    TEXT NOT NULL,
    is_active         INTEGER DEFAULT 1,
    effective_from    TEXT,
    effective_to      TEXT,
    approved_by       TEXT NOT NULL DEFAULT 'POLICY_SEED_ADMIN',
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_image_fingerprints (
    image_id               TEXT PRIMARY KEY,
    dispute_id             TEXT NOT NULL,
    order_id               TEXT NOT NULL,
    buyer_id               TEXT NOT NULL,
    file_path              TEXT NOT NULL,
    phash                  TEXT NOT NULL,
    visual_embedding_json  TEXT NOT NULL,
    metadata_json          TEXT NOT NULL DEFAULT '{}',
    created_at             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_risk_memories (
    memory_id               TEXT PRIMARY KEY,
    entity_type             TEXT NOT NULL,
    entity_id               TEXT NOT NULL,
    fact_summary            TEXT NOT NULL,
    risk_tag                TEXT NOT NULL,
    occurrence_count        INTEGER NOT NULL DEFAULT 1,
    salience                REAL NOT NULL DEFAULT 1.0,
    decay_lambda            REAL NOT NULL DEFAULT 0.05,
    is_active               INTEGER NOT NULL DEFAULT 1,
    archived                INTEGER NOT NULL DEFAULT 0,
    valid_from              TEXT NOT NULL,
    valid_to                TEXT,
    supersedes_id           TEXT,
    invalidation_note       TEXT,
    event_timestamps_json   TEXT NOT NULL DEFAULT '[]',
    source_dispute_ids_json TEXT NOT NULL DEFAULT '[]',
    embedding_json          TEXT
);

CREATE TABLE IF NOT EXISTS precedent_skills (
    skill_id                TEXT PRIMARY KEY,
    category                TEXT NOT NULL,
    dispute_type            TEXT NOT NULL,
    trigger_condition       TEXT NOT NULL,
    ruling_guideline        TEXT NOT NULL,
    tokenized_text          TEXT NOT NULL,
    source_policy_ver       TEXT NOT NULL,
    source_dispute_id       TEXT,
    source_clause_ids_json  TEXT NOT NULL DEFAULT '[]',
    support_count           INTEGER NOT NULL DEFAULT 1,
    hit_count               INTEGER NOT NULL DEFAULT 0,
    accepted_count          INTEGER NOT NULL DEFAULT 0,
    overridden_count        INTEGER NOT NULL DEFAULT 0,
    conflict_with_skill_id  TEXT,
    status                  TEXT NOT NULL DEFAULT 'CANDIDATE',
    embedding_json          TEXT NOT NULL,
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frontdoor_sessions (
    session_id         TEXT PRIMARY KEY,
    buyer_id           TEXT,
    pending_intent     TEXT,
    pending_message    TEXT,
    collected_slots    TEXT NOT NULL DEFAULT '{}',
    turn_history       TEXT NOT NULL DEFAULT '[]',
    expires_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_buyer ON orders (buyer_id);
CREATE INDEX IF NOT EXISTS idx_orders_address ON orders (address_hash);
CREATE INDEX IF NOT EXISTS idx_orders_phone ON orders (buyer_phone_hash);
CREATE INDEX IF NOT EXISTS idx_orders_merchant ON orders (merchant_id);

CREATE TABLE IF NOT EXISTS settlement_ledger (
    idempotency_key       TEXT PRIMARY KEY,
    dispute_id            TEXT NOT NULL,
    order_id              TEXT NOT NULL,
    action_type           TEXT NOT NULL,
    amount                TEXT NOT NULL,
    shipping_payer        TEXT DEFAULT 'NONE',
    approved_by           TEXT NOT NULL,
    approval_sig          TEXT,
    external_payment_id   TEXT,
    reconciliation_status TEXT NOT NULL DEFAULT 'PENDING_CALLBACK',
    reconciled_at         TEXT,
    created_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS async_jobs (
    job_id            TEXT PRIMARY KEY,
    job_type          TEXT NOT NULL,
    aggregate_id      TEXT NOT NULL,
    payload_json      TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'QUEUED',
    attempts          INTEGER NOT NULL DEFAULT 0,
    max_retries       INTEGER NOT NULL DEFAULT 3,
    result_json       TEXT,
    last_error        TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id          TEXT PRIMARY KEY,
    actor_role        TEXT NOT NULL,
    actor_id          TEXT NOT NULL,
    action            TEXT NOT NULL,
    resource_type     TEXT NOT NULL,
    resource_id       TEXT NOT NULL,
    detail_json       TEXT NOT NULL DEFAULT '{}',
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_instances (
    dispute_id        TEXT PRIMARY KEY,
    order_id          TEXT NOT NULL,
    status            TEXT NOT NULL,
    state_json        TEXT NOT NULL,
    version           INTEGER NOT NULL DEFAULT 1,
    wait_deadline     TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_events (
    event_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    dispute_id        TEXT NOT NULL,
    seq_no            INTEGER NOT NULL,
    from_status       TEXT NOT NULL,
    to_status         TEXT NOT NULL,
    event_type        TEXT NOT NULL,
    payload_diff      TEXT NOT NULL,
    actor             TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    UNIQUE (dispute_id, seq_no)
);

CREATE TABLE IF NOT EXISTS outbox_events (
    outbox_id         TEXT PRIMARY KEY,
    aggregate_id      TEXT NOT NULL,
    topic             TEXT NOT NULL,
    payload_json      TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'PENDING',
    retry_count       INTEGER NOT NULL DEFAULT 0,
    last_error        TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
"""


class SQLiteArbitrationStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            self._conn = await aiosqlite.connect(self.db_path)
            self._conn.row_factory = aiosqlite.Row
        return self._conn

    async def init_schema(self) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.executescript(SQLITE_SCHEMA)
            # Safe idempotent column migration for existing local SQLite databases
            migrations = [
                ("entity_risk_memories", "archived", "INTEGER NOT NULL DEFAULT 0"),
                ("entity_risk_memories", "event_timestamps_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("entity_risk_memories", "source_dispute_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("precedent_skills", "source_clause_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("precedent_skills", "support_count", "INTEGER NOT NULL DEFAULT 1"),
                ("precedent_skills", "hit_count", "INTEGER NOT NULL DEFAULT 0"),
                ("precedent_skills", "accepted_count", "INTEGER NOT NULL DEFAULT 0"),
                ("precedent_skills", "overridden_count", "INTEGER NOT NULL DEFAULT 0"),
                ("precedent_skills", "conflict_with_skill_id", "TEXT"),
                ("policy_chunks", "effective_from", "TEXT"),
                ("policy_chunks", "effective_to", "TEXT"),
                ("policy_chunks", "approved_by", "TEXT NOT NULL DEFAULT 'POLICY_SEED_ADMIN'"),
                ("settlement_ledger", "external_payment_id", "TEXT"),
                ("settlement_ledger", "reconciliation_status", "TEXT NOT NULL DEFAULT 'PENDING_CALLBACK'"),
                ("settlement_ledger", "reconciled_at", "TEXT"),
            ]
            for table, col, ddl in migrations:
                async with conn.execute(f"PRAGMA table_info({table})") as cur:
                    existing_cols = {r["name"] for r in await cur.fetchall()}
                if col not in existing_cols:
                    await conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
            await conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    # ---- Orders ----
    async def upsert_order(self, order: dict[str, Any]) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO orders (
                    order_id, buyer_id, buyer_phone_hash, address_hash, merchant_id,
                    category, paid_amount, shipping_fee, has_return_insur, product_snapshot, delivered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    buyer_id=excluded.buyer_id,
                    buyer_phone_hash=excluded.buyer_phone_hash,
                    address_hash=excluded.address_hash,
                    merchant_id=excluded.merchant_id,
                    category=excluded.category,
                    paid_amount=excluded.paid_amount,
                    shipping_fee=excluded.shipping_fee,
                    has_return_insur=excluded.has_return_insur,
                    product_snapshot=excluded.product_snapshot,
                    delivered_at=excluded.delivered_at
                """,
                (
                    order["order_id"],
                    order["buyer_id"],
                    order["buyer_phone_hash"],
                    order["address_hash"],
                    order["merchant_id"],
                    order["category"],
                    str(order["paid_amount"]),
                    str(order.get("shipping_fee", "0.00")),
                    1 if order.get("has_return_insur", False) else 0,
                    json.dumps(order["product_snapshot"], ensure_ascii=False),
                    _to_iso(order.get("delivered_at")),
                ),
            )
            await conn.commit()

    def _row_to_order(self, row: aiosqlite.Row) -> dict[str, Any]:
        return {
            "order_id": row["order_id"],
            "buyer_id": row["buyer_id"],
            "buyer_phone_hash": row["buyer_phone_hash"],
            "address_hash": row["address_hash"],
            "merchant_id": row["merchant_id"],
            "category": row["category"],
            "paid_amount": Decimal(row["paid_amount"]),
            "shipping_fee": Decimal(row["shipping_fee"]),
            "has_return_insur": bool(row["has_return_insur"]),
            "product_snapshot": json.loads(row["product_snapshot"]),
            "delivered_at": row["delivered_at"],
        }

    async def get_order(self, order_id: str) -> dict[str, Any] | None:
        conn = await self._get_conn()
        async with conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)) as cur:
            row = await cur.fetchone()
            return self._row_to_order(row) if row else None

    async def list_orders(self) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute("SELECT * FROM orders ORDER BY order_id") as cur:
            rows = await cur.fetchall()
            return [self._row_to_order(r) for r in rows]

    # ---- Logistics ----
    async def upsert_logistics(self, record: dict[str, Any]) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO logistics_records (waybill_no, order_id, direction, weight_grams, tracking_events, signed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(waybill_no) DO UPDATE SET
                    order_id=excluded.order_id,
                    direction=excluded.direction,
                    weight_grams=excluded.weight_grams,
                    tracking_events=excluded.tracking_events,
                    signed_at=excluded.signed_at
                """,
                (
                    record["waybill_no"],
                    record["order_id"],
                    record["direction"],
                    int(record["weight_grams"]),
                    json.dumps(record.get("tracking_events", []), ensure_ascii=False),
                    _to_iso(record.get("signed_at")),
                ),
            )
            await conn.commit()

    async def get_logistics_by_order(self, order_id: str) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM logistics_records WHERE order_id = ? ORDER BY direction",
            (order_id,),
        ) as cur:
            rows = await cur.fetchall()
            return [
                {
                    "waybill_no": r["waybill_no"],
                    "order_id": r["order_id"],
                    "direction": r["direction"],
                    "weight_grams": r["weight_grams"],
                    "tracking_events": json.loads(r["tracking_events"]),
                    "signed_at": r["signed_at"],
                }
                for r in rows
            ]

    # ---- IM Messages ----
    async def clear_im_messages(self, order_id: str) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute("DELETE FROM im_messages WHERE order_id = ?", (order_id,))
            await conn.commit()

    async def insert_im_message(
        self, order_id: str, sender_role: str, content: str, created_at: datetime | None = None
    ) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute(
                "INSERT INTO im_messages (order_id, sender_role, content, created_at) VALUES (?, ?, ?, ?)",
                (order_id, sender_role, content, _to_iso(created_at) or _now_iso()),
            )
            await conn.commit()

    async def get_im_messages(self, order_id: str, keyword: str | None = None) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        if keyword:
            sql = "SELECT * FROM im_messages WHERE order_id = ? AND content LIKE ? ORDER BY created_at"
            params: tuple[Any, ...] = (order_id, f"%{keyword}%")
        else:
            sql = "SELECT * FROM im_messages WHERE order_id = ? ORDER BY created_at"
            params = (order_id,)
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    # ---- Policies & Knowledge Base (Hybrid RAG) ----
    async def upsert_policy_chunk(self, chunk: dict[str, Any]) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO policy_chunks (
                    clause_id, category, doc_type, policy_version,
                    parent_id, parent_title, parent_context, source_file,
                    title, content, tokenized_content, embedding_json, is_active, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clause_id) DO UPDATE SET
                    category=excluded.category,
                    doc_type=excluded.doc_type,
                    policy_version=excluded.policy_version,
                    parent_id=excluded.parent_id,
                    parent_title=excluded.parent_title,
                    parent_context=excluded.parent_context,
                    source_file=excluded.source_file,
                    title=excluded.title,
                    content=excluded.content,
                    tokenized_content=excluded.tokenized_content,
                    embedding_json=excluded.embedding_json,
                    is_active=excluded.is_active,
                    updated_at=excluded.updated_at
                """,
                (
                    chunk["clause_id"],
                    chunk["category"],
                    chunk.get("doc_type", "policy"),
                    chunk["policy_version"],
                    chunk.get("parent_id", ""),
                    chunk.get("parent_title", ""),
                    chunk.get("parent_context", ""),
                    chunk.get("source_file", ""),
                    chunk["title"],
                    chunk["content"],
                    chunk["tokenized_content"],
                    json.dumps(chunk["embedding"]),
                    1 if chunk.get("is_active", True) else 0,
                    _now_iso(),
                ),
            )
            await conn.commit()

    async def search_policies_hybrid(
        self,
        category: str | None,
        tokenized_query: str,
        query_embedding: list[float],
        top_k: int = 4,
        retrieval_mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        if category:
            sql = """
                SELECT clause_id, category, doc_type, policy_version,
                       parent_id, parent_title, parent_context, source_file,
                       title, content, tokenized_content, embedding_json
                FROM policy_chunks
                WHERE is_active = 1 AND category IN (?, 'general')
            """
            params: tuple[Any, ...] = (category,)
        else:
            sql = """
                SELECT clause_id, category, doc_type, policy_version,
                       parent_id, parent_title, parent_context, source_file,
                       title, content, tokenized_content, embedding_json
                FROM policy_chunks
                WHERE is_active = 1
            """
            params = ()
        async with conn.execute(sql, params) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        return _rrf_rank(rows, tokenized_query, query_embedding, "tokenized_content", top_k, retrieval_mode=retrieval_mode)

    async def get_policy_kb_stats(self) -> dict[str, Any]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT category, doc_type, content, parent_context, source_file FROM policy_chunks WHERE is_active = 1"
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        by_cat: dict[str, int] = {}
        by_type: dict[str, int] = {}
        files: set[str] = set()
        total_chars = 0
        for r in rows:
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
            by_type[r["doc_type"]] = by_type.get(r["doc_type"], 0) + 1
            if r["source_file"]:
                files.add(r["source_file"])
            total_chars += len(r["content"] or "") + len(r["parent_context"] or "")
        return {
            "total_chunks": len(rows),
            "total_source_files": len(files),
            "total_chars": total_chars,
            "estimated_full_kb_tokens": max(total_chars // 2, 1),
            "by_category": by_cat,
            "by_doc_type": by_type,
        }

    async def get_active_policy_version(self, category: str) -> str:
        conn = await self._get_conn()
        async with conn.execute(
            """
            SELECT policy_version FROM policy_chunks
            WHERE category = ? AND is_active = 1
            ORDER BY updated_at DESC LIMIT 1
            """,
            (category,),
        ) as cur:
            row = await cur.fetchone()
            return row["policy_version"] if row else f"{category}_v1.0"

    async def upgrade_policy_version(
        self,
        category: str,
        new_version: str,
        effective_from: datetime | None = None,
        approved_by: str = "POLICY_ADMIN",
    ) -> int:
        conn = await self._get_conn()
        eff_iso = _to_iso(effective_from) or _now_iso()
        async with self._write_lock:
            cur = await conn.execute(
                """
                UPDATE policy_chunks
                SET policy_version = ?, effective_from = ?, approved_by = ?, updated_at = ?
                WHERE category = ? AND is_active = 1
                """,
                (new_version, eff_iso, approved_by, _now_iso(), category),
            )
            await conn.commit()
            return cur.rowcount

    # ---- Image Fingerprints ----
    async def save_image_fingerprint(self, fp: dict[str, Any]) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO evidence_image_fingerprints (
                    image_id, dispute_id, order_id, buyer_id, file_path,
                    phash, visual_embedding_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_id) DO UPDATE SET
                    dispute_id=excluded.dispute_id,
                    order_id=excluded.order_id,
                    buyer_id=excluded.buyer_id,
                    file_path=excluded.file_path,
                    phash=excluded.phash,
                    visual_embedding_json=excluded.visual_embedding_json,
                    metadata_json=excluded.metadata_json
                """,
                (
                    fp["image_id"],
                    fp["dispute_id"],
                    fp["order_id"],
                    fp["buyer_id"],
                    fp["file_path"],
                    fp["phash"],
                    json.dumps(fp["visual_embedding"]),
                    json.dumps(fp.get("metadata", {}), ensure_ascii=False),
                    _to_iso(fp.get("created_at")) or _now_iso(),
                ),
            )
            await conn.commit()

    def _row_to_fp(self, row: aiosqlite.Row) -> dict[str, Any]:
        return {
            "image_id": row["image_id"],
            "dispute_id": row["dispute_id"],
            "order_id": row["order_id"],
            "buyer_id": row["buyer_id"],
            "file_path": row["file_path"],
            "phash": row["phash"],
            "visual_embedding": json.loads(row["visual_embedding_json"]),
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    async def get_image_fingerprint(self, image_id: str) -> dict[str, Any] | None:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM evidence_image_fingerprints WHERE image_id = ?", (image_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_fp(row) if row else None

    async def list_other_image_fingerprints(self, exclude_order_id: str) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM evidence_image_fingerprints WHERE order_id != ? ORDER BY created_at DESC",
            (exclude_order_id,),
        ) as cur:
            return [self._row_to_fp(r) for r in await cur.fetchall()]

    async def search_similar_image_fingerprints(
        self,
        exclude_order_id: str,
        query_embedding: list[float],
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        candidates = await self.list_other_image_fingerprints(exclude_order_id=exclude_order_id)
        scored = [
            (_cosine_similarity(query_embedding, item["visual_embedding"]), item)
            for item in candidates
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        out: list[dict[str, Any]] = []
        for cos, item in scored[:top_k]:
            enriched = dict(item)
            enriched["coarse_cosine"] = round(cos, 4)
            out.append(enriched)
        return out

    # ---- Entity Risk Memory ----
    async def upsert_entity_risk_memory(self, mem: dict[str, Any]) -> dict[str, Any]:
        conn = await self._get_conn()
        vf_iso = _to_iso(mem.get("valid_from")) or _now_iso()
        event_ts = mem.get("event_timestamps") or [vf_iso]
        source_ids = mem.get("source_dispute_ids") or []
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO entity_risk_memories (
                    memory_id, entity_type, entity_id, fact_summary, risk_tag,
                    occurrence_count, salience, decay_lambda, is_active, archived,
                    valid_from, valid_to, supersedes_id, invalidation_note,
                    event_timestamps_json, source_dispute_ids_json, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    fact_summary=excluded.fact_summary,
                    risk_tag=excluded.risk_tag,
                    occurrence_count=excluded.occurrence_count,
                    salience=excluded.salience,
                    decay_lambda=excluded.decay_lambda,
                    is_active=excluded.is_active,
                    archived=excluded.archived,
                    valid_from=excluded.valid_from,
                    valid_to=excluded.valid_to,
                    supersedes_id=excluded.supersedes_id,
                    invalidation_note=excluded.invalidation_note,
                    event_timestamps_json=excluded.event_timestamps_json,
                    source_dispute_ids_json=excluded.source_dispute_ids_json,
                    embedding_json=excluded.embedding_json
                """,
                (
                    mem["memory_id"],
                    mem["entity_type"],
                    mem["entity_id"],
                    mem["fact_summary"],
                    mem["risk_tag"],
                    int(mem.get("occurrence_count", 1)),
                    float(mem.get("salience", 1.0)),
                    float(mem.get("decay_lambda", 0.05)),
                    1 if mem.get("is_active", True) else 0,
                    1 if mem.get("archived", False) else 0,
                    vf_iso,
                    _to_iso(mem.get("valid_to")),
                    mem.get("supersedes_id"),
                    mem.get("invalidation_note"),
                    json.dumps(event_ts, ensure_ascii=False),
                    json.dumps(source_ids, ensure_ascii=False),
                    json.dumps(mem["embedding"]) if mem.get("embedding") is not None else None,
                ),
            )
            await conn.commit()
        return mem

    async def supersede_entity_risk_memory(self, old_memory_id: str, new_mem: dict[str, Any]) -> dict[str, Any]:
        """Atomically close old memory version (is_active=0, valid_to=now) and append new version with supersedes_id."""
        conn = await self._get_conn()
        now = _now_iso()
        vf_iso = _to_iso(new_mem.get("valid_from")) or now
        event_ts = new_mem.get("event_timestamps") or [vf_iso]
        source_ids = new_mem.get("source_dispute_ids") or []
        async with self._write_lock:
            await conn.execute(
                """
                UPDATE entity_risk_memories
                SET is_active = 0, valid_to = ?, invalidation_note = COALESCE(invalidation_note, 'SUPERSEDED')
                WHERE memory_id = ? AND is_active = 1
                """,
                (now, old_memory_id),
            )
            await conn.execute(
                """
                INSERT INTO entity_risk_memories (
                    memory_id, entity_type, entity_id, fact_summary, risk_tag,
                    occurrence_count, salience, decay_lambda, is_active, archived,
                    valid_from, valid_to, supersedes_id, invalidation_note,
                    event_timestamps_json, source_dispute_ids_json, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_mem["memory_id"],
                    new_mem["entity_type"],
                    new_mem["entity_id"],
                    new_mem["fact_summary"],
                    new_mem["risk_tag"],
                    int(new_mem.get("occurrence_count", 1)),
                    float(new_mem.get("salience", 1.0)),
                    float(new_mem.get("decay_lambda", 0.05)),
                    1 if new_mem.get("is_active", True) else 0,
                    1 if new_mem.get("archived", False) else 0,
                    vf_iso,
                    _to_iso(new_mem.get("valid_to")),
                    old_memory_id,
                    new_mem.get("invalidation_note"),
                    json.dumps(event_ts, ensure_ascii=False),
                    json.dumps(source_ids, ensure_ascii=False),
                    json.dumps(new_mem["embedding"]) if new_mem.get("embedding") is not None else None,
                ),
            )
            await conn.commit()
        return {**new_mem, "supersedes_id": old_memory_id}

    def _row_to_entity_mem(self, row: aiosqlite.Row) -> dict[str, Any]:
        keys = set(row.keys())
        raw_ts = row["event_timestamps_json"] if "event_timestamps_json" in keys else "[]"
        raw_ds = row["source_dispute_ids_json"] if "source_dispute_ids_json" in keys else "[]"
        archived = bool(row["archived"]) if "archived" in keys else False
        try:
            event_ts = json.loads(raw_ts) if isinstance(raw_ts, str) else list(raw_ts or [])
        except Exception:
            event_ts = []
        try:
            source_ids = json.loads(raw_ds) if isinstance(raw_ds, str) else list(raw_ds or [])
        except Exception:
            source_ids = []
        return {
            "memory_id": row["memory_id"],
            "entity_type": row["entity_type"],
            "entity_id": row["entity_id"],
            "fact_summary": row["fact_summary"],
            "risk_tag": row["risk_tag"],
            "occurrence_count": row["occurrence_count"],
            "salience": row["salience"],
            "decay_lambda": row["decay_lambda"],
            "is_active": bool(row["is_active"]),
            "archived": archived,
            "valid_from": row["valid_from"],
            "valid_to": row["valid_to"],
            "supersedes_id": row["supersedes_id"],
            "invalidation_note": row["invalidation_note"],
            "event_timestamps": event_ts,
            "source_dispute_ids": source_ids,
        }

    async def query_entity_risk_memories(
        self, entity_pairs: list[tuple[str, str]], include_inactive: bool = False
    ) -> list[dict[str, Any]]:
        if not entity_pairs:
            return []
        conn = await self._get_conn()
        clauses = " OR ".join(["(entity_type = ? AND entity_id = ?)"] * len(entity_pairs))
        params: list[Any] = []
        for et, eid in entity_pairs:
            params.extend([et, eid])
        active_sql = "" if include_inactive else "AND is_active = 1 AND archived = 0"
        sql = f"SELECT * FROM entity_risk_memories WHERE ({clauses}) {active_sql} ORDER BY valid_from DESC"
        async with conn.execute(sql, tuple(params)) as cur:
            return [self._row_to_entity_mem(r) for r in await cur.fetchall()]

    async def invalidate_entity_memory(self, memory_id: str, reason: str) -> bool:
        conn = await self._get_conn()
        async with self._write_lock:
            cur = await conn.execute(
                """
                UPDATE entity_risk_memories
                SET is_active = 0, valid_to = ?, invalidation_note = ?
                WHERE memory_id = ? AND is_active = 1
                """,
                (_now_iso(), reason, memory_id),
            )
            await conn.commit()
            return cur.rowcount > 0

    async def list_entity_memories(self, limit: int = 100) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM entity_risk_memories ORDER BY valid_from DESC LIMIT ?", (limit,)
        ) as cur:
            return [self._row_to_entity_mem(r) for r in await cur.fetchall()]

    async def archive_entity_memories(self, memory_ids: list[str], reason: str) -> int:
        if not memory_ids:
            return 0
        conn = await self._get_conn()
        placeholders = ",".join("?" for _ in memory_ids)
        async with self._write_lock:
            cur = await conn.execute(
                f"""
                UPDATE entity_risk_memories
                SET is_active = 0, archived = 1, valid_to = ?, invalidation_note = ?
                WHERE memory_id IN ({placeholders}) AND archived = 0
                """,
                (_now_iso(), reason, *memory_ids),
            )
            await conn.commit()
            return cur.rowcount

    async def erase_buyer_data_rtbf(self, buyer_id: str, reason: str) -> dict[str, int]:
        """Right-to-be-Forgotten compliance erasure for a buyer's entity memories, image fingerprints & sessions."""
        conn = await self._get_conn()
        async with self._write_lock:
            c1 = await conn.execute(
                "DELETE FROM entity_risk_memories WHERE entity_type = 'BUYER' AND entity_id = ?",
                (buyer_id,),
            )
            c2 = await conn.execute(
                "DELETE FROM evidence_image_fingerprints WHERE buyer_id = ?",
                (buyer_id,),
            )
            c3 = await conn.execute(
                "DELETE FROM frontdoor_sessions WHERE buyer_id = ?",
                (buyer_id,),
            )
            await conn.commit()
            return {
                "erased_entity_memories": c1.rowcount,
                "erased_image_fingerprints": c2.rowcount,
                "erased_sessions": c3.rowcount,
            }

    async def count_recent_orders_for_entity(
        self, entity_type: str, entity_id: str, window_days: int = 30
    ) -> int:
        col_map = {
            "BUYER": "buyer_id",
            "ADDRESS_HASH": "address_hash",
            "PHONE_HASH": "buyer_phone_hash",
            "MERCHANT": "merchant_id",
        }
        col = col_map.get(entity_type)
        if not col:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
        conn = await self._get_conn()
        async with conn.execute(
            f"SELECT COUNT(*) AS cnt FROM orders WHERE {col} = ? AND (delivered_at IS NULL OR delivered_at >= ?)",
            (entity_id, cutoff),
        ) as cur:
            row = await cur.fetchone()
            return int(row["cnt"]) if row else 0

    # ---- Precedent Skills ----
    def _norm_precedent_row(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        raw_cids = out.pop("source_clause_ids_json", "[]")
        try:
            out["source_clause_ids"] = json.loads(raw_cids) if isinstance(raw_cids, str) else list(raw_cids or [])
        except Exception:
            out["source_clause_ids"] = []
        out["support_count"] = int(out.get("support_count") or 1)
        out["hit_count"] = int(out.get("hit_count") or 0)
        out["accepted_count"] = int(out.get("accepted_count") or 0)
        out["overridden_count"] = int(out.get("overridden_count") or 0)
        return out

    async def save_precedent_skill(self, skill: dict[str, Any]) -> dict[str, Any]:
        conn = await self._get_conn()
        now = _now_iso()
        clause_ids = skill.get("source_clause_ids") or []
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO precedent_skills (
                    skill_id, category, dispute_type, trigger_condition, ruling_guideline,
                    tokenized_text, source_policy_ver, source_dispute_id, source_clause_ids_json,
                    support_count, hit_count, accepted_count, overridden_count,
                    conflict_with_skill_id, status, embedding_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET
                    category=excluded.category,
                    dispute_type=excluded.dispute_type,
                    trigger_condition=excluded.trigger_condition,
                    ruling_guideline=excluded.ruling_guideline,
                    tokenized_text=excluded.tokenized_text,
                    source_policy_ver=excluded.source_policy_ver,
                    source_dispute_id=excluded.source_dispute_id,
                    source_clause_ids_json=excluded.source_clause_ids_json,
                    support_count=excluded.support_count,
                    hit_count=excluded.hit_count,
                    accepted_count=excluded.accepted_count,
                    overridden_count=excluded.overridden_count,
                    conflict_with_skill_id=excluded.conflict_with_skill_id,
                    status=excluded.status,
                    embedding_json=excluded.embedding_json,
                    updated_at=excluded.updated_at
                """,
                (
                    skill["skill_id"],
                    skill["category"],
                    skill["dispute_type"],
                    skill["trigger_condition"],
                    skill["ruling_guideline"],
                    skill["tokenized_text"],
                    skill["source_policy_ver"],
                    skill.get("source_dispute_id"),
                    json.dumps(clause_ids, ensure_ascii=False),
                    int(skill.get("support_count", 1)),
                    int(skill.get("hit_count", 0)),
                    int(skill.get("accepted_count", 0)),
                    int(skill.get("overridden_count", 0)),
                    skill.get("conflict_with_skill_id"),
                    skill.get("status", "CANDIDATE"),
                    json.dumps(skill["embedding"]),
                    _to_iso(skill.get("created_at")) or now,
                    now,
                ),
            )
            await conn.commit()
        return {
            **skill,
            "source_clause_ids": clause_ids,
            "support_count": int(skill.get("support_count", 1)),
            "hit_count": int(skill.get("hit_count", 0)),
            "accepted_count": int(skill.get("accepted_count", 0)),
            "overridden_count": int(skill.get("overridden_count", 0)),
        }

    async def search_active_precedents(
        self,
        category: str,
        tokenized_query: str,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute(
            """
            SELECT skill_id, category, dispute_type, trigger_condition, ruling_guideline,
                   tokenized_text, source_policy_ver, source_dispute_id, source_clause_ids_json,
                   support_count, hit_count, accepted_count, overridden_count,
                   conflict_with_skill_id, status, embedding_json
            FROM precedent_skills
            WHERE status = 'ACTIVE' AND category IN (?, 'general')
            """,
            (category,),
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        ranked = _rrf_rank(rows, tokenized_query, query_embedding, "tokenized_text", top_k)
        return [self._norm_precedent_row(r) for r in ranked]

    async def update_precedent_status(self, skill_id: str, status: str) -> bool:
        conn = await self._get_conn()
        async with self._write_lock:
            cur = await conn.execute(
                "UPDATE precedent_skills SET status = ?, updated_at = ? WHERE skill_id = ?",
                (status, _now_iso(), skill_id),
            )
            await conn.commit()
            return cur.rowcount > 0

    async def record_precedent_feedback(
        self,
        skill_id: str,
        hit_delta: int = 0,
        accepted_delta: int = 0,
        overridden_delta: int = 0,
        auto_suspend_min_hits: int = 5,
        auto_suspend_override_rate: float = 0.30,
    ) -> dict[str, Any] | None:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            async with conn.execute(
                """
                SELECT skill_id, status, hit_count, accepted_count, overridden_count
                FROM precedent_skills WHERE skill_id = ?
                """,
                (skill_id,),
            ) as cur:
                row = await cur.fetchone()
            if not row:
                return None
            new_hits = int(row["hit_count"] or 0) + hit_delta
            new_acc = int(row["accepted_count"] or 0) + accepted_delta
            new_ovr = int(row["overridden_count"] or 0) + overridden_delta
            new_status = row["status"]
            auto_suspended = False
            if (
                new_status == "ACTIVE"
                and new_hits >= auto_suspend_min_hits
                and (new_ovr / max(new_hits, 1)) > auto_suspend_override_rate
            ):
                new_status = "SUSPENDED"
                auto_suspended = True
            await conn.execute(
                """
                UPDATE precedent_skills
                SET hit_count = ?, accepted_count = ?, overridden_count = ?,
                    status = ?, updated_at = ?
                WHERE skill_id = ?
                """,
                (new_hits, new_acc, new_ovr, new_status, now, skill_id),
            )
            await conn.commit()
            return {
                "skill_id": skill_id,
                "status": new_status,
                "hit_count": new_hits,
                "accepted_count": new_acc,
                "overridden_count": new_ovr,
                "auto_suspended": auto_suspended,
            }

    async def mark_precedents_stale_by_policy(
        self,
        category: str,
        active_policy_version: str,
        affected_clause_ids: list[str] | None = None,
    ) -> int:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            if affected_clause_ids:
                affected_set = set(affected_clause_ids)
                async with conn.execute(
                    """
                    SELECT skill_id, source_clause_ids_json
                    FROM precedent_skills
                    WHERE category = ? AND status = 'ACTIVE' AND source_policy_ver != ?
                    """,
                    (category, active_policy_version),
                ) as cur:
                    rows = await cur.fetchall()
                to_stale: list[str] = []
                for r in rows:
                    try:
                        cids = set(json.loads(r["source_clause_ids_json"] or "[]"))
                    except Exception:
                        cids = set()
                    # Clause-granular invalidation: only stale if it cites an affected clause (or legacy untagged)
                    if (not cids) or bool(cids & affected_set):
                        to_stale.append(r["skill_id"])
                if not to_stale:
                    return 0
                placeholders = ",".join("?" for _ in to_stale)
                cur = await conn.execute(
                    f"UPDATE precedent_skills SET status = 'STALE', updated_at = ? WHERE skill_id IN ({placeholders})",
                    (now, *to_stale),
                )
                await conn.commit()
                return cur.rowcount

            cur = await conn.execute(
                """
                UPDATE precedent_skills
                SET status = 'STALE', updated_at = ?
                WHERE category = ? AND status = 'ACTIVE' AND source_policy_ver != ?
                """,
                (now, category, active_policy_version),
            )
            await conn.commit()
            return cur.rowcount

    async def list_precedent_skills(self, status: str | None = None) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        cols = """
            skill_id, category, dispute_type, trigger_condition, ruling_guideline,
            source_policy_ver, source_dispute_id, source_clause_ids_json,
            support_count, hit_count, accepted_count, overridden_count,
            conflict_with_skill_id, status, created_at, updated_at
        """
        if status:
            sql = f"SELECT {cols} FROM precedent_skills WHERE status = ? ORDER BY updated_at DESC"
            params: tuple[Any, ...] = (status,)
        else:
            sql = f"SELECT {cols} FROM precedent_skills ORDER BY updated_at DESC"
            params = ()
        async with conn.execute(sql, params) as cur:
            return [self._norm_precedent_row(dict(r)) for r in await cur.fetchall()]

    # ---- Lightweight Front-Door Multi-Turn Session Memory ----
    async def get_frontdoor_session(self, session_id: str, now: datetime | None = None) -> dict[str, Any] | None:
        conn = await self._get_conn()
        now_iso = _to_iso(now) or _now_iso()
        async with conn.execute(
            "SELECT * FROM frontdoor_sessions WHERE session_id = ? AND expires_at > ?",
            (session_id, now_iso),
        ) as cur:
            row = await cur.fetchone()
            if not row:
                return None
            return {
                "session_id": row["session_id"],
                "buyer_id": row["buyer_id"],
                "pending_intent": row["pending_intent"],
                "pending_message": row["pending_message"],
                "collected_slots": json.loads(row["collected_slots"] or "{}"),
                "turn_history": json.loads(row["turn_history"] or "[]"),
                "expires_at": row["expires_at"],
                "updated_at": row["updated_at"],
            }

    async def upsert_frontdoor_session(self, session: dict[str, Any]) -> dict[str, Any]:
        conn = await self._get_conn()
        now_iso = _now_iso()
        exp_iso = _to_iso(session.get("expires_at")) or (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO frontdoor_sessions (
                    session_id, buyer_id, pending_intent, pending_message,
                    collected_slots, turn_history, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    buyer_id=excluded.buyer_id,
                    pending_intent=excluded.pending_intent,
                    pending_message=excluded.pending_message,
                    collected_slots=excluded.collected_slots,
                    turn_history=excluded.turn_history,
                    expires_at=excluded.expires_at,
                    updated_at=excluded.updated_at
                """,
                (
                    session["session_id"],
                    session.get("buyer_id"),
                    session.get("pending_intent"),
                    session.get("pending_message"),
                    json.dumps(session.get("collected_slots") or {}, ensure_ascii=False),
                    json.dumps(session.get("turn_history") or [], ensure_ascii=False),
                    exp_iso,
                    now_iso,
                ),
            )
            await conn.commit()
        return {**session, "expires_at": exp_iso, "updated_at": now_iso}

    async def delete_expired_frontdoor_sessions(self, now: datetime | None = None) -> int:
        conn = await self._get_conn()
        now_iso = _to_iso(now) or _now_iso()
        async with self._write_lock:
            cur = await conn.execute("DELETE FROM frontdoor_sessions WHERE expires_at <= ?", (now_iso,))
            await conn.commit()
            return cur.rowcount

    # ---- Settlement Ledger ----
    async def insert_settlement_idempotent(
        self,
        idempotency_key: str,
        dispute_id: str,
        order_id: str,
        action_type: str,
        amount: Decimal,
        shipping_payer: str,
        approved_by: str,
        approval_sig: str | None = None,
        external_payment_id: str | None = None,
        reconciliation_status: str = "PENDING_CALLBACK",
    ) -> tuple[bool, dict[str, Any]]:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            cur = await conn.execute(
                """
                INSERT OR IGNORE INTO settlement_ledger (
                    idempotency_key, dispute_id, order_id, action_type,
                    amount, shipping_payer, approved_by, approval_sig,
                    external_payment_id, reconciliation_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    dispute_id,
                    order_id,
                    action_type,
                    str(amount),
                    shipping_payer,
                    approved_by,
                    approval_sig,
                    external_payment_id,
                    reconciliation_status,
                    now,
                ),
            )
            await conn.commit()
            inserted = cur.rowcount > 0
            async with conn.execute(
                "SELECT * FROM settlement_ledger WHERE idempotency_key = ?", (idempotency_key,)
            ) as qcur:
                row = await qcur.fetchone()
                return inserted, dict(row) if row else {}

    async def get_order_cumulative_refunded(self, order_id: str) -> Decimal:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT amount FROM settlement_ledger WHERE order_id = ? AND action_type != 'REJECT_CLAIM'",
            (order_id,),
        ) as cur:
            rows = await cur.fetchall()
            total = Decimal("0.00")
            for r in rows:
                total += Decimal(str(r["amount"]))
            return total.quantize(Decimal("0.01"))

    async def reconcile_payment_callback(
        self,
        external_payment_id: str,
        callback_amount: Decimal,
        callback_status: str,
    ) -> dict[str, Any]:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            async with conn.execute(
                "SELECT * FROM settlement_ledger WHERE external_payment_id = ?",
                (external_payment_id,),
            ) as cur:
                row = await cur.fetchone()
            if not row:
                return {"found": False, "reconciliation_status": "NOT_FOUND", "external_payment_id": external_payment_id}

            ledger_amt = Decimal(str(row["amount"])).quantize(Decimal("0.01"))
            cb_amt = callback_amount.quantize(Decimal("0.01"))
            if callback_status.upper() == "SUCCESS" and ledger_amt == cb_amt:
                new_status = "RECONCILED"
            else:
                new_status = "MISMATCH"
            await conn.execute(
                """
                UPDATE settlement_ledger
                SET reconciliation_status = ?, reconciled_at = ?
                WHERE external_payment_id = ?
                """,
                (new_status, now, external_payment_id),
            )
            await conn.commit()
            return {
                "found": True,
                "external_payment_id": external_payment_id,
                "dispute_id": row["dispute_id"],
                "order_id": row["order_id"],
                "ledger_amount": f"{ledger_amt:.2f}",
                "callback_amount": f"{cb_amt:.2f}",
                "reconciliation_status": new_status,
                "reconciled_at": now,
            }

    async def get_reconciliation_summary(self) -> dict[str, Any]:
        conn = await self._get_conn()
        async with conn.execute("SELECT reconciliation_status, amount FROM settlement_ledger") as cur:
            rows = await cur.fetchall()
        counts: dict[str, int] = {"PENDING_CALLBACK": 0, "RECONCILED": 0, "MISMATCH": 0}
        total_amount = Decimal("0.00")
        for r in rows:
            st = r["reconciliation_status"] or "PENDING_CALLBACK"
            counts[st] = counts.get(st, 0) + 1
            total_amount += Decimal(str(r["amount"]))
        total = len(rows)
        return {
            "total_settlements": total,
            "total_settled_amount": f"{total_amount:.2f}",
            "counts": counts,
            "mismatch_rate": round(counts.get("MISMATCH", 0) / max(total, 1), 4),
        }

    async def list_settlements(self, dispute_id: str | None = None) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        if dispute_id:
            sql = "SELECT * FROM settlement_ledger WHERE dispute_id = ? ORDER BY created_at DESC"
            params: tuple[Any, ...] = (dispute_id,)
        else:
            sql = "SELECT * FROM settlement_ledger ORDER BY created_at DESC LIMIT 100"
            params = ()
        async with conn.execute(sql, params) as cur:
            return [dict(r) for r in await cur.fetchall()]

    # ---- Durable Async Jobs Queue ----
    def _row_to_job(self, row: aiosqlite.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "job_type": row["job_type"],
            "aggregate_id": row["aggregate_id"],
            "payload": json.loads(row["payload_json"]),
            "status": row["status"],
            "attempts": row["attempts"],
            "max_retries": row["max_retries"],
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    async def create_async_job(
        self,
        job_id: str,
        job_type: str,
        aggregate_id: str,
        payload: dict[str, Any],
        max_retries: int = 3,
    ) -> dict[str, Any]:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO async_jobs (
                    job_id, job_type, aggregate_id, payload_json, status,
                    attempts, max_retries, result_json, last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'QUEUED', 0, ?, NULL, NULL, ?, ?)
                """,
                (job_id, job_type, aggregate_id, json.dumps(payload, ensure_ascii=False), max_retries, now, now),
            )
            await conn.commit()
        return {
            "job_id": job_id,
            "job_type": job_type,
            "aggregate_id": aggregate_id,
            "payload": payload,
            "status": "QUEUED",
            "attempts": 0,
            "max_retries": max_retries,
            "result": None,
            "last_error": None,
            "created_at": now,
            "updated_at": now,
        }

    async def get_async_job(self, job_id: str) -> dict[str, Any] | None:
        conn = await self._get_conn()
        async with conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (job_id,)) as cur:
            row = await cur.fetchone()
            return self._row_to_job(row) if row else None

    async def list_async_jobs(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        if status:
            sql = "SELECT * FROM async_jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (status, limit)
        else:
            sql = "SELECT * FROM async_jobs ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        async with conn.execute(sql, params) as cur:
            return [self._row_to_job(r) for r in await cur.fetchall()]

    async def update_async_job(
        self,
        job_id: str,
        status: str,
        attempts: int | None = None,
        result: dict[str, Any] | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any] | None:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            async with conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (job_id,)) as cur:
                row = await cur.fetchone()
            if not row:
                return None
            new_attempts = attempts if attempts is not None else int(row["attempts"])
            res_json = json.dumps(result, ensure_ascii=False) if result is not None else row["result_json"]
            err_txt = last_error[:1000] if last_error is not None else row["last_error"]
            await conn.execute(
                """
                UPDATE async_jobs
                SET status = ?, attempts = ?, result_json = ?, last_error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, new_attempts, res_json, err_txt, now, job_id),
            )
            await conn.commit()
        return await self.get_async_job(job_id)

    # ---- Immutable Governance & Compliance Audit Logs ----
    async def append_audit_log(
        self,
        actor_role: str,
        actor_id: str,
        action: str,
        resource_type: str,
        resource_id: str,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        conn = await self._get_conn()
        now = _now_iso()
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        payload = detail or {}
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor_role, actor_id, action, resource_type, resource_id, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (audit_id, actor_role, actor_id, action, resource_type, resource_id, json.dumps(payload, ensure_ascii=False), now),
            )
            await conn.commit()
        return {
            "audit_id": audit_id,
            "actor_role": actor_role,
            "actor_id": actor_id,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "detail": payload,
            "created_at": now,
        }

    async def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute("SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?", (limit,)) as cur:
            rows = await cur.fetchall()
            return [
                {
                    "audit_id": r["audit_id"],
                    "actor_role": r["actor_role"],
                    "actor_id": r["actor_id"],
                    "action": r["action"],
                    "resource_type": r["resource_type"],
                    "resource_id": r["resource_id"],
                    "detail": json.loads(r["detail_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # ---- Durable FSM & Event Sourcing ----
    async def create_workflow_instance(
        self,
        dispute_id: str,
        order_id: str,
        status: str,
        state_json: dict[str, Any],
        actor: str = "SYSTEM",
    ) -> dict[str, Any]:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            await conn.execute(
                """
                INSERT INTO workflow_instances (
                    dispute_id, order_id, status, state_json, version, wait_deadline, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1, NULL, ?, ?)
                """,
                (dispute_id, order_id, status, json.dumps(state_json, ensure_ascii=False), now, now),
            )
            await conn.execute(
                """
                INSERT INTO workflow_events (
                    dispute_id, seq_no, from_status, to_status, event_type, payload_diff, actor, created_at
                ) VALUES (?, 0, 'NONE', ?, 'DISPUTE_CREATED', ?, ?, ?)
                """,
                (dispute_id, status, json.dumps(state_json, ensure_ascii=False), actor, now),
            )
            await conn.commit()
        return {
            "dispute_id": dispute_id,
            "order_id": order_id,
            "status": status,
            "state_json": state_json,
            "version": 1,
            "wait_deadline": None,
            "created_at": now,
            "updated_at": now,
        }

    def _row_to_wf(self, row: aiosqlite.Row) -> dict[str, Any]:
        return {
            "dispute_id": row["dispute_id"],
            "order_id": row["order_id"],
            "status": row["status"],
            "state_json": json.loads(row["state_json"]),
            "version": row["version"],
            "wait_deadline": row["wait_deadline"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    async def get_workflow_instance(self, dispute_id: str) -> dict[str, Any] | None:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM workflow_instances WHERE dispute_id = ?", (dispute_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_wf(row) if row else None

    async def list_workflow_instances(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        if status:
            sql = "SELECT * FROM workflow_instances WHERE status = ? ORDER BY updated_at DESC LIMIT ?"
            params: tuple[Any, ...] = (status, limit)
        else:
            sql = "SELECT * FROM workflow_instances ORDER BY updated_at DESC LIMIT ?"
            params = (limit,)
        async with conn.execute(sql, params) as cur:
            return [self._row_to_wf(r) for r in await cur.fetchall()]

    async def transition_workflow_optimistic(
        self,
        dispute_id: str,
        expected_version: int,
        from_status: str,
        to_status: str,
        new_state: dict[str, Any],
        event_type: str,
        payload_diff: dict[str, Any],
        actor: str,
        wait_deadline: datetime | None = None,
        outbox_event: dict[str, Any] | None = None,
    ) -> int:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            cur = await conn.execute(
                """
                UPDATE workflow_instances
                SET status = ?, state_json = ?, version = version + 1,
                    wait_deadline = ?, updated_at = ?
                WHERE dispute_id = ? AND version = ?
                """,
                (
                    to_status,
                    json.dumps(new_state, ensure_ascii=False),
                    _to_iso(wait_deadline),
                    now,
                    dispute_id,
                    expected_version,
                ),
            )
            if cur.rowcount == 0:
                await conn.rollback()
                raise OptimisticLockError(
                    f"Optimistic lock collision on dispute={dispute_id} expected_version={expected_version}"
                )

            await conn.execute(
                """
                INSERT INTO workflow_events (
                    dispute_id, seq_no, from_status, to_status, event_type, payload_diff, actor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dispute_id,
                    expected_version,
                    from_status,
                    to_status,
                    event_type,
                    json.dumps(payload_diff, ensure_ascii=False),
                    actor,
                    now,
                ),
            )
            if outbox_event is not None:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO outbox_events (
                        outbox_id, aggregate_id, topic, payload_json, status, retry_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'PENDING', 0, ?, ?)
                    """,
                    (
                        outbox_event["outbox_id"],
                        outbox_event["aggregate_id"],
                        outbox_event["topic"],
                        json.dumps(outbox_event["payload"], ensure_ascii=False),
                        now,
                        now,
                    ),
                )
            await conn.commit()
            return expected_version + 1

    async def get_workflow_events(self, dispute_id: str) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM workflow_events WHERE dispute_id = ? ORDER BY seq_no ASC",
            (dispute_id,),
        ) as cur:
            rows = await cur.fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "dispute_id": r["dispute_id"],
                    "seq_no": r["seq_no"],
                    "from_status": r["from_status"],
                    "to_status": r["to_status"],
                    "event_type": r["event_type"],
                    "payload_diff": json.loads(r["payload_diff"]),
                    "actor": r["actor"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    async def list_expired_waiting_workflows(self, now: datetime) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        now_iso = _to_iso(now)
        async with conn.execute(
            """
            SELECT * FROM workflow_instances
            WHERE status = 'WAITING_EVIDENCE' AND wait_deadline IS NOT NULL AND wait_deadline <= ?
            ORDER BY wait_deadline ASC
            """,
            (now_iso,),
        ) as cur:
            return [self._row_to_wf(r) for r in await cur.fetchall()]

    # ---- Transactional Outbox & DLQ ----
    def _row_to_outbox(self, row: aiosqlite.Row) -> dict[str, Any]:
        return {
            "outbox_id": row["outbox_id"],
            "aggregate_id": row["aggregate_id"],
            "topic": row["topic"],
            "payload": json.loads(row["payload_json"]),
            "status": row["status"],
            "retry_count": row["retry_count"],
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    async def list_pending_outbox_events(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM outbox_events WHERE status = 'PENDING' ORDER BY created_at ASC LIMIT ?",
            (limit,),
        ) as cur:
            return [self._row_to_outbox(r) for r in await cur.fetchall()]

    async def mark_outbox_sent(self, outbox_id: str) -> None:
        conn = await self._get_conn()
        async with self._write_lock:
            await conn.execute(
                "UPDATE outbox_events SET status = 'SENT', updated_at = ? WHERE outbox_id = ?",
                (_now_iso(), outbox_id),
            )
            await conn.commit()

    async def record_outbox_failure(self, outbox_id: str, error: str, max_retries: int = 3) -> str:
        conn = await self._get_conn()
        now = _now_iso()
        async with self._write_lock:
            async with conn.execute(
                "SELECT retry_count FROM outbox_events WHERE outbox_id = ?", (outbox_id,)
            ) as cur:
                row = await cur.fetchone()
                next_retry = (int(row["retry_count"]) + 1) if row else 1
            new_status = "DEAD_LETTER" if next_retry >= max_retries else "PENDING"
            await conn.execute(
                """
                UPDATE outbox_events
                SET status = ?, retry_count = ?, last_error = ?, updated_at = ?
                WHERE outbox_id = ?
                """,
                (new_status, next_retry, error[:500], now, outbox_id),
            )
            await conn.commit()
            return new_status

    async def list_outbox_events(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        if status:
            sql = "SELECT * FROM outbox_events WHERE status = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (status, limit)
        else:
            sql = "SELECT * FROM outbox_events ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        async with conn.execute(sql, params) as cur:
            return [self._row_to_outbox(r) for r in await cur.fetchall()]

    async def list_order_entity_edges(self) -> list[dict[str, str]]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT order_id, buyer_id, address_hash, buyer_phone_hash, merchant_id FROM orders"
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]

    async def query_local_2hop_entity_neighbors(
        self,
        buyer_id: str,
        address_hash: str,
        phone_hash: str,
        window_days: int = 90,
        hub_degree_limit: int = 15,
    ) -> dict[str, Any]:
        """
        SQL-pushed local 2-Hop entity graph expansion with time-windowing & Super-Node Hub Pruning.
        Eliminates O(N) full-table scan and prevents shared campus lockers / parcel hubs from
        falsely tainting innocent buyers.
        """
        conn = await self._get_conn()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
        pruned_hubs: set[str] = set()

        async def _is_hub_address(addr: str) -> bool:
            if not addr:
                return True
            async with conn.execute(
                """
                SELECT COUNT(DISTINCT buyer_id) AS deg
                FROM orders
                WHERE address_hash = ? AND (delivered_at IS NULL OR delivered_at >= ?)
                """,
                (addr, cutoff),
            ) as cur:
                row = await cur.fetchone()
                deg = int(row["deg"]) if row else 0
            if deg > hub_degree_limit:
                pruned_hubs.add(addr)
                return True
            return False

        async def _expand_frontier(
            buyers: set[str], addrs: set[str], phones: set[str]
        ) -> list[dict[str, str]]:
            conds: list[str] = []
            params: list[Any] = []
            if buyers:
                ph = ",".join("?" for _ in buyers)
                conds.append(f"buyer_id IN ({ph})")
                params.extend(sorted(buyers))
            if addrs:
                ph = ",".join("?" for _ in addrs)
                conds.append(f"address_hash IN ({ph})")
                params.extend(sorted(addrs))
            if phones:
                ph = ",".join("?" for _ in phones)
                conds.append(f"buyer_phone_hash IN ({ph})")
                params.extend(sorted(phones))
            if not conds:
                return []
            sql = f"""
                SELECT DISTINCT buyer_id, address_hash, buyer_phone_hash
                FROM orders
                WHERE ({' OR '.join(conds)}) AND (delivered_at IS NULL OR delivered_at >= ?)
            """
            params.append(cutoff)
            async with conn.execute(sql, tuple(params)) as cur:
                return [dict(r) for r in await cur.fetchall()]

        seeds: set[tuple[str, str]] = {("BUYER", buyer_id)}
        if address_hash:
            seeds.add(("ADDRESS_HASH", address_hash))
        if phone_hash:
            seeds.add(("PHONE_HASH", phone_hash))

        # Check whether seed address itself is a public hub (campus / locker)
        exp_buyers = {buyer_id} if buyer_id else set()
        exp_phones = {phone_hash} if phone_hash else set()
        exp_addrs: set[str] = set()
        if address_hash and not await _is_hub_address(address_hash):
            exp_addrs.add(address_hash)

        visited = set(seeds)
        for _hop in range(2):
            rows = await _expand_frontier(exp_buyers, exp_addrs, exp_phones)
            next_buyers: set[str] = set()
            next_addrs: set[str] = set()
            next_phones: set[str] = set()
            for r in rows:
                b, a, p = r["buyer_id"], r["address_hash"], r["buyer_phone_hash"]
                if b and ("BUYER", b) not in visited:
                    visited.add(("BUYER", b))
                    next_buyers.add(b)
                if p and ("PHONE_HASH", p) not in visited:
                    visited.add(("PHONE_HASH", p))
                    next_phones.add(p)
                if a and ("ADDRESS_HASH", a) not in visited:
                    if not await _is_hub_address(a):
                        visited.add(("ADDRESS_HASH", a))
                        next_addrs.add(a)
            exp_buyers, exp_addrs, exp_phones = next_buyers, next_addrs, next_phones
            if not (exp_buyers or exp_addrs or exp_phones):
                break

        return {
            "linked_entities": sorted(visited - seeds),
            "pruned_hubs": sorted(pruned_hubs),
        }
