from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from infra.db import OptimisticLockError


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _parse_vec(val: Any) -> list[float]:
    if isinstance(val, list):
        return [float(x) for x in val]
    if isinstance(val, str):
        cleaned = val.strip().lstrip("[").rstrip("]")
        return [float(x) for x in cleaned.split(",") if x.strip()]
    return []


class PostgresArbitrationStore:
    """Production PostgreSQL 16 + pgvector + tsvector RRF store."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._pool: AsyncConnectionPool | None = None

    async def _get_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            self._pool = AsyncConnectionPool(
                conninfo=self.database_url,
                min_size=2,
                max_size=12,
                open=False,
                kwargs={"row_factory": dict_row},
            )
            await self._pool.open()
        return self._pool

    async def init_schema(self) -> None:
        pool = await self._get_pool()
        sql_path = Path(__file__).parent / "init_db.sql"
        ddl = sql_path.read_text(encoding="utf-8")
        async with pool.connection() as conn:
            await conn.execute(ddl)
            await conn.commit()

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def upsert_order(self, order: dict[str, Any]) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO orders (
                    order_id, buyer_id, buyer_phone_hash, address_hash, merchant_id,
                    category, paid_amount, shipping_fee, has_return_insur, product_snapshot, delivered_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(order_id) DO UPDATE SET
                    buyer_id=EXCLUDED.buyer_id,
                    buyer_phone_hash=EXCLUDED.buyer_phone_hash,
                    address_hash=EXCLUDED.address_hash,
                    merchant_id=EXCLUDED.merchant_id,
                    category=EXCLUDED.category,
                    paid_amount=EXCLUDED.paid_amount,
                    shipping_fee=EXCLUDED.shipping_fee,
                    has_return_insur=EXCLUDED.has_return_insur,
                    product_snapshot=EXCLUDED.product_snapshot,
                    delivered_at=EXCLUDED.delivered_at
                """,
                (
                    order["order_id"],
                    order["buyer_id"],
                    order["buyer_phone_hash"],
                    order["address_hash"],
                    order["merchant_id"],
                    order["category"],
                    Decimal(str(order["paid_amount"])),
                    Decimal(str(order.get("shipping_fee", "0.00"))),
                    bool(order.get("has_return_insur", False)),
                    Jsonb(order["product_snapshot"]),
                    order.get("delivered_at"),
                ),
            )
            await conn.commit()

    async def get_order(self, order_id: str) -> dict[str, Any] | None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM orders WHERE order_id = %s", (order_id,))
            row = await cur.fetchone()
            if not row:
                return None
            row["paid_amount"] = Decimal(str(row["paid_amount"]))
            row["shipping_fee"] = Decimal(str(row["shipping_fee"]))
            if row.get("delivered_at") and hasattr(row["delivered_at"], "isoformat"):
                row["delivered_at"] = row["delivered_at"].isoformat()
            return dict(row)

    async def list_orders(self) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM orders ORDER BY order_id")
            rows = await cur.fetchall()
            out = []
            for r in rows:
                r["paid_amount"] = Decimal(str(r["paid_amount"]))
                r["shipping_fee"] = Decimal(str(r["shipping_fee"]))
                if r.get("delivered_at") and hasattr(r["delivered_at"], "isoformat"):
                    r["delivered_at"] = r["delivered_at"].isoformat()
                out.append(dict(r))
            return out

    async def upsert_logistics(self, record: dict[str, Any]) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO logistics_records (waybill_no, order_id, direction, weight_grams, tracking_events, signed_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT(waybill_no) DO UPDATE SET
                    order_id=EXCLUDED.order_id,
                    direction=EXCLUDED.direction,
                    weight_grams=EXCLUDED.weight_grams,
                    tracking_events=EXCLUDED.tracking_events,
                    signed_at=EXCLUDED.signed_at
                """,
                (
                    record["waybill_no"],
                    record["order_id"],
                    record["direction"],
                    int(record["weight_grams"]),
                    Jsonb(record.get("tracking_events", [])),
                    record.get("signed_at"),
                ),
            )
            await conn.commit()

    async def get_logistics_by_order(self, order_id: str) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM logistics_records WHERE order_id = %s ORDER BY direction",
                (order_id,),
            )
            rows = await cur.fetchall()
            for r in rows:
                if r.get("signed_at") and hasattr(r["signed_at"], "isoformat"):
                    r["signed_at"] = r["signed_at"].isoformat()
            return [dict(r) for r in rows]

    async def clear_im_messages(self, order_id: str) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM im_messages WHERE order_id = %s", (order_id,))
            await conn.commit()

    async def insert_im_message(
        self, order_id: str, sender_role: str, content: str, created_at: datetime | None = None
    ) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO im_messages (order_id, sender_role, content, created_at) VALUES (%s, %s, %s, %s)",
                (order_id, sender_role, content, created_at or datetime.now(timezone.utc)),
            )
            await conn.commit()

    async def get_im_messages(self, order_id: str, keyword: str | None = None) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            if keyword:
                cur = await conn.execute(
                    "SELECT * FROM im_messages WHERE order_id = %s AND content ILIKE %s ORDER BY created_at",
                    (order_id, f"%{keyword}%"),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM im_messages WHERE order_id = %s ORDER BY created_at",
                    (order_id,),
                )
            rows = await cur.fetchall()
            for r in rows:
                if r.get("created_at") and hasattr(r["created_at"], "isoformat"):
                    r["created_at"] = r["created_at"].isoformat()
            return [dict(r) for r in rows]

    async def upsert_policy_chunk(self, chunk: dict[str, Any]) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO policy_chunks (
                    clause_id, category, doc_type, policy_version,
                    parent_id, parent_title, parent_context, source_file,
                    title, content, tokenized_content, embedding, is_active, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s, NOW())
                ON CONFLICT(clause_id) DO UPDATE SET
                    category=EXCLUDED.category,
                    doc_type=EXCLUDED.doc_type,
                    policy_version=EXCLUDED.policy_version,
                    parent_id=EXCLUDED.parent_id,
                    parent_title=EXCLUDED.parent_title,
                    parent_context=EXCLUDED.parent_context,
                    source_file=EXCLUDED.source_file,
                    title=EXCLUDED.title,
                    content=EXCLUDED.content,
                    tokenized_content=EXCLUDED.tokenized_content,
                    embedding=EXCLUDED.embedding,
                    is_active=EXCLUDED.is_active,
                    updated_at=NOW()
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
                    _vec_literal(chunk["embedding"]),
                    bool(chunk.get("is_active", True)),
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
        pool = await self._get_pool()
        vec_str = _vec_literal(query_embedding)
        cat_filter = "AND category IN (%s, 'general')" if category else ""
        order_expr = {
            "vector": "v.vector_score DESC",
            "bm25": "b.bm25_score DESC",
        }.get(retrieval_mode, "rrf_score DESC")

        sql = f"""
        WITH scoped AS (
            SELECT clause_id, category, doc_type, policy_version,
                   parent_id, parent_title, parent_context, source_file,
                   title, content, tsv, embedding
            FROM policy_chunks
            WHERE is_active = TRUE {cat_filter}
        ),
        vec_ranked AS (
            SELECT clause_id,
                   1.0 - (embedding <=> %s::vector) AS vector_score,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS v_rank
            FROM scoped
        ),
        bm25_ranked AS (
            SELECT clause_id,
                   ts_rank_cd(tsv, plainto_tsquery('simple', %s)) AS bm25_score,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('simple', %s)) DESC) AS b_rank
            FROM scoped
        )
        SELECT s.clause_id, s.category, s.doc_type, s.policy_version,
               s.parent_id, s.parent_title, s.parent_context, s.source_file,
               s.title, s.content,
               ROUND(b.bm25_score::numeric, 4)::float AS bm25_score,
               ROUND(v.vector_score::numeric, 4)::float AS vector_score,
               ROUND(((1.0 / (60.0 + v.v_rank)) + (1.0 / (60.0 + b.b_rank)))::numeric, 6)::float AS rrf_score
        FROM scoped s
        JOIN vec_ranked v ON s.clause_id = v.clause_id
        JOIN bm25_ranked b ON s.clause_id = b.clause_id
        ORDER BY {order_expr}
        LIMIT %s
        """
        params: list[Any] = []
        if category:
            params.append(category)
        params.extend([vec_str, vec_str, tokenized_query, tokenized_query, top_k])
        async with pool.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            return [dict(r) for r in await cur.fetchall()]

    async def get_policy_kb_stats(self) -> dict[str, Any]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT category, doc_type, content, parent_context, source_file FROM policy_chunks WHERE is_active = TRUE"
            )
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
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT policy_version FROM policy_chunks
                WHERE category = %s AND is_active = TRUE
                ORDER BY updated_at DESC LIMIT 1
                """,
                (category,),
            )
            row = await cur.fetchone()
            return row["policy_version"] if row else f"{category}_v1.0"

    async def upgrade_policy_version(
        self,
        category: str,
        new_version: str,
        effective_from: datetime | None = None,
        approved_by: str = "POLICY_ADMIN",
    ) -> int:
        pool = await self._get_pool()
        eff_dt = effective_from or datetime.now(timezone.utc)
        async with pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE policy_chunks
                SET policy_version = %s, effective_from = %s, approved_by = %s, updated_at = NOW()
                WHERE category = %s AND is_active = TRUE
                """,
                (new_version, eff_dt, approved_by, category),
            )
            await conn.commit()
            return cur.rowcount

    async def save_image_fingerprint(self, fp: dict[str, Any]) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO evidence_image_fingerprints (
                    image_id, dispute_id, order_id, buyer_id, file_path,
                    phash, visual_embedding, metadata_json, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s, %s)
                ON CONFLICT(image_id) DO UPDATE SET
                    dispute_id=EXCLUDED.dispute_id,
                    order_id=EXCLUDED.order_id,
                    buyer_id=EXCLUDED.buyer_id,
                    file_path=EXCLUDED.file_path,
                    phash=EXCLUDED.phash,
                    visual_embedding=EXCLUDED.visual_embedding,
                    metadata_json=EXCLUDED.metadata_json
                """,
                (
                    fp["image_id"],
                    fp["dispute_id"],
                    fp["order_id"],
                    fp["buyer_id"],
                    fp["file_path"],
                    fp["phash"],
                    _vec_literal(fp["visual_embedding"]),
                    Jsonb(fp.get("metadata", {})),
                    fp.get("created_at") or datetime.now(timezone.utc),
                ),
            )
            await conn.commit()

    def _norm_fp(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "image_id": row["image_id"],
            "dispute_id": row["dispute_id"],
            "order_id": row["order_id"],
            "buyer_id": row["buyer_id"],
            "file_path": row["file_path"],
            "phash": row["phash"],
            "visual_embedding": _parse_vec(row["visual_embedding"]),
            "metadata": row["metadata_json"] if isinstance(row["metadata_json"], dict) else json.loads(row["metadata_json"]),
            "created_at": row["created_at"].isoformat() if hasattr(row["created_at"], "isoformat") else row["created_at"],
        }

    async def get_image_fingerprint(self, image_id: str) -> dict[str, Any] | None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM evidence_image_fingerprints WHERE image_id = %s", (image_id,)
            )
            row = await cur.fetchone()
            return self._norm_fp(row) if row else None

    async def list_other_image_fingerprints(self, exclude_order_id: str) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM evidence_image_fingerprints WHERE order_id != %s ORDER BY created_at DESC",
                (exclude_order_id,),
            )
            return [self._norm_fp(r) for r in await cur.fetchall()]

    async def search_similar_image_fingerprints(
        self,
        exclude_order_id: str,
        query_embedding: list[float],
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Database-level pgvector HNSW ANN coarse recall (eliminates O(N) full-table scan)."""
        pool = await self._get_pool()
        vec_str = _vec_literal(query_embedding)
        sql = """
        SELECT *, (1.0 - (visual_embedding <=> %s::vector))::float AS coarse_cosine
        FROM evidence_image_fingerprints
        WHERE order_id != %s
        ORDER BY visual_embedding <=> %s::vector
        LIMIT %s
        """
        async with pool.connection() as conn:
            cur = await conn.execute(sql, (vec_str, exclude_order_id, vec_str, top_k))
            out = []
            for r in await cur.fetchall():
                item = self._norm_fp(r)
                item["coarse_cosine"] = round(float(r["coarse_cosine"]), 4)
                out.append(item)
            return out

    async def upsert_entity_risk_memory(self, mem: dict[str, Any]) -> dict[str, Any]:
        pool = await self._get_pool()
        vec = _vec_literal(mem["embedding"]) if mem.get("embedding") is not None else None
        vf = mem.get("valid_from") or datetime.now(timezone.utc)
        vf_iso = vf.isoformat() if hasattr(vf, "isoformat") else str(vf)
        event_ts = mem.get("event_timestamps") or [vf_iso]
        source_ids = mem.get("source_dispute_ids") or []
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO entity_risk_memories (
                    memory_id, entity_type, entity_id, fact_summary, risk_tag,
                    occurrence_count, salience, decay_lambda, is_active, archived,
                    valid_from, valid_to, supersedes_id, invalidation_note,
                    event_timestamps_json, source_dispute_ids_json, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT(memory_id) DO UPDATE SET
                    fact_summary=EXCLUDED.fact_summary,
                    risk_tag=EXCLUDED.risk_tag,
                    occurrence_count=EXCLUDED.occurrence_count,
                    salience=EXCLUDED.salience,
                    decay_lambda=EXCLUDED.decay_lambda,
                    is_active=EXCLUDED.is_active,
                    archived=EXCLUDED.archived,
                    valid_from=EXCLUDED.valid_from,
                    valid_to=EXCLUDED.valid_to,
                    supersedes_id=EXCLUDED.supersedes_id,
                    invalidation_note=EXCLUDED.invalidation_note,
                    event_timestamps_json=EXCLUDED.event_timestamps_json,
                    source_dispute_ids_json=EXCLUDED.source_dispute_ids_json,
                    embedding=EXCLUDED.embedding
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
                    bool(mem.get("is_active", True)),
                    bool(mem.get("archived", False)),
                    vf,
                    mem.get("valid_to"),
                    mem.get("supersedes_id"),
                    mem.get("invalidation_note"),
                    Jsonb(event_ts),
                    Jsonb(source_ids),
                    vec,
                ),
            )
            await conn.commit()
        return mem

    async def supersede_entity_risk_memory(self, old_memory_id: str, new_mem: dict[str, Any]) -> dict[str, Any]:
        pool = await self._get_pool()
        vec = _vec_literal(new_mem["embedding"]) if new_mem.get("embedding") is not None else None
        vf = new_mem.get("valid_from") or datetime.now(timezone.utc)
        vf_iso = vf.isoformat() if hasattr(vf, "isoformat") else str(vf)
        event_ts = new_mem.get("event_timestamps") or [vf_iso]
        source_ids = new_mem.get("source_dispute_ids") or []
        async with pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                UPDATE entity_risk_memories
                SET is_active = FALSE, valid_to = NOW(), invalidation_note = COALESCE(invalidation_note, 'SUPERSEDED')
                WHERE memory_id = %s AND is_active = TRUE
                """,
                (old_memory_id,),
            )
            await conn.execute(
                """
                INSERT INTO entity_risk_memories (
                    memory_id, entity_type, entity_id, fact_summary, risk_tag,
                    occurrence_count, salience, decay_lambda, is_active, archived,
                    valid_from, valid_to, supersedes_id, invalidation_note,
                    event_timestamps_json, source_dispute_ids_json, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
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
                    bool(new_mem.get("is_active", True)),
                    bool(new_mem.get("archived", False)),
                    vf,
                    new_mem.get("valid_to"),
                    old_memory_id,
                    new_mem.get("invalidation_note"),
                    Jsonb(event_ts),
                    Jsonb(source_ids),
                    vec,
                ),
            )
        return {**new_mem, "supersedes_id": old_memory_id}

    def _norm_entity_mem(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out.pop("embedding", None)
        out["event_timestamps"] = list(out.pop("event_timestamps_json", None) or [])
        out["source_dispute_ids"] = list(out.pop("source_dispute_ids_json", None) or [])
        out["archived"] = bool(out.get("archived", False))
        for k in ("valid_from", "valid_to"):
            if out.get(k) and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return out

    async def query_entity_risk_memories(
        self, entity_pairs: list[tuple[str, str]], include_inactive: bool = False
    ) -> list[dict[str, Any]]:
        if not entity_pairs:
            return []
        pool = await self._get_pool()
        clauses = " OR ".join(["(entity_type = %s AND entity_id = %s)"] * len(entity_pairs))
        params: list[Any] = []
        for et, eid in entity_pairs:
            params.extend([et, eid])
        active_sql = "" if include_inactive else "AND is_active = TRUE AND archived = FALSE"
        sql = f"SELECT * FROM entity_risk_memories WHERE ({clauses}) {active_sql} ORDER BY valid_from DESC"
        async with pool.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            return [self._norm_entity_mem(r) for r in await cur.fetchall()]

    async def invalidate_entity_memory(self, memory_id: str, reason: str) -> bool:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE entity_risk_memories
                SET is_active = FALSE, valid_to = NOW(), invalidation_note = %s
                WHERE memory_id = %s AND is_active = TRUE
                """,
                (reason, memory_id),
            )
            await conn.commit()
            return cur.rowcount > 0

    async def list_entity_memories(self, limit: int = 100) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM entity_risk_memories ORDER BY valid_from DESC LIMIT %s", (limit,)
            )
            return [self._norm_entity_mem(r) for r in await cur.fetchall()]

    async def archive_entity_memories(self, memory_ids: list[str], reason: str) -> int:
        if not memory_ids:
            return 0
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE entity_risk_memories
                SET is_active = FALSE, archived = TRUE, valid_to = NOW(), invalidation_note = %s
                WHERE memory_id = ANY(%s) AND archived = FALSE
                """,
                (reason, memory_ids),
            )
            await conn.commit()
            return cur.rowcount

    async def erase_buyer_data_rtbf(self, buyer_id: str, reason: str) -> dict[str, int]:
        pool = await self._get_pool()
        async with pool.connection() as conn, conn.transaction():
            c1 = await conn.execute(
                "DELETE FROM entity_risk_memories WHERE entity_type = 'BUYER' AND entity_id = %s",
                (buyer_id,),
            )
            c2 = await conn.execute(
                "DELETE FROM evidence_image_fingerprints WHERE buyer_id = %s",
                (buyer_id,),
            )
            c3 = await conn.execute(
                "DELETE FROM frontdoor_sessions WHERE buyer_id = %s",
                (buyer_id,),
            )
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
        cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT COUNT(*) AS cnt FROM orders WHERE {col} = %s AND (delivered_at IS NULL OR delivered_at >= %s)",
                (entity_id, cutoff),
            )
            row = await cur.fetchone()
            return int(row["cnt"]) if row else 0

    def _norm_precedent_row(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out["source_clause_ids"] = list(out.pop("source_clause_ids_json", None) or [])
        out["support_count"] = int(out.get("support_count") or 1)
        out["hit_count"] = int(out.get("hit_count") or 0)
        out["accepted_count"] = int(out.get("accepted_count") or 0)
        out["overridden_count"] = int(out.get("overridden_count") or 0)
        for k in ("created_at", "updated_at"):
            if out.get(k) and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return out

    async def save_precedent_skill(self, skill: dict[str, Any]) -> dict[str, Any]:
        pool = await self._get_pool()
        clause_ids = skill.get("source_clause_ids") or []
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO precedent_skills (
                    skill_id, category, dispute_type, trigger_condition, ruling_guideline,
                    tokenized_text, source_policy_ver, source_dispute_id, source_clause_ids_json,
                    support_count, hit_count, accepted_count, overridden_count,
                    conflict_with_skill_id, status, embedding, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, NOW())
                ON CONFLICT(skill_id) DO UPDATE SET
                    category=EXCLUDED.category,
                    dispute_type=EXCLUDED.dispute_type,
                    trigger_condition=EXCLUDED.trigger_condition,
                    ruling_guideline=EXCLUDED.ruling_guideline,
                    tokenized_text=EXCLUDED.tokenized_text,
                    source_policy_ver=EXCLUDED.source_policy_ver,
                    source_dispute_id=EXCLUDED.source_dispute_id,
                    source_clause_ids_json=EXCLUDED.source_clause_ids_json,
                    support_count=EXCLUDED.support_count,
                    hit_count=EXCLUDED.hit_count,
                    accepted_count=EXCLUDED.accepted_count,
                    overridden_count=EXCLUDED.overridden_count,
                    conflict_with_skill_id=EXCLUDED.conflict_with_skill_id,
                    status=EXCLUDED.status,
                    embedding=EXCLUDED.embedding,
                    updated_at=NOW()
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
                    Jsonb(clause_ids),
                    int(skill.get("support_count", 1)),
                    int(skill.get("hit_count", 0)),
                    int(skill.get("accepted_count", 0)),
                    int(skill.get("overridden_count", 0)),
                    skill.get("conflict_with_skill_id"),
                    skill.get("status", "CANDIDATE"),
                    _vec_literal(skill["embedding"]),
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
        pool = await self._get_pool()
        vec_str = _vec_literal(query_embedding)
        sql = """
        WITH scoped AS (
            SELECT skill_id, category, dispute_type, trigger_condition, ruling_guideline,
                   source_policy_ver, source_dispute_id, source_clause_ids_json,
                   support_count, hit_count, accepted_count, overridden_count,
                   conflict_with_skill_id, status, tsv, embedding
            FROM precedent_skills
            WHERE status = 'ACTIVE' AND category IN (%s, 'general')
        ),
        vec_ranked AS (
            SELECT skill_id,
                   1.0 - (embedding <=> %s::vector) AS vector_score,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS v_rank
            FROM scoped
        ),
        bm25_ranked AS (
            SELECT skill_id,
                   ts_rank_cd(tsv, plainto_tsquery('simple', %s)) AS bm25_score,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('simple', %s)) DESC) AS b_rank
            FROM scoped
        )
        SELECT s.skill_id, s.category, s.dispute_type, s.trigger_condition, s.ruling_guideline,
               s.source_policy_ver, s.source_dispute_id, s.source_clause_ids_json,
               s.support_count, s.hit_count, s.accepted_count, s.overridden_count,
               s.conflict_with_skill_id, s.status,
               ROUND(b.bm25_score::numeric, 4)::float AS bm25_score,
               ROUND(v.vector_score::numeric, 4)::float AS vector_score,
               ROUND(((1.0 / (60.0 + v.v_rank)) + (1.0 / (60.0 + b.b_rank)))::numeric, 6)::float AS rrf_score
        FROM scoped s
        JOIN vec_ranked v ON s.skill_id = v.skill_id
        JOIN bm25_ranked b ON s.skill_id = b.skill_id
        ORDER BY rrf_score DESC
        LIMIT %s
        """
        async with pool.connection() as conn:
            cur = await conn.execute(
                sql, (category, vec_str, vec_str, tokenized_query, tokenized_query, top_k)
            )
            return [self._norm_precedent_row(dict(r)) for r in await cur.fetchall()]

    async def update_precedent_status(self, skill_id: str, status: str) -> bool:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE precedent_skills SET status = %s, updated_at = NOW() WHERE skill_id = %s",
                (status, skill_id),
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
        pool = await self._get_pool()
        async with pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """
                SELECT skill_id, status, hit_count, accepted_count, overridden_count
                FROM precedent_skills WHERE skill_id = %s FOR UPDATE
                """,
                (skill_id,),
            )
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
                SET hit_count = %s, accepted_count = %s, overridden_count = %s,
                    status = %s, updated_at = NOW()
                WHERE skill_id = %s
                """,
                (new_hits, new_acc, new_ovr, new_status, skill_id),
            )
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
        pool = await self._get_pool()
        async with pool.connection() as conn:
            if affected_clause_ids:
                affected_set = set(affected_clause_ids)
                cur = await conn.execute(
                    """
                    SELECT skill_id, source_clause_ids_json
                    FROM precedent_skills
                    WHERE category = %s AND status = 'ACTIVE' AND source_policy_ver != %s
                    """,
                    (category, active_policy_version),
                )
                rows = await cur.fetchall()
                to_stale = [
                    r["skill_id"]
                    for r in rows
                    if (not r.get("source_clause_ids_json")) or bool(set(r["source_clause_ids_json"]) & affected_set)
                ]
                if not to_stale:
                    return 0
                ucur = await conn.execute(
                    "UPDATE precedent_skills SET status = 'STALE', updated_at = NOW() WHERE skill_id = ANY(%s)",
                    (to_stale,),
                )
                await conn.commit()
                return ucur.rowcount

            cur = await conn.execute(
                """
                UPDATE precedent_skills
                SET status = 'STALE', updated_at = NOW()
                WHERE category = %s AND status = 'ACTIVE' AND source_policy_ver != %s
                """,
                (category, active_policy_version),
            )
            await conn.commit()
            return cur.rowcount

    async def list_precedent_skills(self, status: str | None = None) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        cols = """
            skill_id, category, dispute_type, trigger_condition, ruling_guideline,
            source_policy_ver, source_dispute_id, source_clause_ids_json,
            support_count, hit_count, accepted_count, overridden_count,
            conflict_with_skill_id, status, created_at, updated_at
        """
        async with pool.connection() as conn:
            if status:
                cur = await conn.execute(
                    f"SELECT {cols} FROM precedent_skills WHERE status = %s ORDER BY updated_at DESC",
                    (status,),
                )
            else:
                cur = await conn.execute(
                    f"SELECT {cols} FROM precedent_skills ORDER BY updated_at DESC"
                )
            return [self._norm_precedent_row(dict(r)) for r in await cur.fetchall()]

    async def get_frontdoor_session(self, session_id: str, now: datetime | None = None) -> dict[str, Any] | None:
        pool = await self._get_pool()
        now_dt = now or datetime.now(timezone.utc)
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM frontdoor_sessions WHERE session_id = %s AND expires_at > %s",
                (session_id, now_dt),
            )
            row = await cur.fetchone()
            if not row:
                return None
            out = dict(row)
            for k in ("expires_at", "updated_at"):
                if out.get(k) and hasattr(out[k], "isoformat"):
                    out[k] = out[k].isoformat()
            return out

    async def upsert_frontdoor_session(self, session: dict[str, Any]) -> dict[str, Any]:
        pool = await self._get_pool()
        exp = session.get("expires_at") or (datetime.now(timezone.utc) + timedelta(minutes=15))
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO frontdoor_sessions (
                    session_id, buyer_id, pending_intent, pending_message,
                    collected_slots, turn_history, expires_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT(session_id) DO UPDATE SET
                    buyer_id=EXCLUDED.buyer_id,
                    pending_intent=EXCLUDED.pending_intent,
                    pending_message=EXCLUDED.pending_message,
                    collected_slots=EXCLUDED.collected_slots,
                    turn_history=EXCLUDED.turn_history,
                    expires_at=EXCLUDED.expires_at,
                    updated_at=NOW()
                """,
                (
                    session["session_id"],
                    session.get("buyer_id"),
                    session.get("pending_intent"),
                    session.get("pending_message"),
                    Jsonb(session.get("collected_slots") or {}),
                    Jsonb(session.get("turn_history") or []),
                    exp,
                ),
            )
            await conn.commit()
        return session

    async def delete_expired_frontdoor_sessions(self, now: datetime | None = None) -> int:
        pool = await self._get_pool()
        now_dt = now or datetime.now(timezone.utc)
        async with pool.connection() as conn:
            cur = await conn.execute("DELETE FROM frontdoor_sessions WHERE expires_at <= %s", (now_dt,))
            await conn.commit()
            return cur.rowcount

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
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO settlement_ledger (
                    idempotency_key, dispute_id, order_id, action_type,
                    amount, shipping_payer, approved_by, approval_sig,
                    external_payment_id, reconciliation_status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(idempotency_key) DO NOTHING
                """,
                (
                    idempotency_key,
                    dispute_id,
                    order_id,
                    action_type,
                    amount,
                    shipping_payer,
                    approved_by,
                    approval_sig,
                    external_payment_id,
                    reconciliation_status,
                ),
            )
            await conn.commit()
            inserted = cur.rowcount > 0
            qcur = await conn.execute(
                "SELECT * FROM settlement_ledger WHERE idempotency_key = %s",
                (idempotency_key,),
            )
            row = await qcur.fetchone()
            if row:
                row["amount"] = str(row["amount"])
                for k in ("created_at", "reconciled_at"):
                    if row.get(k) and hasattr(row[k], "isoformat"):
                        row[k] = row[k].isoformat()
            return inserted, dict(row) if row else {}

    async def get_order_cumulative_refunded(self, order_id: str) -> Decimal:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS total FROM settlement_ledger WHERE order_id = %s AND action_type != 'REJECT_CLAIM'",
                (order_id,),
            )
            row = await cur.fetchone()
            return Decimal(str(row["total"])).quantize(Decimal("0.01")) if row else Decimal("0.00")

    async def reconcile_payment_callback(
        self,
        external_payment_id: str,
        callback_amount: Decimal,
        callback_status: str,
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        async with pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT * FROM settlement_ledger WHERE external_payment_id = %s FOR UPDATE",
                (external_payment_id,),
            )
            row = await cur.fetchone()
            if not row:
                return {"found": False, "reconciliation_status": "NOT_FOUND", "external_payment_id": external_payment_id}
            ledger_amt = Decimal(str(row["amount"])).quantize(Decimal("0.01"))
            cb_amt = callback_amount.quantize(Decimal("0.01"))
            new_status = "RECONCILED" if (callback_status.upper() == "SUCCESS" and ledger_amt == cb_amt) else "MISMATCH"
            await conn.execute(
                "UPDATE settlement_ledger SET reconciliation_status = %s, reconciled_at = NOW() WHERE external_payment_id = %s",
                (new_status, external_payment_id),
            )
            return {
                "found": True,
                "external_payment_id": external_payment_id,
                "dispute_id": row["dispute_id"],
                "order_id": row["order_id"],
                "ledger_amount": f"{ledger_amt:.2f}",
                "callback_amount": f"{cb_amt:.2f}",
                "reconciliation_status": new_status,
                "reconciled_at": datetime.now(timezone.utc).isoformat(),
            }

    async def get_reconciliation_summary(self) -> dict[str, Any]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT reconciliation_status, amount FROM settlement_ledger")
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
        pool = await self._get_pool()
        async with pool.connection() as conn:
            if dispute_id:
                cur = await conn.execute(
                    "SELECT * FROM settlement_ledger WHERE dispute_id = %s ORDER BY created_at DESC",
                    (dispute_id,),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM settlement_ledger ORDER BY created_at DESC LIMIT 100"
                )
            rows = await cur.fetchall()
            for r in rows:
                r["amount"] = str(r["amount"])
                for k in ("created_at", "reconciled_at"):
                    if r.get(k) and hasattr(r[k], "isoformat"):
                        r[k] = r[k].isoformat()
            return [dict(r) for r in rows]

    def _norm_job(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out["payload"] = out.pop("payload_json")
        out["result"] = out.pop("result_json")
        for k in ("created_at", "updated_at"):
            if out.get(k) and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return out

    async def create_async_job(
        self,
        job_id: str,
        job_type: str,
        aggregate_id: str,
        payload: dict[str, Any],
        max_retries: int = 3,
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO async_jobs (job_id, job_type, aggregate_id, payload_json, status, attempts, max_retries)
                VALUES (%s, %s, %s, %s, 'QUEUED', 0, %s)
                """,
                (job_id, job_type, aggregate_id, Jsonb(payload), max_retries),
            )
            await conn.commit()
        job = await self.get_async_job(job_id)
        assert job is not None
        return job

    async def get_async_job(self, job_id: str) -> dict[str, Any] | None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM async_jobs WHERE job_id = %s", (job_id,))
            row = await cur.fetchone()
            return self._norm_job(row) if row else None

    async def list_async_jobs(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            if status:
                cur = await conn.execute(
                    "SELECT * FROM async_jobs WHERE status = %s ORDER BY created_at DESC LIMIT %s",
                    (status, limit),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM async_jobs ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
            return [self._norm_job(r) for r in await cur.fetchall()]

    async def update_async_job(
        self,
        job_id: str,
        status: str,
        attempts: int | None = None,
        result: dict[str, Any] | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any] | None:
        pool = await self._get_pool()
        async with pool.connection() as conn, conn.transaction():
            cur = await conn.execute("SELECT * FROM async_jobs WHERE job_id = %s FOR UPDATE", (job_id,))
            row = await cur.fetchone()
            if not row:
                return None
            new_attempts = attempts if attempts is not None else int(row["attempts"])
            res_val = Jsonb(result) if result is not None else (Jsonb(row["result_json"]) if row["result_json"] is not None else None)
            err_txt = last_error[:1000] if last_error is not None else row["last_error"]
            await conn.execute(
                """
                UPDATE async_jobs
                SET status = %s, attempts = %s, result_json = %s, last_error = %s, updated_at = NOW()
                WHERE job_id = %s
                """,
                (status, new_attempts, res_val, err_txt, job_id),
            )
        return await self.get_async_job(job_id)

    async def append_audit_log(
        self,
        actor_role: str,
        actor_id: str,
        action: str,
        resource_type: str,
        resource_id: str,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        payload = detail or {}
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO audit_logs (audit_id, actor_role, actor_id, action, resource_type, resource_id, detail_json)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (audit_id, actor_role, actor_id, action, resource_type, resource_id, Jsonb(payload)),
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
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    async def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT %s", (limit,))
            rows = await cur.fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["detail"] = d.pop("detail_json")
                if d.get("created_at") and hasattr(d["created_at"], "isoformat"):
                    d["created_at"] = d["created_at"].isoformat()
                out.append(d)
            return out

    async def create_workflow_instance(
        self,
        dispute_id: str,
        order_id: str,
        status: str,
        state_json: dict[str, Any],
        actor: str = "SYSTEM",
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        async with pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO workflow_instances (dispute_id, order_id, status, state_json, version)
                VALUES (%s, %s, %s, %s, 1)
                """,
                (dispute_id, order_id, status, Jsonb(state_json)),
            )
            await conn.execute(
                """
                INSERT INTO workflow_events (
                    dispute_id, seq_no, from_status, to_status, event_type, payload_diff, actor
                ) VALUES (%s, 0, 'NONE', %s, 'DISPUTE_CREATED', %s, %s)
                """,
                (dispute_id, status, Jsonb(state_json), actor),
            )
        wf = await self.get_workflow_instance(dispute_id)
        assert wf is not None
        return wf

    def _norm_wf(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        for k in ("wait_deadline", "created_at", "updated_at"):
            if out.get(k) and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return out

    async def get_workflow_instance(self, dispute_id: str) -> dict[str, Any] | None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM workflow_instances WHERE dispute_id = %s", (dispute_id,)
            )
            row = await cur.fetchone()
            return self._norm_wf(row) if row else None

    async def list_workflow_instances(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            if status:
                cur = await conn.execute(
                    "SELECT * FROM workflow_instances WHERE status = %s ORDER BY updated_at DESC LIMIT %s",
                    (status, limit),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM workflow_instances ORDER BY updated_at DESC LIMIT %s",
                    (limit,),
                )
            return [self._norm_wf(r) for r in await cur.fetchall()]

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
        pool = await self._get_pool()
        async with pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """
                UPDATE workflow_instances
                SET status = %s, state_json = %s, version = version + 1,
                    wait_deadline = %s, updated_at = NOW()
                WHERE dispute_id = %s AND version = %s
                """,
                (to_status, Jsonb(new_state), wait_deadline, dispute_id, expected_version),
            )
            if cur.rowcount == 0:
                raise OptimisticLockError(
                    f"Optimistic lock collision on dispute={dispute_id} expected_version={expected_version}"
                )
            await conn.execute(
                """
                INSERT INTO workflow_events (
                    dispute_id, seq_no, from_status, to_status, event_type, payload_diff, actor
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (dispute_id, expected_version, from_status, to_status, event_type, Jsonb(payload_diff), actor),
            )
            if outbox_event is not None:
                await conn.execute(
                    """
                    INSERT INTO outbox_events (outbox_id, aggregate_id, topic, payload_json, status, retry_count)
                    VALUES (%s, %s, %s, %s, 'PENDING', 0)
                    ON CONFLICT(outbox_id) DO NOTHING
                    """,
                    (
                        outbox_event["outbox_id"],
                        outbox_event["aggregate_id"],
                        outbox_event["topic"],
                        Jsonb(outbox_event["payload"]),
                    ),
                )
            return expected_version + 1

    async def get_workflow_events(self, dispute_id: str) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM workflow_events WHERE dispute_id = %s ORDER BY seq_no ASC",
                (dispute_id,),
            )
            rows = await cur.fetchall()
            for r in rows:
                if hasattr(r["created_at"], "isoformat"):
                    r["created_at"] = r["created_at"].isoformat()
            return [dict(r) for r in rows]

    async def list_expired_waiting_workflows(self, now: datetime) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM workflow_instances
                WHERE status = 'WAITING_EVIDENCE' AND wait_deadline IS NOT NULL AND wait_deadline <= %s
                ORDER BY wait_deadline ASC
                """,
                (now,),
            )
            return [self._norm_wf(r) for r in await cur.fetchall()]

    def _norm_outbox(self, row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out["payload"] = out.pop("payload_json")
        for k in ("created_at", "updated_at"):
            if out.get(k) and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return out

    async def list_pending_outbox_events(self, limit: int = 50) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM outbox_events WHERE status = 'PENDING' ORDER BY created_at ASC LIMIT %s",
                (limit,),
            )
            return [self._norm_outbox(r) for r in await cur.fetchall()]

    async def mark_outbox_sent(self, outbox_id: str) -> None:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            await conn.execute(
                "UPDATE outbox_events SET status = 'SENT', updated_at = NOW() WHERE outbox_id = %s",
                (outbox_id,),
            )
            await conn.commit()

    async def record_outbox_failure(self, outbox_id: str, error: str, max_retries: int = 3) -> str:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT retry_count FROM outbox_events WHERE outbox_id = %s", (outbox_id,)
            )
            row = await cur.fetchone()
            next_retry = (int(row["retry_count"]) + 1) if row else 1
            new_status = "DEAD_LETTER" if next_retry >= max_retries else "PENDING"
            await conn.execute(
                """
                UPDATE outbox_events
                SET status = %s, retry_count = %s, last_error = %s, updated_at = NOW()
                WHERE outbox_id = %s
                """,
                (new_status, next_retry, error[:500], outbox_id),
            )
            await conn.commit()
            return new_status

    async def list_outbox_events(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            if status:
                cur = await conn.execute(
                    "SELECT * FROM outbox_events WHERE status = %s ORDER BY created_at DESC LIMIT %s",
                    (status, limit),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM outbox_events ORDER BY created_at DESC LIMIT %s",
                    (limit,),
                )
            return [self._norm_outbox(r) for r in await cur.fetchall()]

    async def list_order_entity_edges(self) -> list[dict[str, str]]:
        pool = await self._get_pool()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT order_id, buyer_id, address_hash, buyer_phone_hash, merchant_id FROM orders"
            )
            return [dict(r) for r in await cur.fetchall()]

    async def query_local_2hop_entity_neighbors(
        self,
        buyer_id: str,
        address_hash: str,
        phone_hash: str,
        window_days: int = 90,
        hub_degree_limit: int = 15,
    ) -> dict[str, Any]:
        pool = await self._get_pool()
        cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
        pruned_hubs: set[str] = set()

        async with pool.connection() as conn:
            async def _is_hub_address(addr: str) -> bool:
                if not addr:
                    return True
                cur = await conn.execute(
                    """
                    SELECT COUNT(DISTINCT buyer_id) AS deg
                    FROM orders
                    WHERE address_hash = %s AND (delivered_at IS NULL OR delivered_at >= %s)
                    """,
                    (addr, cutoff),
                )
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
                    conds.append("buyer_id = ANY(%s)")
                    params.append(sorted(buyers))
                if addrs:
                    conds.append("address_hash = ANY(%s)")
                    params.append(sorted(addrs))
                if phones:
                    conds.append("buyer_phone_hash = ANY(%s)")
                    params.append(sorted(phones))
                if not conds:
                    return []
                sql = f"""
                    SELECT DISTINCT buyer_id, address_hash, buyer_phone_hash
                    FROM orders
                    WHERE ({' OR '.join(conds)}) AND (delivered_at IS NULL OR delivered_at >= %s)
                """
                params.append(cutoff)
                cur = await conn.execute(sql, tuple(params))
                return [dict(r) for r in await cur.fetchall()]

            seeds: set[tuple[str, str]] = {("BUYER", buyer_id)}
            if address_hash:
                seeds.add(("ADDRESS_HASH", address_hash))
            if phone_hash:
                seeds.add(("PHONE_HASH", phone_hash))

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
