-- ==============================================================================
-- E-commerce Arbitration Agent (Strategy 2) — PostgreSQL 16 + pgvector Schema
-- ==============================================================================
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Orders & Immutable Trade Snapshot
CREATE TABLE IF NOT EXISTS orders (
    order_id          VARCHAR(64) PRIMARY KEY,
    buyer_id          VARCHAR(64) NOT NULL,
    buyer_phone_hash  VARCHAR(64) NOT NULL,
    address_hash      VARCHAR(64) NOT NULL,
    merchant_id       VARCHAR(64) NOT NULL,
    category          VARCHAR(32) NOT NULL,      -- fresh | apparel | electronics | custom | general
    paid_amount       NUMERIC(10, 2) NOT NULL,
    shipping_fee      NUMERIC(10, 2) DEFAULT 0.00,
    has_return_insur  BOOLEAN DEFAULT FALSE,
    product_snapshot  JSONB NOT NULL,
    delivered_at      TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_orders_buyer ON orders (buyer_id);
CREATE INDEX IF NOT EXISTS idx_orders_address ON orders (address_hash);
CREATE INDEX IF NOT EXISTS idx_orders_phone ON orders (buyer_phone_hash);
CREATE INDEX IF NOT EXISTS idx_orders_merchant ON orders (merchant_id);

-- 2. Logistics & Physical Weight Records (Anti empty-parcel / item-swap gate)
CREATE TABLE IF NOT EXISTS logistics_records (
    waybill_no        VARCHAR(64) PRIMARY KEY,
    order_id          VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    direction         VARCHAR(16) NOT NULL,      -- OUTBOUND | RETURN
    weight_grams      INTEGER NOT NULL,
    tracking_events   JSONB NOT NULL DEFAULT '[]'::jsonb,
    signed_at         TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_logistics_order ON logistics_records (order_id, direction);

-- 3. In-Platform IM Messages (Detect merchant promises)
CREATE TABLE IF NOT EXISTS im_messages (
    message_id        BIGSERIAL PRIMARY KEY,
    order_id          VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    sender_role       VARCHAR(16) NOT NULL,      -- BUYER | MERCHANT
    content           TEXT NOT NULL,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_im_order ON im_messages (order_id, created_at);

-- 4. Platform Knowledge Base Chunks (Parent-Child Hierarchical + jieba tsvector + pgvector hybrid RAG)
CREATE TABLE IF NOT EXISTS policy_chunks (
    clause_id         VARCHAR(64) PRIMARY KEY,
    category          VARCHAR(32) NOT NULL,      -- fresh | apparel | electronics | cosmetics | home_appliance | jewelry_luxury | mother_baby | custom | general
    doc_type          VARCHAR(24) NOT NULL DEFAULT 'policy', -- policy | sop | case_study
    policy_version    VARCHAR(32) NOT NULL,      -- e.g. fresh_v1.0
    parent_id         VARCHAR(64) NOT NULL DEFAULT '',
    parent_title      VARCHAR(256) NOT NULL DEFAULT '',
    parent_context    TEXT NOT NULL DEFAULT '',
    source_file       VARCHAR(256) NOT NULL DEFAULT '',
    title             VARCHAR(256) NOT NULL,
    content           TEXT NOT NULL,
    tokenized_content TEXT NOT NULL,             -- jieba space-separated tokens for PG simple tsvector
    tsv               TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', tokenized_content)) STORED,
    embedding         VECTOR(256) NOT NULL,
    is_active         BOOLEAN DEFAULT TRUE,
    effective_from    TIMESTAMPTZ DEFAULT NOW(),
    effective_to      TIMESTAMPTZ,
    approved_by       VARCHAR(64) NOT NULL DEFAULT 'POLICY_SEED_ADMIN',
    updated_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_policy_tsv ON policy_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_policy_cat_ver ON policy_chunks (category, is_active, doc_type, policy_version);
CREATE INDEX IF NOT EXISTS idx_policy_emb_hnsw ON policy_chunks USING hnsw (embedding vector_cosine_ops);

-- 5. Historical Evidence Image Fingerprints (pHash + Visual Embedding Fraud Dedup)
CREATE TABLE IF NOT EXISTS evidence_image_fingerprints (
    image_id          VARCHAR(64) PRIMARY KEY,
    dispute_id        VARCHAR(64) NOT NULL,
    order_id          VARCHAR(64) NOT NULL,
    buyer_id          VARCHAR(64) NOT NULL,
    file_path         TEXT NOT NULL,
    phash             VARCHAR(64) NOT NULL,
    visual_embedding  VECTOR(64) NOT NULL,
    metadata_json     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_img_phash ON evidence_image_fingerprints (phash);

-- 6. Cross-Order Entity Risk Memories (Bi-Temporal Version Chain + Per-Event Decay + Dispute Idempotency)
CREATE TABLE IF NOT EXISTS entity_risk_memories (
    memory_id               VARCHAR(64) PRIMARY KEY,
    entity_type             VARCHAR(24) NOT NULL,      -- BUYER | MERCHANT | ADDRESS_HASH | PHONE_HASH
    entity_id               VARCHAR(64) NOT NULL,
    fact_summary            TEXT NOT NULL,
    risk_tag                VARCHAR(32) NOT NULL,      -- SERIAL_REFUNDER | IMAGE_FRAUD | EMPTY_PARCEL | INJECTION_ATTEMPT | BAD_MERCHANT | NORMAL_RETURN
    occurrence_count        INTEGER NOT NULL DEFAULT 1,
    salience                DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    decay_lambda            DOUBLE PRECISION NOT NULL DEFAULT 0.05,
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    archived                BOOLEAN NOT NULL DEFAULT FALSE,
    valid_from              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_to                TIMESTAMPTZ,
    supersedes_id           VARCHAR(64),
    invalidation_note       TEXT,
    event_timestamps_json   JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_dispute_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding               VECTOR(256)
);
CREATE INDEX IF NOT EXISTS idx_entity_mem_lookup ON entity_risk_memories (entity_type, entity_id, is_active);

-- 7. Case Precedent Procedural Memories (CANDIDATE | CONFLICT_REVIEW -> ACTIVE -> STALE | SUSPENDED | REJECTED)
CREATE TABLE IF NOT EXISTS precedent_skills (
    skill_id                VARCHAR(64) PRIMARY KEY,
    category                VARCHAR(32) NOT NULL,
    dispute_type            VARCHAR(32) NOT NULL,
    trigger_condition       TEXT NOT NULL,
    ruling_guideline        TEXT NOT NULL,
    tokenized_text          TEXT NOT NULL,
    tsv                     TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', tokenized_text)) STORED,
    source_policy_ver       VARCHAR(32) NOT NULL,
    source_dispute_id       VARCHAR(64),
    source_clause_ids_json  JSONB NOT NULL DEFAULT '[]'::jsonb,
    support_count           INTEGER NOT NULL DEFAULT 1,
    hit_count               INTEGER NOT NULL DEFAULT 0,
    accepted_count          INTEGER NOT NULL DEFAULT 0,
    overridden_count        INTEGER NOT NULL DEFAULT 0,
    conflict_with_skill_id  VARCHAR(64),
    status                  VARCHAR(24) NOT NULL DEFAULT 'CANDIDATE',
    embedding               VECTOR(256) NOT NULL,
    created_at              TIMESTAMPTZ DEFAULT NOW(),
    updated_at              TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_precedent_cat_status ON precedent_skills (category, status);
CREATE INDEX IF NOT EXISTS idx_precedent_tsv ON precedent_skills USING GIN (tsv);

-- 7b. Lightweight Front-Door Multi-Turn Session Slot Memory (TTL-scoped)
CREATE TABLE IF NOT EXISTS frontdoor_sessions (
    session_id         VARCHAR(64) PRIMARY KEY,
    buyer_id           VARCHAR(64),
    pending_intent     VARCHAR(64),
    pending_message    TEXT,
    collected_slots    JSONB NOT NULL DEFAULT '{}'::jsonb,
    turn_history       JSONB NOT NULL DEFAULT '[]'::jsonb,
    expires_at         TIMESTAMPTZ NOT NULL,
    updated_at         TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_frontdoor_sessions_exp ON frontdoor_sessions (expires_at);

-- 8. Settlement Ledger (Strict Idempotency Key + External Payment ID + Reconciliation Trail)
CREATE TABLE IF NOT EXISTS settlement_ledger (
    idempotency_key       VARCHAR(128) PRIMARY KEY,
    dispute_id            VARCHAR(64) NOT NULL,
    order_id              VARCHAR(64) NOT NULL,
    action_type           VARCHAR(32) NOT NULL,      -- FULL_REFUND | PARTIAL_REFUND | RETURN_REFUND | COUPON | REJECT
    amount                NUMERIC(10, 2) NOT NULL CHECK (amount >= 0),
    shipping_payer        VARCHAR(24) DEFAULT 'NONE',
    approved_by           VARCHAR(64) NOT NULL,
    approval_sig          VARCHAR(256),
    external_payment_id   VARCHAR(128),
    reconciliation_status VARCHAR(32) NOT NULL DEFAULT 'PENDING_CALLBACK', -- PENDING_CALLBACK | RECONCILED | MISMATCH
    reconciled_at         TIMESTAMPTZ,
    created_at            TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_ledger_dispute ON settlement_ledger (dispute_id);
CREATE INDEX IF NOT EXISTS idx_ledger_order ON settlement_ledger (order_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ledger_ext_pay ON settlement_ledger (external_payment_id) WHERE external_payment_id IS NOT NULL;

-- 9. Durable FSM Workflow Instances (Optimistic Locking via version)
CREATE TABLE IF NOT EXISTS workflow_instances (
    dispute_id        VARCHAR(64) PRIMARY KEY,
    order_id          VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    status            VARCHAR(32) NOT NULL,
    state_json        JSONB NOT NULL,
    version           INTEGER NOT NULL DEFAULT 1,
    wait_deadline     TIMESTAMPTZ,
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    updated_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_wf_waiting_deadline ON workflow_instances (status, wait_deadline)
    WHERE status IN ('WAITING_EVIDENCE');
CREATE INDEX IF NOT EXISTS idx_wf_status ON workflow_instances (status, updated_at DESC);

-- 10. Event Sourcing Log (Immutable Audit & Time-Travel Replay)
CREATE TABLE IF NOT EXISTS workflow_events (
    event_id          BIGSERIAL PRIMARY KEY,
    dispute_id        VARCHAR(64) NOT NULL REFERENCES workflow_instances(dispute_id),
    seq_no            INTEGER NOT NULL,
    from_status       VARCHAR(32) NOT NULL,
    to_status         VARCHAR(32) NOT NULL,
    event_type        VARCHAR(64) NOT NULL,
    payload_diff      JSONB NOT NULL,
    actor             VARCHAR(64) NOT NULL,
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (dispute_id, seq_no)
);
CREATE INDEX IF NOT EXISTS idx_events_dispute_seq ON workflow_events (dispute_id, seq_no);

-- 11. Transactional Outbox (Atomic event durability + Dead-Letter Queue)
CREATE TABLE IF NOT EXISTS outbox_events (
    outbox_id         VARCHAR(64) PRIMARY KEY,
    aggregate_id      VARCHAR(64) NOT NULL,
    topic             VARCHAR(64) NOT NULL,      -- CONSOLIDATE_DISPUTE
    payload_json      JSONB NOT NULL,
    status            VARCHAR(24) NOT NULL DEFAULT 'PENDING', -- PENDING | SENT | DEAD_LETTER
    retry_count       INTEGER NOT NULL DEFAULT 0,
    last_error        TEXT,
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    updated_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox_events (status, created_at)
    WHERE status = 'PENDING';

-- 11b. Durable Async Jobs Queue (Replaces bare asyncio.create_task with retry & status persistence)
CREATE TABLE IF NOT EXISTS async_jobs (
    job_id            VARCHAR(64) PRIMARY KEY,
    job_type          VARCHAR(64) NOT NULL,      -- START_DISPUTE
    aggregate_id      VARCHAR(64) NOT NULL,
    payload_json      JSONB NOT NULL,
    status            VARCHAR(24) NOT NULL DEFAULT 'QUEUED', -- QUEUED | RUNNING | RETRYING | SUCCEEDED | DEAD_LETTER
    attempts          INTEGER NOT NULL DEFAULT 0,
    max_retries       INTEGER NOT NULL DEFAULT 3,
    result_json       JSONB,
    last_error        TEXT,
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    updated_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_async_jobs_status ON async_jobs (status, created_at);

-- 11c. Immutable Governance & Compliance Audit Logs (RTBF, Policy Upgrades, HITL, Settlements)
CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id          VARCHAR(64) PRIMARY KEY,
    actor_role        VARCHAR(32) NOT NULL,
    actor_id          VARCHAR(64) NOT NULL,
    action            VARCHAR(64) NOT NULL,
    resource_type     VARCHAR(32) NOT NULL,
    resource_id       VARCHAR(64) NOT NULL,
    detail_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_audit_logs_created ON audit_logs (created_at DESC);

-- 12. Visual Embedding HNSW Index for Sub-Millisecond ANN Coarse Recall
CREATE INDEX IF NOT EXISTS idx_img_visual_hnsw ON evidence_image_fingerprints
    USING hnsw (visual_embedding vector_cosine_ops);

-- 13. Least-Privilege Database Roles for Physical Read/Write Isolation
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'arb_readonly_role') THEN
        CREATE ROLE arb_readonly_role LOGIN PASSWORD 'readonly_pass_2026';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'arb_settlement_role') THEN
        CREATE ROLE arb_settlement_role LOGIN PASSWORD 'settlement_pass_2026';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE arbitration_db TO arb_readonly_role, arb_settlement_role;
GRANT USAGE ON SCHEMA public TO arb_readonly_role, arb_settlement_role;
GRANT SELECT ON orders, logistics_records, im_messages, policy_chunks,
                evidence_image_fingerprints, entity_risk_memories, precedent_skills
    TO arb_readonly_role;
GRANT SELECT ON orders TO arb_settlement_role;
GRANT SELECT, INSERT ON settlement_ledger TO arb_settlement_role;
