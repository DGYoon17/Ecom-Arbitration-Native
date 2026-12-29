from __future__ import annotations

import logging
import secrets
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_WEAK_SECRET_SENTINELS = {
    "",
    "changeme",
    "secret",
    "password",
    "your-api-key-here",
    "dev-rbac-secret-2026",
    "internal-mcp-token-2026",
    "replace-with-strong-hmac-secret-in-prod-2026",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment Mode ("production" enforces fail-fast secret & CORS & RBAC checks)
    app_env: Literal["dev", "staging", "production"] = "dev"

    # Storage & Queue
    storage_backend: Literal["postgres", "sqlite"] = "sqlite"
    sqlite_path: str = "./storage/arbitration_local.db"
    database_url: str = "postgresql://admin:arbitration_pass@localhost:5432/arbitration_db"

    queue_backend: Literal["inprocess", "arq"] = "inprocess"
    redis_url: str = "redis://localhost:6379/0"

    # MCP
    mcp_transport_mode: Literal["inprocess", "http"] = "inprocess"
    mcp_readonly_url: str = "http://localhost:8101/mcp"
    mcp_settlement_url: str = "http://localhost:8102/mcp"

    # Security & Financial Hard Guardrails (NO hardcoded weak production secrets!)
    rbac_enforced: bool = True
    rbac_api_secret: str = ""
    settlement_signing_secret: str = ""
    mcp_internal_token: str = ""
    payment_webhook_secret: str = ""
    approval_token_ttl_sec: int = 300
    mcp_call_timeout_sec: float = 8.0
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )
    pii_masking_enabled: bool = True
    max_auto_refund_amount: Decimal = Decimal("50.00")
    weight_mismatch_threshold: float = 0.35
    phash_hamming_threshold: int = 6
    clip_similarity_threshold: float = 0.94

    # Shadow / Canary Rollout Controls
    shadow_mode_enabled: bool = False
    canary_auto_settle_ratio: float = Field(default=1.0, ge=0.0, le=1.0)

    # Data Retention & Compliance Boundaries (days)
    entity_memory_retention_days: int = 180
    ledger_retention_days: int = 1825  # Statutory 5-year financial ledger retention
    session_ttl_minutes: int = 15

    # LLM / VLM / Embedding (supports unified or per-capability provider routing)
    mock_llm: bool = True
    llm_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    fast_model: str = "qwen-turbo"
    reasoning_model: str = "qwen-plus"

    # Optional dedicated Vision (VLM) provider override (falls back to llm_api_key / llm_base_url)
    vision_api_key: str = ""
    vision_base_url: str = ""
    vision_model: str = "qwen-vl-max"

    # Optional dedicated Embedding provider override (falls back to llm_api_key / llm_base_url)
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 256

    # Optional dedicated Cross-Encoder Rerank API (e.g. SiliconFlow / DashScope BGE-Reranker)
    rerank_api_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # Paths & API
    image_storage_dir: str = "./storage/images"
    tool_spill_dir: str = "./storage/tool_spill"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    # Observability
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3001"
    otel_enabled: bool = False
    otel_service_name: str = "ecom-arbitration-native"

    @model_validator(mode="after")
    def _validate_and_initialize_secrets(self) -> "Settings":
        secret_fields = (
            "rbac_api_secret",
            "settlement_signing_secret",
            "mcp_internal_token",
            "payment_webhook_secret",
        )
        if self.app_env == "production":
            if not self.rbac_enforced:
                raise ValueError("SECURITY_MISCONFIG: RBAC_ENFORCED must be true in production")
            if "*" in self.cors_allowed_origins:
                raise ValueError("SECURITY_MISCONFIG: wildcard '*' CORS origin is forbidden in production")
            for field_name in secret_fields:
                val = (getattr(self, field_name) or "").strip()
                if val in _WEAK_SECRET_SENTINELS or len(val) < 24:
                    raise ValueError(
                        f"SECURITY_MISCONFIG: {field_name.upper()} must be explicitly set (>=24 strong chars) in production"
                    )
        else:
            # In dev/staging, auto-generate ephemeral per-process CSPRNG secrets when unset (no static weak defaults)
            for field_name in secret_fields:
                val = (getattr(self, field_name) or "").strip()
                if not val:
                    ephemeral = secrets.token_urlsafe(32)
                    object.__setattr__(self, field_name, ephemeral)
                    logger.warning(
                        "Generated ephemeral dev secret for %s (set env var explicitly in staging/prod)",
                        field_name.upper(),
                    )
        return self

    def ensure_dirs(self) -> None:
        Path(self.image_storage_dir).mkdir(parents=True, exist_ok=True)
        Path(self.tool_spill_dir).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
