from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from domain.pii import mask_pii_text
from engine.config import settings

_SAFE_SPILL_ID_RE = re.compile(r"^spill_[a-f0-9]{10}\.json$")


class ContextBudgetManager:
    """
    Explicit Context Engineering manager (V3):
    - Spills oversized tool payloads to disk (with PII masking) and returns compact summary + spill_id.
    - Supports safe paginated read-back via read_spill_slice() (eliminates one-way spill black hole).
    - Supports TTL cleanup via cleanup_expired_spills() to prevent disk bloat & PII retention.
    - Compacts older tool messages when estimated context exceeds budget limit.
    """

    def __init__(self, spill_dir: str | None = None) -> None:
        self.spill_dir = Path(spill_dir or settings.tool_spill_dir)
        self.spill_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def estimate_tokens(messages: list[dict[str, Any]]) -> int:
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
        return max(total_chars // 3, 1)

    def truncate_tool_output(self, payload: Any, max_chars: int = 1500) -> dict[str, Any]:
        serialized = json.dumps(payload, ensure_ascii=False)
        if len(serialized) <= max_chars:
            return payload if isinstance(payload, dict) else {"value": payload}

        if settings.pii_masking_enabled:
            serialized, _ = mask_pii_text(serialized)

        spill_id = f"spill_{uuid.uuid4().hex[:10]}.json"
        spill_path = self.spill_dir / spill_id
        spill_path.write_text(serialized, encoding="utf-8")
        return {
            "truncated": True,
            "original_chars": len(serialized),
            "spill_id": spill_id,
            "spill_file_ref": str(spill_path),
            "read_hint": "可调用只读工具 read_spill_slice(spill_id, offset, limit) 分页回读完整内容",
            "preview": serialized[: max_chars - 200] + "...[已落盘截断]",
        }

    def read_spill_slice(self, spill_id: str, offset: int = 0, limit: int = 1200) -> dict[str, Any]:
        """Safely read a bounded character slice from a previously spilled tool payload."""
        if not _SAFE_SPILL_ID_RE.match(spill_id or ""):
            return {"found": False, "error": "INVALID_SPILL_ID"}
        target = (self.spill_dir / spill_id).resolve()
        if target.parent != self.spill_dir.resolve() or not target.exists():
            return {"found": False, "error": "SPILL_NOT_FOUND"}

        safe_offset = max(int(offset), 0)
        safe_limit = min(max(int(limit), 100), 4000)
        text = target.read_text(encoding="utf-8")
        chunk = text[safe_offset : safe_offset + safe_limit]
        next_offset = safe_offset + len(chunk)
        return {
            "found": True,
            "spill_id": spill_id,
            "offset": safe_offset,
            "limit": safe_limit,
            "total_chars": len(text),
            "has_more": next_offset < len(text),
            "next_offset": next_offset if next_offset < len(text) else None,
            "content": chunk,
        }

    def cleanup_expired_spills(self, max_age_hours: int = 24) -> int:
        """Delete spill files older than max_age_hours to prevent disk bloat & PII retention."""
        if not self.spill_dir.exists():
            return 0
        cutoff_ts = time.time() - max(max_age_hours, 0) * 3600.0
        deleted = 0
        for p in self.spill_dir.glob("spill_*.json"):
            try:
                if p.stat().st_mtime <= cutoff_ts:
                    p.unlink(missing_ok=True)
                    deleted += 1
            except OSError:
                continue
        return deleted

    def compact_if_needed(self, messages: list[dict[str, Any]], token_limit: int = 6000) -> list[dict[str, Any]]:
        if self.estimate_tokens(messages) <= token_limit:
            return messages

        # Preserve system prompt (idx 0), initial user blackboard (idx 1), and last 4 turns
        if len(messages) <= 6:
            return messages

        head = messages[:2]
        middle = messages[2:-4]
        tail = messages[-4:]

        compacted_middle: list[dict[str, Any]] = []
        for m in middle:
            if m.get("role") == "tool":
                raw = str(m.get("content", ""))
                compacted_middle.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", ""),
                        "content": raw[:280] + ("...[早期工具输出已压缩]" if len(raw) > 280 else ""),
                    }
                )
            else:
                compacted_middle.append(m)
        return head + compacted_middle + tail
