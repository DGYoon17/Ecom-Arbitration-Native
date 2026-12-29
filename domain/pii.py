from __future__ import annotations

import re
from typing import Any

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IDCARD", re.compile(r"\b[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b")),
    ("PHONE", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("BANKCARD", re.compile(r"(?<!\d)\d{16,19}(?!\d)")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ADDRESS", re.compile(r"[\u4e00-\u9fa5]{2,8}(?:省|市|区|县)[\u4e00-\u9fa50-9A-Za-z\-]{4,28}(?:室|号|栋|幢|单元)")),
]


def mask_pii_text(text: str) -> tuple[str, dict[str, str]]:
    """Mask sensitive Chinese PII before outbound calls to external cloud LLM/VLM providers."""
    if not text:
        return text, {}
    redacted = text
    mapping: dict[str, str] = {}
    counters: dict[str, int] = {}

    for label, pattern in _PII_PATTERNS:
        def _repl(match: re.Match[str], _label: str = label) -> str:
            val = match.group(0)
            for placeholder, orig in mapping.items():
                if orig == val:
                    return placeholder
            counters[_label] = counters.get(_label, 0) + 1
            token = f"<{_label}_{counters[_label]}>"
            mapping[token] = val
            return token

        redacted = pattern.sub(_repl, redacted)
    return redacted, mapping


def mask_messages_pii(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Apply PII masking across outbound chat completion messages without mutating caller list."""
    masked_list: list[dict[str, Any]] = []
    all_map: dict[str, str] = {}
    for m in messages:
        copied = dict(m)
        content = copied.get("content")
        if isinstance(content, str):
            redacted, sub_map = mask_pii_text(content)
            copied["content"] = redacted
            all_map.update(sub_map)
        masked_list.append(copied)
    return masked_list, all_map
