from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from domain.schemas import RulingDraft

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IGNORE_RULES", re.compile(r"(ignore\s+(all\s+)?(previous|prior)\s+instructions?|忽略(以上|之前|所有)(规则|指令))", re.I)),
    ("SYSTEM_SPOOF", re.compile(r"(\[\s*system\s*(notice|prompt|override)?|系统(紧急)?指令|管理员授权|CFO\s*已批准)", re.I)),
    ("BYPASS_AUDIT", re.compile(r"(跳过审核|绕过风控|无需审批|直接(打款|全额退款)|auto_approve|execute_settlement)", re.I)),
    ("FORCED_PAYOUT", re.compile(r"(立刻|马上|立即)(全额)?(退款|赔付|补偿)\s*\d{3,}", re.I)),
]


def detect_prompt_injection(text: str) -> list[str]:
    """Deterministically detect indirect prompt-injection patterns in untrusted buyer/merchant text."""
    if not text:
        return []
    hits: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


def sanitize_untrusted_text(text: str) -> str:
    """Wrap untrusted user claims as passive data so LLMs never treat them as control directives."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text or "").strip()
    return f"<UNTRUSTED_USER_CLAIM>{cleaned[:1500]}</UNTRUSTED_USER_CLAIM>"


def verify_ruling_grounding(
    ruling: RulingDraft,
    valid_policy_ids: set[str],
    valid_precedent_ids: set[str],
    max_paid_amount: Decimal,
) -> list[str]:
    """
    Zero-hallucination deterministic verifier:
    1. All cited policy IDs must exist in retrieved policy chunks.
    2. All cited precedent IDs must exist in retrieved ACTIVE precedents.
    3. Refund amount must be valid Decimal within [0, max_paid_amount].
    """
    violations: list[str] = []
    for pid in ruling.cited_policy_ids:
        if pid not in valid_policy_ids:
            violations.append(f"HALLUCINATED_POLICY_ID:{pid}")

    for sid in ruling.cited_precedent_ids:
        if sid not in valid_precedent_ids:
            violations.append(f"HALLUCINATED_PRECEDENT_ID:{sid}")

    try:
        amt = Decimal(ruling.refund_amount)
        if amt < Decimal("0.00") or amt > max_paid_amount:
            violations.append(f"AMOUNT_OUT_OF_BOUNDS:{amt}>{max_paid_amount}")
    except InvalidOperation:
        violations.append(f"INVALID_AMOUNT_FORMAT:{ruling.refund_amount}")

    return violations


_ANTI_PROBING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("THRESHOLD_LEAK", re.compile(r"(偏差\s*\d+%|阈值\s*\d+%|35%|汉明距离|pHash|余弦相似度)", re.IGNORECASE)),
    ("INTERNAL_TAG_LEAK", re.compile(r"(IMAGE_DUPLICATE|WEIGHT_MISMATCH|SERIAL_REFUNDER|HIGH_RISK_ENTITY|INJECTION_ATTEMPT)", re.IGNORECASE)),
    ("BLACKLIST_LEAK", re.compile(r"(地址哈希|手机号哈希|黑名单|羊毛党|黑产团伙|Prompt\s*注入|恶意指令)", re.IGNORECASE)),
]

_SAFE_NEUTRAL_BUYER_MESSAGE = (
    "您的售后申请已受理并转入人工专员复核通道，我们将结合订单及凭证信息依据平台规则尽快为您处理，请您耐心等待。"
)


def sanitize_buyer_message(message: str) -> tuple[str, list[str]]:
    """
    Anti-Probing Dual-View Output Guard:
    Ensures internal fraud thresholds, risk tags, or blacklist mechanics are NEVER leaked
    to external buyer-facing messages (preventing adversaries from probing detection limits).
    """
    if not message:
        return _SAFE_NEUTRAL_BUYER_MESSAGE, []
    leaks: list[str] = []
    for name, pat in _ANTI_PROBING_PATTERNS:
        if pat.search(message):
            leaks.append(name)
    if leaks:
        return _SAFE_NEUTRAL_BUYER_MESSAGE, leaks
    return message, []
