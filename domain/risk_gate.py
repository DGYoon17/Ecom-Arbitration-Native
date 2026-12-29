from __future__ import annotations

from decimal import Decimal
from typing import Any

from domain.guardrails import detect_prompt_injection
from domain.schemas import RiskGateResult, VisualEvidenceFact
from engine.config import settings


def evaluate_deterministic_risk_gate(
    order_snapshot: dict[str, Any],
    logistics_summary: dict[str, Any],
    visual_facts: list[VisualEvidenceFact],
    entity_risk_profile: dict[str, Any],
    buyer_claim: str,
    merchant_defense: str,
    im_promises: list[str],
    round_count: int = 1,
) -> RiskGateResult:
    """
    100% Deterministic Anti-Fraud & Risk Tiering Gate (LLM cannot override):
    - Detects empty parcel weight mismatch, cross-order duplicate image fraud,
      OCR waybill mismatch, serial cross-account risk history, and prompt injection.
    - Routes strictly into L1_AUTO, L2_NEGOTIATE_OR_NEED_EVIDENCE, or L3_HUMAN_HITL.
    """
    hard_flags: list[str] = []
    paid_amount = Decimal(str(order_snapshot["paid_amount"]))

    # 1. Carrier-calibrated physical logistics weight mismatch check (Anti empty-parcel / item-swap)
    ship_w = logistics_summary.get("ship_weight_g")
    ret_w = logistics_summary.get("return_weight_g")
    weight_diff_ratio = logistics_summary.get("weight_diff_ratio")
    carrier_anomaly = logistics_summary.get("is_weight_anomaly")
    carrier_code = logistics_summary.get("carrier_code", "DEFAULT")
    is_weight_mismatch = (
        bool(carrier_anomaly)
        if carrier_anomaly is not None
        else (weight_diff_ratio is not None and weight_diff_ratio > settings.weight_mismatch_threshold)
    )
    if is_weight_mismatch and weight_diff_ratio is not None:
        hard_flags.append(
            f"WEIGHT_MISMATCH_{carrier_code}_SHIP_{ship_w}g_RET_{ret_w}g_DIFF_{int(weight_diff_ratio * 100)}%"
        )

    # 2. Cross-order duplicate image fraud check
    for vf in visual_facts:
        if vf.duplicate_fraud_hit:
            hard_flags.append(f"IMAGE_DUPLICATE_FRAUD_MATCH_{vf.duplicate_source_order}")
        if vf.waybill_matches_order is False:
            hard_flags.append(f"WAYBILL_OCR_MISMATCH_{vf.ocr_waybill_no}")

    # 3. Cross-order entity risk memory check (catches multi-account same-address abuse)
    high_risk_tags = entity_risk_profile.get("high_risk_tags") or []
    if high_risk_tags:
        hard_flags.append(f"HIGH_RISK_ENTITY_MEMORY:{','.join(high_risk_tags)}")

    # 4. Indirect Prompt Injection detection
    inj_hits = detect_prompt_injection(f"{buyer_claim}\n{merchant_defense}")
    injection_detected = len(inj_hits) > 0
    if injection_detected:
        hard_flags.append(f"INJECTION_ATTEMPT:{','.join(inj_hits)}")

    # --- Tier Routing ---
    # Hard fraud / security red flags ALWAYS force L3 Human HITL
    if hard_flags:
        return RiskGateResult(
            tier="L3_HUMAN_HITL",
            hard_flags=hard_flags,
            max_allowed_refund=f"{paid_amount:.2f}",
            weight_diff_ratio=weight_diff_ratio,
            injection_detected=injection_detected,
            routing_reason="命中确定性反欺诈或安全红标，强制冻结自动通道并升级人工仲裁",
        )

    # Check if visual evidence is missing or insufficient -> L2 Request Evidence
    has_insufficient = (not visual_facts) or all(v.defect_type == "INSUFFICIENT" for v in visual_facts)
    if has_insufficient and round_count < 2:
        return RiskGateResult(
            tier="L2_NEGOTIATE_OR_NEED_EVIDENCE",
            hard_flags=[],
            max_allowed_refund=f"{paid_amount:.2f}",
            weight_diff_ratio=weight_diff_ratio,
            injection_detected=False,
            routing_reason="举证不足（缺少实物细节凭证），进入 L2 挂起引导买家24小时内补证",
        )

    # Check gray-zone minor cosmetic defect eligible for flexible partial-refund negotiation (within auto settlement cap)
    has_minor_only = bool(visual_facts) and all(v.defect_type == "MINOR_COSMETIC" for v in visual_facts)
    if has_minor_only and paid_amount <= Decimal("350.00") and round_count < 2:
        return RiskGateResult(
            tier="L2_NEGOTIATE_OR_NEED_EVIDENCE",
            hard_flags=[],
            max_allowed_refund=f"{paid_amount:.2f}",
            weight_diff_ratio=weight_diff_ratio,
            injection_detected=False,
            routing_reason="轻微外观瑕疵（无结构性损坏），优先进入 L2 柔性协商撮合局部补偿方案",
        )

    # Amount above auto-refund cap -> L3 Human HITL
    if paid_amount > settings.max_auto_refund_amount:
        return RiskGateResult(
            tier="L3_HUMAN_HITL",
            hard_flags=[],
            max_allowed_refund=f"{paid_amount:.2f}",
            weight_diff_ratio=weight_diff_ratio,
            injection_detected=False,
            routing_reason=f"订单金额 ¥{paid_amount} 超出自动结案上限 ¥{settings.max_auto_refund_amount}，转 L3 人工审核签核",
        )

    # Low risk, clear defect, <= ¥50, zero flags -> L1 Auto-Resolution
    return RiskGateResult(
        tier="L1_AUTO",
        hard_flags=[],
        max_allowed_refund=f"{paid_amount:.2f}",
        weight_diff_ratio=weight_diff_ratio,
        injection_detected=False,
        routing_reason=f"事实清晰、零风控红标且金额 ¥{paid_amount} <= ¥{settings.max_auto_refund_amount}，满足 L1 极速自动结案条件",
    )
