from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from engine.config import settings


@dataclass
class MediationPolicy:
    initial_offer: Decimal
    max_authorized_offer: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "initial_offer": f"{self.initial_offer:.2f}",
            "max_authorized_offer": f"{self.max_authorized_offer:.2f}",
        }


@dataclass
class MediationDecision:
    outcome: Literal["ACCEPT_AND_SETTLE", "COUNTER_FINAL", "ESCALATE_HITL"]
    offer_amount: Decimal
    buyer_message: str


def compute_mediation_envelope(paid_amount: Decimal, shipping_fee: Decimal) -> MediationPolicy:
    """
    Calculate merchant's dynamic concession floor & ceiling based on reverse shipping cost
    and order value, strictly capped by MAX_AUTO_REFUND_AMOUNT so agreed settlements remain safe.
    """
    cap = min(settings.max_auto_refund_amount, paid_amount)
    initial = min(max(Decimal("15.00"), (paid_amount * Decimal("0.10")).quantize(Decimal("0.01"))), cap)
    ceiling = min(
        max(shipping_fee + Decimal("22.00"), (paid_amount * Decimal("0.16")).quantize(Decimal("0.01"))),
        cap,
    )
    if ceiling < initial:
        ceiling = initial
    return MediationPolicy(initial_offer=initial, max_authorized_offer=ceiling)


def evaluate_buyer_counter_offer(
    counter_amount_str: str,
    policy: MediationPolicy,
    mediation_round: int,
) -> MediationDecision:
    """Evaluate buyer counter-offer within merchant authorized ceiling (up to 2 rounds)."""
    try:
        counter = Decimal(counter_amount_str).quantize(Decimal("0.01"))
    except InvalidOperation:
        return MediationDecision(
            outcome="ESCALATE_HITL",
            offer_amount=Decimal("0.00"),
            buyer_message="报价格式无法识别，已为您转接人工售后专员协助处理。",
        )

    if Decimal("0.00") < counter <= policy.max_authorized_offer:
        return MediationDecision(
            outcome="ACCEPT_AND_SETTLE",
            offer_amount=counter,
            buyer_message=f"已接受您的协商方案！系统正为您极速办理部分补偿 ¥{counter:.2f}（无需退回商品）。",
        )

    if mediation_round < 2 and counter > policy.max_authorized_offer:
        return MediationDecision(
            outcome="COUNTER_FINAL",
            offer_amount=policy.max_authorized_offer,
            buyer_message=(
                f"非常理解您的诉求，经核实商家最高可授权保留商品补偿 ¥{policy.max_authorized_offer:.2f}。"
                f"如您接受该最终方案将立即到账；如不接受可点击拒绝，我们将为您安排人工专员处理退货退款。"
            ),
        )

    return MediationDecision(
        outcome="ESCALATE_HITL",
        offer_amount=Decimal("0.00"),
        buyer_message="双方协商金额分歧较大，已为您升级资深人工仲裁专员介入裁决。",
    )
