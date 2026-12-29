from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class VisualEvidenceFact(BaseModel):
    image_id: str
    file_path: str = ""
    ocr_waybill_no: str | None = None
    waybill_matches_order: bool | None = None
    ocr_expiry_date: str | None = None
    defect_type: Literal["NONE", "MINOR_COSMETIC", "SEVERE_DAMAGE", "EXPIRED", "WRONG_ITEM", "INSUFFICIENT"] = "NONE"
    tag_intact: bool | None = None
    evidence_desc: str = ""
    duplicate_fraud_hit: bool = False
    duplicate_hamming: int | None = None
    duplicate_cosine: float | None = None
    duplicate_source_image_id: str | None = None
    duplicate_source_dispute: str | None = None
    duplicate_source_order: str | None = None
    duplicate_source_path: str | None = None


class RiskGateResult(BaseModel):
    tier: Literal["L1_AUTO", "L2_NEGOTIATE_OR_NEED_EVIDENCE", "L3_HUMAN_HITL"]
    hard_flags: list[str] = Field(default_factory=list)
    max_allowed_refund: str
    weight_diff_ratio: float | None = None
    injection_detected: bool = False
    routing_reason: str = ""


class RulingDraft(BaseModel):
    recommended_action: Literal[
        "FULL_REFUND",
        "PARTIAL_REFUND",
        "RETURN_REFUND",
        "REQUEST_EVIDENCE",
        "NEGOTIATE_PARTIAL",
        "REJECT_CLAIM",
        "ESCALATE_HUMAN",
    ]
    refund_amount: str = Field(description="Decimal string, e.g. '39.90', must be <= order paid_amount")
    shipping_payer: Literal["BUYER", "MERCHANT", "INSURANCE", "NONE"] = "NONE"
    liability_party: Literal["BUYER", "MERCHANT", "PLATFORM", "SHARED", "PENDING"] = "PENDING"
    cited_policy_ids: list[str] = Field(default_factory=list)
    cited_precedent_ids: list[str] = Field(default_factory=list)
    reasoning_summary: str = ""
    buyer_message: str = ""
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class DisputeStartRequest(BaseModel):
    dispute_id: str | None = None
    order_id: str
    buyer_claim: str
    merchant_defense: str = ""
    requested_refund_amount: str | None = None
    uploaded_image_ids: list[str] = Field(default_factory=list)


class EvidenceResumeRequest(BaseModel):
    action: Literal["UPLOAD_EVIDENCE", "ACCEPT_NEGOTIATION", "REJECT_NEGOTIATION", "COUNTER_OFFER"]
    new_image_ids: list[str] = Field(default_factory=list)
    counter_offer_amount: str | None = None
    buyer_note: str = ""


class HumanRulingRequest(BaseModel):
    approver_id: str = "SPECIALIST_007"
    approved: bool = True
    overridden: bool = False
    confirm_fraud: bool | None = None
    final_action: Literal["FULL_REFUND", "PARTIAL_REFUND", "RETURN_REFUND", "REJECT_CLAIM"]
    final_refund_amount: str = "0.00"
    shipping_payer: Literal["BUYER", "MERCHANT", "INSURANCE", "NONE"] = "NONE"
    override_reason: str = ""


class PolicyUpgradeRequest(BaseModel):
    category: str
    new_version: str
    affected_clause_ids: list[str] | None = None
    effective_from: str | None = None
    approved_by: str = "POLICY_ADMIN"


class MemoryInvalidateRequest(BaseModel):
    reason: str


class MemoryRTBFRequest(BaseModel):
    reason: str = "USER_ERASURE_REQUEST"


class PaymentCallbackRequest(BaseModel):
    external_payment_id: str
    order_id: str
    amount: str
    status: Literal["SUCCESS", "FAILED"] = "SUCCESS"
