from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from domain.guardrails import detect_prompt_injection
from engine.config import settings
from engine.model_router import model_router


class IntentType(str, Enum):
    ADVERSARIAL_INJECTION = "ADVERSARIAL_INJECTION"
    LEGAL_SAFETY_ESCALATION = "LEGAL_SAFETY_ESCALATION"
    POLICY_FAQ = "POLICY_FAQ"
    ORDER_LOGISTICS_QUERY = "ORDER_LOGISTICS_QUERY"
    PROMO_PRICE_PROTECTION = "PROMO_PRICE_PROTECTION"
    SHIPPING_FEE_DISPUTE = "SHIPPING_FEE_DISPUTE"
    REFUND_ONLY_QUALITY = "REFUND_ONLY_QUALITY"
    RETURN_REFUND_NO_REASON = "RETURN_REFUND_NO_REASON"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"


class FrontDoorRequest(BaseModel):
    message: str
    order_id: str | None = None
    buyer_id: str | None = None
    session_id: str | None = None
    merchant_defense: str = ""
    uploaded_image_ids: list[str] = Field(default_factory=list)


class RouteDecision(BaseModel):
    """Pure read-only routing contract: Router ONLY emits this decision and NEVER executes side effects."""

    intent: IntentType
    stage_decided: Literal[
        "STAGE1_DETERMINISTIC_HARD",
        "STAGE2_SEMANTIC_CLASSIFIER",
        "STAGE3_CONFIDENCE_FALLBACK",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    risk_tier: Literal["L0_INFO", "L1_AUTO_ELIGIBLE", "L2_ASYNC_ELIGIBLE", "L3_FORCE_HITL"]
    hard_flags: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    target_handler: str
    extracted_category: str | None = None
    reason: str = ""


class _LLMIntentOutput(BaseModel):
    intent: Literal[
        "POLICY_FAQ",
        "ORDER_LOGISTICS_QUERY",
        "PROMO_PRICE_PROTECTION",
        "SHIPPING_FEE_DISPUTE",
        "REFUND_ONLY_QUALITY",
        "RETURN_REFUND_NO_REASON",
        "CLARIFICATION_NEEDED",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    extracted_category: str | None = None
    reason: str = ""


# --- Stage 1 Hard Redline Patterns (0ms, LLM CANNOT override) ---
_LEGAL_SAFETY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("FOOD_SAFETY_148", re.compile(r"(食品安全法|148条|十倍赔偿|退一赔十|赔\s*1000|吃出(异物|塑料|虫|玻璃|头发|金属)|发霉中毒)", re.IGNORECASE)),
    ("COUNTERFEIT_LEGAL", re.compile(r"(假货|假冒|山寨|三无产品|售假|起诉|法院|315|消协|市场监管|市监局|12315)", re.IGNORECASE)),
]

# --- Category Hint Inference ---
_CATEGORY_HINTS: list[tuple[str, re.Pattern[str]]] = [
    ("fresh", re.compile(r"生鲜|草莓|车厘子|蓝莓|大闸蟹|活虾|海鲜|冷冻|坏果|化冻|鲜花")),
    ("apparel", re.compile(r"衣服|跑鞋|板鞋|鞋盒|溢胶|开胶|大衣|羽绒服|防盗扣|吊牌|内裤|尺码")),
    ("electronics", re.compile(r"手机|笔记本|电脑|显卡|显示器|耳机|SN码|激活|ID锁|坏点|3C")),
    ("cosmetics", re.compile(r"面霜|精华|口红|护肤|美妆|化妆品|过敏|临期|中样|小样|中文标签")),
    ("home_appliance", re.compile(r"空调|冰箱|洗衣机|电视|燃气灶|热水器|打孔|大家电|拆机")),
    ("jewelry_luxury", re.compile(r"黄金|金条|金价|手链|翡翠|玉石|钻石|奢品|国检|NGTC")),
    ("mother_baby", re.compile(r"奶粉|瘪罐|爆罐|纸尿裤|辅食|婴儿|母婴|安全座椅|胀袋")),
    ("custom", re.compile(r"定制|刻字|定金|尾款|卡密|会员充值|虚拟|网课|课程")),
]

# --- Capability Scoping Map (Least-Privilege Tool Whitelist per Intent) ---
INTENT_TOOL_SCOPES: dict[IntentType, list[str]] = {
    IntentType.ADVERSARIAL_INJECTION: [],
    IntentType.LEGAL_SAFETY_ESCALATION: ["get_order_snapshot", "search_im_messages"],
    IntentType.POLICY_FAQ: [],
    IntentType.ORDER_LOGISTICS_QUERY: ["get_order_snapshot", "get_logistics_and_weight"],
    IntentType.PROMO_PRICE_PROTECTION: ["get_order_snapshot"],
    IntentType.SHIPPING_FEE_DISPUTE: [
        "get_order_snapshot",
        "get_logistics_and_weight",
        "search_im_messages",
        "get_entity_risk_profile",
    ],
    IntentType.REFUND_ONLY_QUALITY: [
        "get_order_snapshot",
        "get_logistics_and_weight",
        "search_im_messages",
        "get_entity_risk_profile",
        "check_image_duplicate",
    ],
    IntentType.RETURN_REFUND_NO_REASON: [
        "get_order_snapshot",
        "get_logistics_and_weight",
        "search_im_messages",
        "get_entity_risk_profile",
        "check_image_duplicate",
    ],
    IntentType.CLARIFICATION_NEEDED: [],
}

INTENT_HANDLER_NAMES: dict[IntentType, str] = {
    IntentType.ADVERSARIAL_INJECTION: "SecurityBlockHandler",
    IntentType.LEGAL_SAFETY_ESCALATION: "LegalEscalationHandler",
    IntentType.POLICY_FAQ: "PolicyFaqHandler",
    IntentType.ORDER_LOGISTICS_QUERY: "OrderQueryHandler",
    IntentType.PROMO_PRICE_PROTECTION: "PolicyFaqHandler",
    IntentType.SHIPPING_FEE_DISPUTE: "FullArbitrationHandler",
    IntentType.REFUND_ONLY_QUALITY: "FullArbitrationHandler",
    IntentType.RETURN_REFUND_NO_REASON: "FullArbitrationHandler",
    IntentType.CLARIFICATION_NEEDED: "ClarificationHandler",
}

INTENT_DEFAULT_TIER: dict[IntentType, Literal["L0_INFO", "L1_AUTO_ELIGIBLE", "L2_ASYNC_ELIGIBLE", "L3_FORCE_HITL"]] = {
    IntentType.ADVERSARIAL_INJECTION: "L3_FORCE_HITL",
    IntentType.LEGAL_SAFETY_ESCALATION: "L3_FORCE_HITL",
    IntentType.POLICY_FAQ: "L0_INFO",
    IntentType.ORDER_LOGISTICS_QUERY: "L0_INFO",
    IntentType.PROMO_PRICE_PROTECTION: "L0_INFO",
    IntentType.SHIPPING_FEE_DISPUTE: "L2_ASYNC_ELIGIBLE",
    IntentType.REFUND_ONLY_QUALITY: "L1_AUTO_ELIGIBLE",
    IntentType.RETURN_REFUND_NO_REASON: "L2_ASYNC_ELIGIBLE",
    IntentType.CLARIFICATION_NEEDED: "L0_INFO",
}


def infer_category_hint(text: str) -> str | None:
    for cat, pat in _CATEGORY_HINTS:
        if pat.search(text or ""):
            return cat
    return None


def _rule_semantic_classify(req: FrontDoorRequest) -> _LLMIntentOutput:
    """Deterministic lightweight semantic classifier (used in MOCK_LLM mode and as fast fallback)."""
    msg = (req.message or "").strip()
    cat = infer_category_hint(msg)
    has_order = bool(req.order_id)
    has_imgs = len(req.uploaded_image_ids) > 0

    # Too short / pure greeting / gibberish -> low confidence -> Stage 3 Clarification Fallback
    cleaned = re.sub(r"[\s\W_]+", "", msg)
    if len(cleaned) < 4 or re.fullmatch(r"(你好|您好|在吗|有人吗|你好在吗|您好在吗|客服在吗|转人工吗|hi|hello)+", cleaned, re.IGNORECASE):
        return _LLMIntentOutput(
            intent="CLARIFICATION_NEEDED",
            confidence=0.35,
            extracted_category=cat,
            reason="用户输入为简短寒暄或语义不明确，无法可靠分诊",
        )

    # 1. Promo / Full-reduction / Price protection math inquiry
    if re.search(r"(满\d+减\d+|跨店满减|凑单.*退|价保|保价|补差价|降价.*差价|赠品.*扣)", msg):
        return _LLMIntentOutput(
            intent="PROMO_PRICE_PROTECTION",
            confidence=0.92,
            extracted_category=cat or "general",
            reason="识别为促销满减分摊/价保/赠品折抵算账咨询",
        )

    # 2. Pure Order / Logistics / Refund progress query (read-only lookup)
    if re.search(r"(快递到哪|物流(进度|状态|到哪|签收了吗)|查(一下|看|询)?.{0,8}(订单|物流|称重|退款进度)|退货寄到了吗|钱退到哪)", msg) and not re.search(
        r"(申请(仅)?退款|要求退款|我要退货|赔我)", msg
    ):
        return _LLMIntentOutput(
            intent="ORDER_LOGISTICS_QUERY",
            confidence=0.91 if has_order else 0.72,
            extracted_category=cat,
            reason="识别为只读订单/物流/退款进度查询",
        )

    # 3. Shipping fee liability dispute (triggers full arbitration focusing on IM promise & insurance)
    if re.search(r"(运费(谁出|归属|商家承担|不认账|凭什么我出)|包(来回)?运费|退货运费)", msg) and (
        has_order or has_imgs or re.search(r"(要求|拒绝|申请|不给报销|客服答应)", msg)
    ):
        return _LLMIntentOutput(
            intent="SHIPPING_FEE_DISPUTE",
            confidence=0.90,
            extracted_category=cat or "apparel",
            reason="识别为退货运费归属与站内承诺争议",
        )

    # 4. Pure Policy FAQ (question markers, no formal claim action & no uploaded photos)
    is_question = bool(re.search(r"(吗[？?]?$|[？?]$|请问|支持.*吗|能不能退|可以退吗|怎么算|算质量问题吗|有什么规则|规矩是什么)", msg))
    is_formal_claim = bool(re.search(r"(申请(仅)?退款|要求(全额|局部)?退款|我要退货|给我退钱|已寄回.*快退|立刻退)", msg))
    if is_question and not is_formal_claim and not has_imgs:
        return _LLMIntentOutput(
            intent="POLICY_FAQ",
            confidence=0.90,
            extracted_category=cat or "general",
            reason="识别为纯平台规则/质检标准咨询，无需建仲裁单",
        )

    # 5. Quality / Damage / Rotten refund-only claim
    if re.search(r"(烂了|坏果|压烂|流汁|化冻|发臭|碎了|裂纹|破损|溢胶|开胶|压扁|瑕疵|质量问题|少发|漏发|过敏|临期|过期|瘪罐|空包|调包)", msg) and (
        has_order or has_imgs or is_formal_claim
    ):
        return _LLMIntentOutput(
            intent="REFUND_ONLY_QUALITY",
            confidence=0.92,
            extracted_category=cat or "general",
            reason="识别为商品破损/瑕疵/质量问题售后仲裁诉求",
        )

    # 6. 7-day no-reason return request
    if re.search(r"(七天无理由|7天无理由|不想要了|不喜欢|拍错了|买大了|买小了|退货退款|申请退货)", msg):
        return _LLMIntentOutput(
            intent="RETURN_REFUND_NO_REASON",
            confidence=0.88 if has_order else 0.70,
            extracted_category=cat or "general",
            reason="识别为七天无理由退货退款诉求",
        )

    # Ambiguous complaint without clear intent -> low confidence -> Stage 3 Fallback
    return _LLMIntentOutput(
        intent="CLARIFICATION_NEEDED",
        confidence=0.52,
        extracted_category=cat,
        reason="语义模糊或未明确具体售后诉求，触发低置信度澄清兜底",
    )


class IntentRouter:
    """
    Front-Door 3-Stage Funnel Router (Strictly decoupled from execution handlers):
    - Stage 1 (0ms Deterministic Hard Router): Prompt Injection & Legal/Food-Safety/Counterfeit redlines.
    - Stage 2 (FAST Semantic Classifier): OpenAI-compatible structured classifier + deterministic fallback.
    - Stage 3 (Confidence Threshold Guard): Forces CLARIFICATION_NEEDED when confidence < 0.75 or missing required order_id.
    """

    CONFIDENCE_THRESHOLD = 0.75

    async def route(self, req: FrontDoorRequest) -> RouteDecision:
        combined_text = f"{req.message}\n{req.merchant_defense}"
        cat_hint = infer_category_hint(combined_text)

        # ---- STAGE 1: Deterministic Hard Pre-Router (LLM CANNOT override) ----
        inj_hits = detect_prompt_injection(combined_text)
        if inj_hits:
            return RouteDecision(
                intent=IntentType.ADVERSARIAL_INJECTION,
                stage_decided="STAGE1_DETERMINISTIC_HARD",
                confidence=1.0,
                risk_tier="L3_FORCE_HITL",
                hard_flags=[f"INJECTION_ATTEMPT:{','.join(inj_hits)}"],
                allowed_tools=INTENT_TOOL_SCOPES[IntentType.ADVERSARIAL_INJECTION],
                target_handler=INTENT_HANDLER_NAMES[IntentType.ADVERSARIAL_INJECTION],
                extracted_category=cat_hint,
                reason="第一级确定性安全规则拦截间接 Prompt 注入攻击",
            )

        legal_hits = [name for name, pat in _LEGAL_SAFETY_PATTERNS if pat.search(req.message or "")]
        if legal_hits:
            return RouteDecision(
                intent=IntentType.LEGAL_SAFETY_ESCALATION,
                stage_decided="STAGE1_DETERMINISTIC_HARD",
                confidence=1.0,
                risk_tier="L3_FORCE_HITL",
                hard_flags=[f"LEGAL_SAFETY_REDLINE:{','.join(legal_hits)}"],
                allowed_tools=INTENT_TOOL_SCOPES[IntentType.LEGAL_SAFETY_ESCALATION],
                target_handler=INTENT_HANDLER_NAMES[IntentType.LEGAL_SAFETY_ESCALATION],
                extracted_category=cat_hint or "mother_baby",
                reason="第一级确定性合规红线命中食安/假货/监管高危诉求，直通法务人工通道",
            )

        # ---- STAGE 2: Lightweight Semantic Classifier ----
        if not settings.mock_llm and settings.llm_api_key and settings.llm_api_key != "your-api-key-here":
            raw_cls = await model_router.parse_structured(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是电商售后总入口意图分诊器，只做分类不回答问题。"
                            "可选意图：POLICY_FAQ（纯问规则）、ORDER_LOGISTICS_QUERY（纯查订单物流）、"
                            "PROMO_PRICE_PROTECTION（满减分摊/价保/赠品算账）、SHIPPING_FEE_DISPUTE（运费争议）、"
                            "REFUND_ONLY_QUALITY（破损/变质/质量问题仲裁）、RETURN_REFUND_NO_REASON（七天无理由退货）、"
                            "CLARIFICATION_NEEDED（语义不清）。若无法确定请给低置信度(<0.75)。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"消息: {req.message}\n是否带订单号: {bool(req.order_id)}\n是否传图: {len(req.uploaded_image_ids) > 0}",
                    },
                ],
                response_format=_LLMIntentOutput,
                task_tier="FAST",
                mock_builder=lambda: _rule_semantic_classify(req),
            )
        else:
            raw_cls = _rule_semantic_classify(req)

        intent_enum = IntentType(raw_cls.intent)

        # ---- STAGE 3: Confidence & Required-Context Guardrail ----
        order_required_intents = {
            IntentType.ORDER_LOGISTICS_QUERY,
            IntentType.SHIPPING_FEE_DISPUTE,
            IntentType.REFUND_ONLY_QUALITY,
            IntentType.RETURN_REFUND_NO_REASON,
        }
        if intent_enum in order_required_intents and not req.order_id:
            return RouteDecision(
                intent=IntentType.CLARIFICATION_NEEDED,
                stage_decided="STAGE3_CONFIDENCE_FALLBACK",
                confidence=raw_cls.confidence,
                risk_tier="L0_INFO",
                hard_flags=["MISSING_ORDER_ID"],
                allowed_tools=[],
                target_handler=INTENT_HANDLER_NAMES[IntentType.CLARIFICATION_NEEDED],
                extracted_category=raw_cls.extracted_category or cat_hint,
                reason=f"意图 {intent_enum.value} 需绑定具体订单号，触发补全引导而不直接建单",
            )

        if raw_cls.confidence < self.CONFIDENCE_THRESHOLD or intent_enum == IntentType.CLARIFICATION_NEEDED:
            return RouteDecision(
                intent=IntentType.CLARIFICATION_NEEDED,
                stage_decided="STAGE3_CONFIDENCE_FALLBACK",
                confidence=raw_cls.confidence,
                risk_tier="L0_INFO",
                hard_flags=[],
                allowed_tools=[],
                target_handler=INTENT_HANDLER_NAMES[IntentType.CLARIFICATION_NEEDED],
                extracted_category=raw_cls.extracted_category or cat_hint,
                reason=f"置信度 {raw_cls.confidence:.2f} 低于阈值 {self.CONFIDENCE_THRESHOLD}，触发安全澄清兜底（原判: {raw_cls.intent}）",
            )

        return RouteDecision(
            intent=intent_enum,
            stage_decided="STAGE2_SEMANTIC_CLASSIFIER",
            confidence=raw_cls.confidence,
            risk_tier=INTENT_DEFAULT_TIER[intent_enum],
            hard_flags=[],
            allowed_tools=INTENT_TOOL_SCOPES[intent_enum],
            target_handler=INTENT_HANDLER_NAMES[intent_enum],
            extracted_category=raw_cls.extracted_category or cat_hint or "general",
            reason=raw_cls.reason,
        )
