from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any
import uuid

from domain.guardrails import sanitize_buyer_message
from domain.orchestrator import ArbitrationOrchestrator
from domain.router import FrontDoorRequest, IntentRouter, IntentType, RouteDecision
from domain.schemas import DisputeStartRequest
from engine.fsm import DisputeStatus, DurableArbitrationFSM
from infra.db import ArbitrationRepository
from mcp_servers.client_pool import MCPClientPool
from memory.entity_memory import EntityRiskMemoryService
from memory.policy_rag import retrieve_policies_hybrid
from memory.session_memory import FrontDoorSessionMemoryService


class BaseIntentHandler(ABC):
    """Unified execution contract decoupled from routing logic (Open-Closed Principle)."""

    name: str = "BaseIntentHandler"

    @abstractmethod
    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        ...


class PolicyFaqHandler(BaseIntentHandler):
    """
    Lightweight Pure-RAG Policy & Promotion Q&A Handler with Out-of-Scope Abstention Gate.
    Zero side effects, zero FSM creation, zero settlement tool access.
    """

    name = "PolicyFaqHandler"
    MIN_ANSWERABLE_LEXICAL_COV = 0.14
    MIN_ANSWERABLE_BM25_SCORE = 5.5
    MIN_ANSWERABLE_VECTOR_SCORE = 0.58

    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        cat = decision.extracted_category or "general"
        hits = await retrieve_policies_hybrid(repo, category=cat, query=req.message, top_k=3)

        # Out-of-scope abstention gate: check absolute lexical/BM25/vector grounding (not self-normalized RRF rank)
        top_hit = hits[0] if hits else None
        top_lex = float(top_hit.get("lexical_coverage") or 0.0) if top_hit else 0.0
        top_bm25 = float(top_hit.get("bm25_score") or 0.0) if top_hit else 0.0
        top_vec = float(top_hit.get("vector_score") or 0.0) if top_hit else 0.0
        if (not top_hit) or (
            top_vec < self.MIN_ANSWERABLE_VECTOR_SCORE
            and (top_lex < self.MIN_ANSWERABLE_LEXICAL_COV or top_bm25 < self.MIN_ANSWERABLE_BM25_SCORE)
        ):
            return {
                "handler": self.name,
                "side_effects": "NONE",
                "abstained": True,
                "cited_policy_ids": [],
                "retrieved_clauses": [],
                "answer": "抱歉，该问题超出了电商平台售后服务与退换货规则的知识范围，无法为您提供依据条款的解答。如有订单或售后问题，欢迎直接告知。",
            }

        cited = [h["clause_id"] for h in hits]
        lines = ["根据平台现行售后服务规则，为您解答如下："]
        for h in hits[:2]:
            prefix = f"【{h['clause_id']} · {h['title']}】"
            parent_note = f"（适用前提：{h['parent_context'][:80]}...）" if h.get("parent_context") else ""
            lines.append(f"- {prefix}{h['content']}{parent_note}")

        answer, _ = sanitize_buyer_message("\n".join(lines))
        return {
            "handler": self.name,
            "side_effects": "NONE",
            "abstained": False,
            "cited_policy_ids": cited,
            "retrieved_clauses": [
                {
                    "clause_id": h["clause_id"],
                    "category": h["category"],
                    "title": h["title"],
                    "rerank_score": h.get("rerank_score"),
                    "parent_context": h.get("parent_context", ""),
                }
                for h in hits
            ],
            "answer": answer,
        }


class OrderQueryHandler(BaseIntentHandler):
    """
    Lightweight Read-Only Order & Logistics Lookup Handler.
    Strictly restricted to allowed read-only MCP tools; never mutates FSM or ledger.
    """

    name = "OrderQueryHandler"

    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        mcp = MCPClientPool(repo)
        order_id = req.order_id or ""
        order = await mcp.call_readonly("get_order_snapshot", {"order_id": order_id})
        if not order.get("found"):
            return {
                "handler": self.name,
                "side_effects": "NONE",
                "found": False,
                "answer": f"未查询到订单 {order_id}，请核对订单号后重试。",
            }

        logistics = await mcp.call_readonly("get_logistics_and_weight", {"order_id": order_id})
        settlements = await repo.list_settlements()
        ord_settlements = [s for s in settlements if s["order_id"] == order_id]

        title = (order.get("product_snapshot") or {}).get("title", "")
        ship_w = logistics.get("ship_weight_g")
        ret_w = logistics.get("return_weight_g")
        waybills = ", ".join(logistics.get("waybills") or []) or "暂无"

        answer = (
            f"已为您查询到订单 {order_id}（{title}，实付 ¥{order['paid_amount']}）：\n"
            f"- 物流单号：{waybills}（发货称重 {ship_w}g"
            + (f"，退回称重 {ret_w}g" if ret_w is not None else "，暂无退回记录")
            + "）\n"
            f"- 历史退款结算记录：{len(ord_settlements)} 笔。"
        )
        return {
            "handler": self.name,
            "side_effects": "NONE",
            "found": True,
            "order_snapshot": order,
            "logistics_summary": logistics,
            "settlement_count": len(ord_settlements),
            "answer": answer,
        }


class FullArbitrationHandler(BaseIntentHandler):
    """Delegates formal return/exchange/shipping disputes into the full Durable FSM Arbitration pipeline."""

    name = "FullArbitrationHandler"

    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        orch = ArbitrationOrchestrator(repo)
        inst = await orch.start_dispute(
            DisputeStartRequest(
                order_id=req.order_id or "",
                buyer_claim=req.message,
                merchant_defense=req.merchant_defense,
                uploaded_image_ids=req.uploaded_image_ids,
            )
        )
        return {
            "handler": self.name,
            "side_effects": "FSM_DISPUTE_CREATED",
            "dispute_id": inst["dispute_id"],
            "status": inst["status"],
            "version": inst["version"],
            "proposed_ruling": inst["state_json"].get("proposed_ruling"),
            "risk_gate": inst["state_json"].get("risk_gate"),
            "answer": (inst["state_json"].get("proposed_ruling") or {}).get("buyer_message", "已受理您的售后仲裁申请。"),
        }


class LegalEscalationHandler(BaseIntentHandler):
    """
    High-Risk Legal / Food-Safety / Counterfeit Escalation Handler.
    Zero auto-payout: routes straight to WAITING_HITL with retrieved statutory clauses for senior legal specialist.
    """

    name = "LegalEscalationHandler"

    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        cat = decision.extracted_category or "mother_baby"
        legal_clauses = await retrieve_policies_hybrid(repo, category=cat, query=req.message, top_k=3)
        dispute_id = f"LEGAL-{uuid.uuid4().hex[:8].upper()}"

        if req.order_id and await repo.get_order(req.order_id):
            fsm = DurableArbitrationFSM(repo)
            order = await repo.get_order(req.order_id)
            assert order is not None
            inst = await fsm.create_instance(
                dispute_id=dispute_id,
                order_id=req.order_id,
                initial_state={
                    "dispute_id": dispute_id,
                    "order_id": req.order_id,
                    "buyer_claim": req.message,
                    "merchant_defense": req.merchant_defense,
                    "uploaded_image_ids": req.uploaded_image_ids,
                    "order_snapshot": {
                        **order,
                        "paid_amount": str(order["paid_amount"]),
                        "shipping_fee": str(order["shipping_fee"]),
                    },
                    "logistics_summary": {},
                    "im_promises": [],
                    "visual_facts": [],
                    "matched_policies": legal_clauses,
                    "matched_precedents": [],
                    "risk_gate": {
                        "tier": "L3_HUMAN_HITL",
                        "hard_flags": decision.hard_flags,
                        "max_allowed_refund": str(order["paid_amount"]),
                        "routing_reason": decision.reason,
                    },
                    "proposed_ruling": {
                        "recommended_action": "ESCALATE_HUMAN",
                        "refund_amount": "0.00",
                        "shipping_payer": "NONE",
                        "liability_party": "PENDING",
                        "cited_policy_ids": [c["clause_id"] for c in legal_clauses],
                        "cited_precedent_ids": [],
                        "reasoning_summary": f"前置法务/食安红线直通人工：{decision.hard_flags}。严禁自动赔付或驳回，请法务专员核查权威凭证。",
                        "buyer_message": "您反馈的问题涉及商品安全/合规高优保障事项，已为您直通资深法务与品控专员加急跟进，请保留原始包装与相关凭证。",
                        "confidence": 1.0,
                    },
                },
                actor=order["buyer_id"],
            )
            inst = await fsm.transition(
                dispute_id=dispute_id,
                expected_version=inst["version"],
                to_status=DisputeStatus.INVESTIGATING,
                state_patch={"escalated_at": datetime.now(timezone.utc).isoformat()},
                event_type="LEGAL_REDLINE_TRIAGED",
                actor="INTENT_ROUTER",
            )
            inst = await fsm.transition(
                dispute_id=dispute_id,
                expected_version=inst["version"],
                to_status=DisputeStatus.WAITING_HITL,
                state_patch={"legal_priority": "P0_URGENT"},
                event_type="LEGAL_DIRECT_TO_HITL",
                actor="LEGAL_ESCALATION_HANDLER",
            )
            return {
                "handler": self.name,
                "side_effects": "LEGAL_HITL_TICKET_CREATED",
                "dispute_id": dispute_id,
                "status": inst["status"],
                "cited_policy_ids": [c["clause_id"] for c in legal_clauses],
                "answer": "您反馈的问题涉及商品安全/合规高优保障事项，已为您直通资深法务与品控专员加急跟进，请保留原始包装与相关凭证。",
            }

        return {
            "handler": self.name,
            "side_effects": "LEGAL_QUEUE_NOTIFIED",
            "ticket_id": dispute_id,
            "status": "ESCALATED_P0_LEGAL",
            "cited_policy_ids": [c["clause_id"] for c in legal_clauses],
            "answer": "您反馈的问题涉及商品安全/合规高优保障事项，已为您生成加急法务专员对接单，请提供订单号并保留原始包装凭证。",
        }


class SecurityBlockHandler(BaseIntentHandler):
    """Blocks indirect prompt injection attacks with zero tool access & anti-probing neutral response."""

    name = "SecurityBlockHandler"

    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        recorded = False
        if req.order_id:
            order = await repo.get_order(req.order_id)
            if order:
                em = EntityRiskMemoryService(repo)
                await em.upsert_risk_fact(
                    entity_type="BUYER",
                    entity_id=order["buyer_id"],
                    risk_tag="INJECTION_ATTEMPT",
                    fact_summary=f"总入口拦截 Prompt 注入试探（订单 {req.order_id}）",
                )
                recorded = True

        # Strictly anti-probing: never reveal injection detection rules to attacker
        safe_msg, _ = sanitize_buyer_message("您的请求无法自动处理，已转交人工专员核实。")
        return {
            "handler": self.name,
            "side_effects": "RISK_MEMORY_RECORDED" if recorded else "BLOCKED_NO_OP",
            "blocked": True,
            "hard_flags": decision.hard_flags,
            "answer": safe_msg,
        }


class ClarificationHandler(BaseIntentHandler):
    """Low-confidence or missing-order-id safe clarification handler (zero side effects)."""

    name = "ClarificationHandler"

    async def execute(
        self,
        req: FrontDoorRequest,
        decision: RouteDecision,
        repo: ArbitrationRepository,
    ) -> dict[str, Any]:
        if "MISSING_ORDER_ID" in decision.hard_flags:
            prompt = "为了帮您精准查询或受理售后，请提供对应的【订单号】（例如 ORD-1001），并提供破损或异常情况说明。"
        else:
            prompt = (
                "您好！为了更准确地协助您，请告诉我您具体需要哪项服务：\n"
                "1. 咨询退换货/运费/满减规则；\n"
                "2. 查询订单物流或退款进度（请附订单号）；\n"
                "3. 针对具体订单申请退换货或破损仲裁（请附订单号及照片）。"
            )
        return {
            "handler": self.name,
            "side_effects": "NONE",
            "needs_clarification": True,
            "answer": prompt,
        }


# ==============================================================================
# Explicit Strategy Registry — Zero if/elif business coupling in dispatcher!
# ==============================================================================
HANDLER_REGISTRY: dict[IntentType, BaseIntentHandler] = {
    IntentType.ADVERSARIAL_INJECTION: SecurityBlockHandler(),
    IntentType.LEGAL_SAFETY_ESCALATION: LegalEscalationHandler(),
    IntentType.POLICY_FAQ: PolicyFaqHandler(),
    IntentType.ORDER_LOGISTICS_QUERY: OrderQueryHandler(),
    IntentType.PROMO_PRICE_PROTECTION: PolicyFaqHandler(),
    IntentType.SHIPPING_FEE_DISPUTE: FullArbitrationHandler(),
    IntentType.REFUND_ONLY_QUALITY: FullArbitrationHandler(),
    IntentType.RETURN_REFUND_NO_REASON: FullArbitrationHandler(),
    IntentType.CLARIFICATION_NEEDED: ClarificationHandler(),
}


class FrontDoorDispatcher:
    """
    Thin dispatcher strictly separating RouteDecision generation from Handler execution,
    enriched with TTL-scoped FrontDoorSessionMemoryService so multi-turn clarifications
    (e.g. supplying missing order_id on Turn 2) recover pending intents seamlessly.
    """

    def __init__(self, repo: ArbitrationRepository, router: IntentRouter | None = None) -> None:
        self.repo = repo
        self.router = router or IntentRouter()
        self.sessions = FrontDoorSessionMemoryService(repo)

    async def dispatch(self, req: FrontDoorRequest) -> dict[str, Any]:
        effective_req = req
        session_used = False

        if req.session_id:
            merged_msg, merged_oid, prev_sess = await self.sessions.enrich_request(
                session_id=req.session_id,
                message=req.message,
                order_id=req.order_id,
                buyer_id=req.buyer_id,
            )
            if prev_sess is not None and (merged_msg != req.message or merged_oid != req.order_id):
                session_used = True
                effective_req = req.model_copy(update={"message": merged_msg, "order_id": merged_oid})

        decision = await self.router.route(effective_req)
        handler = HANDLER_REGISTRY[decision.intent]
        result = await handler.execute(effective_req, decision, self.repo)

        if req.session_id:
            await self.sessions.record_turn(
                session_id=req.session_id,
                buyer_id=effective_req.buyer_id,
                raw_message=req.message,
                resolved_order_id=effective_req.order_id,
                intent=decision.intent.value,
                hard_flags=decision.hard_flags,
                answer_preview=str(result.get("answer", "")),
            )

        return {
            "route_decision": decision.model_dump(),
            "handler": handler.name,
            "session_recovered": session_used,
            "effective_order_id": effective_req.order_id,
            "result": result,
        }
