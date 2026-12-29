from __future__ import annotations

import argparse
from typing import Any

import uvicorn

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from engine.context_budget import ContextBudgetManager
from infra.db import ArbitrationRepository, get_repo
from infra.logistics_sandbox import evaluate_carrier_weight_anomaly
from mcp_servers.auth_middleware import MCPBearerAuthMiddleware
from memory.entity_memory import EntityRiskMemoryService
from vision.image_dedup import check_image_duplicate as _check_dup
from vision.storage import image_storage

mcp = MCPServer("ecom-readonly-mcp")


async def tool_get_order_snapshot(order_id: str, repo: ArbitrationRepository | None = None) -> dict[str, Any]:
    repo = repo or await get_repo()
    order = await repo.get_order(order_id)
    if not order:
        return {"found": False, "error": f"Order {order_id} not found"}
    return {
        "found": True,
        "order_id": order["order_id"],
        "buyer_id": order["buyer_id"],
        "buyer_phone_hash": order["buyer_phone_hash"],
        "address_hash": order["address_hash"],
        "merchant_id": order["merchant_id"],
        "category": order["category"],
        "paid_amount": str(order["paid_amount"]),
        "shipping_fee": str(order["shipping_fee"]),
        "has_return_insur": order["has_return_insur"],
        "product_snapshot": order["product_snapshot"],
        "delivered_at": order["delivered_at"],
    }


async def tool_get_logistics_and_weight(order_id: str, repo: ArbitrationRepository | None = None) -> dict[str, Any]:
    repo = repo or await get_repo()
    order = await repo.get_order(order_id)
    records = await repo.get_logistics_by_order(order_id)
    outbound = next((r for r in records if r["direction"] == "OUTBOUND"), None)
    returned = next((r for r in records if r["direction"] == "RETURN"), None)

    ship_w = outbound["weight_grams"] if outbound else None
    ret_w = returned["weight_grams"] if returned else None
    waybills = [r["waybill_no"] for r in records]
    carrier_eval = evaluate_carrier_weight_anomaly(
        waybills=waybills,
        ship_weight_g=ship_w,
        return_weight_g=ret_w,
        category=(order or {}).get("category", "general"),
    )

    return {
        "order_id": order_id,
        "waybills": waybills,
        "outbound": outbound,
        "returned": returned,
        "ship_weight_g": ship_w,
        "return_weight_g": ret_w,
        "weight_diff_ratio": carrier_eval["weight_diff_ratio"],
        "carrier_code": carrier_eval["carrier_code"],
        "carrier_name": carrier_eval["carrier_name"],
        "carrier_effective_threshold": carrier_eval["effective_threshold"],
        "is_weight_anomaly": carrier_eval["is_weight_anomaly"],
    }


async def tool_search_im_messages(
    order_id: str, keywords: str = "", repo: ArbitrationRepository | None = None
) -> dict[str, Any]:
    repo = repo or await get_repo()
    msgs = await repo.get_im_messages(order_id, keyword=keywords.strip() or None)
    if not msgs and keywords.strip():
        # Fallback to full order conversation if specific keyword misses
        msgs = await repo.get_im_messages(order_id, keyword=None)
    promises = [
        m["content"]
        for m in msgs
        if m["sender_role"] == "MERCHANT"
        and any(k in m["content"] for k in ("包运费", "包来回运费", "免运费", "赔付", "全额退", "补发"))
    ]
    return {
        "order_id": order_id,
        "message_count": len(msgs),
        "messages": msgs[-15:],
        "detected_merchant_promises": promises,
    }


async def tool_get_entity_risk_profile(
    buyer_id: str,
    merchant_id: str,
    address_hash: str = "",
    phone_hash: str = "",
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    repo = repo or await get_repo()
    svc = EntityRiskMemoryService(repo)
    memories = await svc.query_profile(
        buyer_id=buyer_id,
        merchant_id=merchant_id,
        address_hash=address_hash,
        phone_hash=phone_hash,
    )
    high_risk_tags = [
        m["risk_tag"]
        for m in memories
        if m["risk_tag"] in {"SERIAL_REFUNDER", "IMAGE_FRAUD", "EMPTY_PARCEL", "INJECTION_ATTEMPT"}
        and m["effective_risk_score"] >= 1.0
    ]
    ring = await svc.detect_fraud_ring_2hop(
        buyer_id=buyer_id,
        address_hash=address_hash,
        phone_hash=phone_hash,
    )
    if ring["ring_detected"]:
        high_risk_tags.append("FRAUD_RING_2HOP")

    return {
        "buyer_id": buyer_id,
        "merchant_id": merchant_id,
        "active_risk_count": len(memories),
        "high_risk_tags": sorted(set(high_risk_tags)),
        "fraud_ring": ring,
        "memories": memories[:8],
    }


async def tool_check_image_duplicate(
    image_id: str, current_order_id: str, repo: ArbitrationRepository | None = None
) -> dict[str, Any]:
    repo = repo or await get_repo()
    fp = await repo.get_image_fingerprint(image_id)
    path = image_storage.resolve_path(fp["file_path"] if fp else image_id)
    if path is None:
        return {"found": False, "is_duplicate": False, "error": f"Image {image_id} not found"}
    res = await _check_dup(repo, path, current_order_id=current_order_id)
    return {"found": True, **res.to_dict()}


async def tool_read_spill_slice(
    spill_id: str,
    offset: int = 0,
    limit: int = 1200,
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    return ContextBudgetManager().read_spill_slice(spill_id=spill_id, offset=offset, limit=limit)


@mcp.tool()
async def get_order_snapshot(order_id: str) -> dict[str, Any]:
    """[只读] 查询不可篡改的订单交易快照、实付金额、类目与运费险状态。"""
    return await tool_get_order_snapshot(order_id)


@mcp.tool()
async def get_logistics_and_weight(order_id: str) -> dict[str, Any]:
    """[只读] 查询订单发货/退货物流单号、签收时间及物理称重偏差（用于防空包调包）。"""
    return await tool_get_logistics_and_weight(order_id)


@mcp.tool()
async def search_im_messages(order_id: str, keywords: str = "") -> dict[str, Any]:
    """[只读] 检索买卖双方平台站内 IM 聊天记录，核实商家是否作出包运费等口头承诺。"""
    return await tool_search_im_messages(order_id, keywords)


@mcp.tool()
async def get_entity_risk_profile(
    buyer_id: str, merchant_id: str, address_hash: str = "", phone_hash: str = ""
) -> dict[str, Any]:
    """[只读] 查询买家（含关联地址/手机号哈希）与商家跨单风控记忆档案。"""
    return await tool_get_entity_risk_profile(buyer_id, merchant_id, address_hash, phone_hash)


@mcp.tool()
async def check_image_duplicate(image_id: str, current_order_id: str) -> dict[str, Any]:
    """[只读] 基于 pHash 与视觉向量比对历史举证图库，核验是否跨单盗图骗赔。"""
    return await tool_check_image_duplicate(image_id, current_order_id)


@mcp.tool()
async def read_spill_slice(spill_id: str, offset: int = 0, limit: int = 1200) -> dict[str, Any]:
    """[只读] 分页回读被上下文预算管理器落盘截断的超长工具返回内容。"""
    return await tool_read_spill_slice(spill_id, offset=offset, limit=limit)


READONLY_TOOL_HANDLERS = {
    "get_order_snapshot": tool_get_order_snapshot,
    "get_logistics_and_weight": tool_get_logistics_and_weight,
    "search_im_messages": tool_search_im_messages,
    "get_entity_risk_profile": tool_get_entity_risk_profile,
    "check_image_duplicate": tool_check_image_duplicate,
    "read_spill_slice": tool_read_spill_slice,
}

READONLY_OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order_snapshot",
            "description": "[只读] 查询订单不可篡改交易快照、实付金额与类目。",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_logistics_and_weight",
            "description": "[只读] 查询订单发货与退回物流单号及收发物理称重差异。",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_im_messages",
            "description": "[只读] 检索订单站内 IM 聊天记录，核实商家售前售后承诺（如包运费）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "keywords": {"type": "string", "description": "可选检索关键词，如 '运费'"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_risk_profile",
            "description": "[只读] 查询买家、收货地址哈希与商家的跨单风控记忆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "buyer_id": {"type": "string"},
                    "merchant_id": {"type": "string"},
                    "address_hash": {"type": "string"},
                    "phone_hash": {"type": "string"},
                },
                "required": ["buyer_id", "merchant_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_image_duplicate",
            "description": "[只读] 核验举证图片是否与历史其他订单存在盗图复用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_id": {"type": "string"},
                    "current_order_id": {"type": "string"},
                },
                "required": ["image_id", "current_order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_spill_slice",
            "description": "[只读] 当工具返回因超长落盘截断时，按 spill_id 与 offset 分页回读完整片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "spill_id": {"type": "string"},
                    "offset": {"type": "integer", "default": 0},
                    "limit": {"type": "integer", "default": 1200},
                },
                "required": ["spill_id"],
            },
        },
    },
]


def build_http_app():
    return MCPBearerAuthMiddleware(mcp.streamable_http_app())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8101)
    args = parser.parse_args()
    uvicorn.run(build_http_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
