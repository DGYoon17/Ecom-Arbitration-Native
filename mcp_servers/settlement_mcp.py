from __future__ import annotations

import argparse
import hashlib
import hmac
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import uvicorn

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from engine.config import settings
from engine.metrics import metrics_registry
from infra.db import ArbitrationRepository, get_repo
from infra.payment_sandbox import sandbox_payment_gateway
from mcp_servers.auth_middleware import MCPBearerAuthMiddleware

mcp = MCPServer("ecom-settlement-mcp")


def sign_approval_token(
    dispute_id: str,
    refund_amount_str: str,
    approver_id: str,
    ttl_sec: int | None = None,
    issued_at: int | None = None,
) -> str:
    """
    Issue an expiring HMAC-SHA256 approval token bound to:
      dispute_id + exact Decimal amount + human approver + expiration Unix timestamp.
    Format: "<exp_ts>.<hmac_sha256_hex>"
    """
    normalized = f"{Decimal(refund_amount_str):.2f}"
    now_ts = int(issued_at if issued_at is not None else time.time())
    exp_ts = now_ts + int(ttl_sec if ttl_sec is not None else settings.approval_token_ttl_sec)
    msg = f"{dispute_id}:{normalized}:{approver_id}:{exp_ts}".encode("utf-8")
    secret = settings.settlement_signing_secret.encode("utf-8")
    sig = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    return f"{exp_ts}.{sig}"


def verify_approval_token_detailed(
    dispute_id: str,
    refund_amount_str: str,
    approver_id: str,
    approval_token: str | None,
    now_ts: int | None = None,
) -> tuple[bool, str]:
    if not approval_token or "." not in approval_token:
        return False, "INVALID_TOKEN_FORMAT"
    exp_part, provided_sig = approval_token.split(".", 1)
    try:
        exp_ts = int(exp_part)
        normalized = f"{Decimal(refund_amount_str):.2f}"
    except (ValueError, InvalidOperation):
        return False, "INVALID_TOKEN_PAYLOAD"

    cur_ts = int(now_ts if now_ts is not None else time.time())
    if cur_ts > exp_ts:
        return False, "APPROVAL_TOKEN_EXPIRED"

    msg = f"{dispute_id}:{normalized}:{approver_id}:{exp_ts}".encode("utf-8")
    secret = settings.settlement_signing_secret.encode("utf-8")
    expected_sig = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return False, "INVALID_APPROVAL_SIGNATURE"
    return True, "OK"


def verify_approval_token(
    dispute_id: str,
    refund_amount_str: str,
    approver_id: str,
    approval_token: str | None,
    now_ts: int | None = None,
) -> bool:
    ok, _ = verify_approval_token_detailed(dispute_id, refund_amount_str, approver_id, approval_token, now_ts=now_ts)
    return ok


async def tool_preview_settlement_dry_run(
    dispute_id: str,
    order_id: str,
    action_type: str,
    refund_amount_str: str,
    shipping_payer: str = "NONE",
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    """[预演] 不修改数据库，校验单笔与同订单累计实付上限，返回资金变动预览 Diff 与审批级别。"""
    repo = repo or await get_repo()
    order = await repo.get_order(order_id)
    if not order:
        return {"status": "BLOCKED", "reason": f"Order {order_id} not found"}

    try:
        amount = Decimal(refund_amount_str).quantize(Decimal("0.01"))
    except InvalidOperation:
        return {"status": "BLOCKED", "reason": f"Invalid decimal amount: {refund_amount_str}"}

    paid_amount: Decimal = order["paid_amount"]
    prior_refunded = await repo.get_order_cumulative_refunded(order_id)
    remaining_refundable = max(paid_amount - prior_refunded, Decimal("0.00"))

    if amount < Decimal("0.00") or amount > paid_amount:
        return {
            "status": "BLOCKED",
            "code": "EXCEEDS_PAID_AMOUNT",
            "reason": f"拟赔付金额 ¥{amount} 超出订单实付上限 ¥{paid_amount}",
        }
    if action_type != "REJECT_CLAIM" and (prior_refunded + amount) > paid_amount:
        return {
            "status": "BLOCKED",
            "code": "EXCEEDS_CUMULATIVE_ORDER_CAP",
            "reason": f"同订单累计已退 ¥{prior_refunded} + 本次 ¥{amount} 超出实付上限 ¥{paid_amount}",
        }

    requires_human = (action_type != "REJECT_CLAIM") and (amount > settings.max_auto_refund_amount)
    return {
        "status": "DRY_RUN_OK",
        "dispute_id": dispute_id,
        "order_id": order_id,
        "action_type": action_type,
        "refund_amount": f"{amount:.2f}",
        "order_paid_amount": f"{paid_amount:.2f}",
        "prior_cumulative_refunded": f"{prior_refunded:.2f}",
        "remaining_refundable": f"{remaining_refundable:.2f}",
        "shipping_payer": shipping_payer,
        "requires_human_signature": requires_human,
        "auto_refund_cap": f"{settings.max_auto_refund_amount:.2f}",
        "approval_token_ttl_sec": settings.approval_token_ttl_sec,
    }


async def tool_execute_settlement_refund(
    dispute_id: str,
    order_id: str,
    action_type: str,
    refund_amount_str: str,
    idempotency_key: str,
    shipping_payer: str = "NONE",
    dry_run: bool = True,
    approver_id: str = "AUTO_L1",
    approval_token: str | None = None,
    repo: ArbitrationRepository | None = None,
) -> dict[str, Any]:
    """
    [受控写操作] 执行售后结算，内置五重金融级硬护栏：
    1. Decimal 精确金额校验 + 单笔实付上限硬锁（0 <= amount <= order.paid_amount）；
    2. 同订单累计退款上限校验（prior_refunded + amount <= order.paid_amount），防拆单多次套赔；
    3. 超自动退款上限强制校验带过期时间戳的 HMAC-SHA256 人工审批 Token；
    4. 默认 dry_run=True 预演，必须显式 False 才落账；
    5. 数据库唯一主键 idempotency_key + 外部支付沙箱幂等号 external_payment_id 防并发重复打款。
    """
    repo = repo or await get_repo()
    order = await repo.get_order(order_id)
    if not order:
        metrics_registry.inc("settlement_total", labels={"status": "BLOCKED"})
        return {"status": "BLOCKED", "reason": f"Order {order_id} not found"}

    try:
        amount = Decimal(refund_amount_str).quantize(Decimal("0.01"))
    except InvalidOperation:
        metrics_registry.inc("settlement_total", labels={"status": "BLOCKED"})
        return {"status": "BLOCKED", "reason": f"Invalid decimal amount: {refund_amount_str}"}

    paid_amount: Decimal = order["paid_amount"]

    # Guardrail 1: Single-dispute paid-amount cap
    if amount < Decimal("0.00") or amount > paid_amount:
        metrics_registry.inc("settlement_total", labels={"status": "BLOCKED"})
        return {
            "status": "BLOCKED",
            "code": "EXCEEDS_PAID_AMOUNT",
            "reason": f"金额 ¥{amount} 越界，严禁超出实付上限 ¥{paid_amount}",
        }
    if action_type == "REJECT_CLAIM" and amount != Decimal("0.00"):
        metrics_registry.inc("settlement_total", labels={"status": "BLOCKED"})
        return {
            "status": "BLOCKED",
            "code": "INVALID_REJECT_AMOUNT",
            "reason": "REJECT_CLAIM 驳回动作退款金额必须为 0.00",
        }

    # Guardrail 2: Auto-refund cap + expiring HMAC signature verification
    if action_type != "REJECT_CLAIM" and amount > settings.max_auto_refund_amount:
        if approver_id == "AUTO_L1":
            metrics_registry.inc("settlement_total", labels={"status": "AUTH_REQUIRED"})
            return {
                "status": "AUTH_REQUIRED",
                "code": "HUMAN_SIGNATURE_REQUIRED",
                "reason": f"退款 ¥{amount} 超出自动上限 ¥{settings.max_auto_refund_amount}，必须持有合法人工审批签名 Token",
            }
        token_ok, token_code = verify_approval_token_detailed(dispute_id, str(amount), approver_id, approval_token)
        if not token_ok:
            metrics_registry.inc("settlement_total", labels={"status": "AUTH_REQUIRED"})
            return {
                "status": "AUTH_REQUIRED",
                "code": token_code,
                "reason": f"审批 Token 校验失败（{token_code}）：请由人工专员重新签发未过期的 HMAC 审批凭证",
            }

    # Guardrail 3: Dry-run preview
    if dry_run:
        return await tool_preview_settlement_dry_run(
            dispute_id=dispute_id,
            order_id=order_id,
            action_type=action_type,
            refund_amount_str=str(amount),
            shipping_payer=shipping_payer,
            repo=repo,
        )

    # Guardrail 4: Idempotent check first — if exact idempotency_key already settled, return IDEMPOTENT_REPLAY
    existing_rows = await repo.list_settlements(dispute_id=dispute_id)
    dup_row = next((r for r in existing_rows if r["idempotency_key"] == idempotency_key), None)
    if dup_row is not None:
        metrics_registry.inc("settlement_total", labels={"status": "IDEMPOTENT_REPLAY"})
        return {
            "status": "IDEMPOTENT_REPLAY",
            "message": f"幂等键 {idempotency_key} 已执行过结算，安全拦截重复打款",
            "external_payment_id": dup_row.get("external_payment_id"),
            "ledger_record": dup_row,
        }

    # Guardrail 5: Cumulative refund cap across multiple disputes on the same order!
    prior_refunded = await repo.get_order_cumulative_refunded(order_id)
    if action_type != "REJECT_CLAIM" and (prior_refunded + amount) > paid_amount:
        metrics_registry.inc("settlement_total", labels={"status": "BLOCKED"})
        return {
            "status": "BLOCKED",
            "code": "EXCEEDS_CUMULATIVE_ORDER_CAP",
            "reason": f"同订单累计已退 ¥{prior_refunded} + 本次 ¥{amount} 超出订单实付上限 ¥{paid_amount}",
        }

    # Submit to Sandbox Payment Gateway with external idempotent payment ID
    pay_res = sandbox_payment_gateway.execute_refund(
        idempotency_key=idempotency_key,
        dispute_id=dispute_id,
        order_id=order_id,
        amount=amount,
    )

    inserted, row = await repo.insert_settlement_idempotent(
        idempotency_key=idempotency_key,
        dispute_id=dispute_id,
        order_id=order_id,
        action_type=action_type,
        amount=amount,
        shipping_payer=shipping_payer,
        approved_by=approver_id,
        approval_sig=approval_token,
        external_payment_id=pay_res["external_payment_id"],
        reconciliation_status=pay_res["reconciliation_status"],
    )
    if not inserted:
        metrics_registry.inc("settlement_total", labels={"status": "IDEMPOTENT_REPLAY"})
        return {
            "status": "IDEMPOTENT_REPLAY",
            "message": f"幂等键 {idempotency_key} 已执行过结算，安全拦截重复打款",
            "external_payment_id": row.get("external_payment_id"),
            "ledger_record": row,
        }

    metrics_registry.inc("settlement_total", labels={"status": "SUCCESS"})
    return {
        "status": "SUCCESS",
        "settled_amount": f"{amount:.2f}",
        "action_type": action_type,
        "shipping_payer": shipping_payer,
        "approved_by": approver_id,
        "idempotency_key": idempotency_key,
        "external_payment_id": pay_res["external_payment_id"],
        "reconciliation_status": pay_res["reconciliation_status"],
        "ledger_record": row,
    }


@mcp.tool()
async def preview_settlement_dry_run(
    dispute_id: str, order_id: str, action_type: str, refund_amount_str: str, shipping_payer: str = "NONE"
) -> dict[str, Any]:
    """[受控预演] 预览资金结算变更单、累计退款余额与人工签核要求，不落账。"""
    return await tool_preview_settlement_dry_run(dispute_id, order_id, action_type, refund_amount_str, shipping_payer)


@mcp.tool()
async def execute_settlement_refund(
    dispute_id: str,
    order_id: str,
    action_type: str,
    refund_amount_str: str,
    idempotency_key: str,
    shipping_payer: str = "NONE",
    dry_run: bool = True,
    approver_id: str = "AUTO_L1",
    approval_token: str | None = None,
) -> dict[str, Any]:
    """[受控资金写接口] 校验单笔/累计实付上限、带过期HMAC审批Token、外部支付幂等号并落账。"""
    return await tool_execute_settlement_refund(
        dispute_id=dispute_id,
        order_id=order_id,
        action_type=action_type,
        refund_amount_str=refund_amount_str,
        idempotency_key=idempotency_key,
        shipping_payer=shipping_payer,
        dry_run=dry_run,
        approver_id=approver_id,
        approval_token=approval_token,
    )


def build_http_app():
    return MCPBearerAuthMiddleware(mcp.streamable_http_app())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8102)
    args = parser.parse_args()
    uvicorn.run(build_http_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
