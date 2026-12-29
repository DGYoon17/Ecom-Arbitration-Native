from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from engine.config import settings


def sign_payment_webhook(external_payment_id: str, order_id: str, amount_str: str, status: str) -> str:
    """Compute HMAC-SHA256 webhook signature simulating an external payment provider callback."""
    norm_amt = f"{Decimal(amount_str):.2f}"
    payload = f"{external_payment_id}|{order_id}|{norm_amt}|{status}".encode("utf-8")
    secret = settings.payment_webhook_secret.encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def verify_payment_webhook(
    external_payment_id: str, order_id: str, amount_str: str, status: str, signature: str | None
) -> bool:
    if not signature or not settings.payment_webhook_secret:
        return False
    expected = sign_payment_webhook(external_payment_id, order_id, amount_str, status)
    return hmac.compare_digest(signature.strip(), expected)


class SandboxPaymentGateway:
    """
    Deterministic Payment Platform Sandbox Adapter:
    - Generates an idempotent external_payment_id bound strictly to idempotency_key.
    - Simulates external settlement submission and signed async reconciliation callbacks.
    """

    def execute_refund(
        self,
        idempotency_key: str,
        dispute_id: str,
        order_id: str,
        amount: Decimal,
    ) -> dict[str, Any]:
        digest = hashlib.sha256(f"{idempotency_key}|{order_id}".encode("utf-8")).hexdigest()[:12].upper()
        external_payment_id = f"PAY-SBX-{digest}"
        return {
            "gateway": "SANDBOX_PAY",
            "external_payment_id": external_payment_id,
            "idempotency_key": idempotency_key,
            "dispute_id": dispute_id,
            "order_id": order_id,
            "amount": f"{amount:.2f}",
            "reconciliation_status": "PENDING_CALLBACK" if amount > Decimal("0.00") else "RECONCILED",
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }


sandbox_payment_gateway = SandboxPaymentGateway()
