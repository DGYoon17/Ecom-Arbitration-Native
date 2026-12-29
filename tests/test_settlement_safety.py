from __future__ import annotations

import asyncio

import pytest

from data_seed.seed_business_db import seed_all
from infra.sqlite_store import SQLiteArbitrationStore
from mcp_servers.settlement_mcp import (
    sign_approval_token,
    tool_execute_settlement_refund,
    tool_preview_settlement_dry_run,
)


@pytest.fixture
async def repo(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "test_settle.db"))
    await store.init_schema()
    await seed_all(store)
    yield store
    await store.close()


async def test_over_paid_amount_blocked(repo):
    # ORD-1001 paid_amount = 39.90
    res = await tool_execute_settlement_refund(
        dispute_id="DSP-CAP-1",
        order_id="ORD-1001",
        action_type="FULL_REFUND",
        refund_amount_str="999.00",
        idempotency_key="settle:DSP-CAP-1",
        dry_run=False,
        approver_id="AUTO_L1",
        repo=repo,
    )
    assert res["status"] == "BLOCKED"
    assert res["code"] == "EXCEEDS_PAID_AMOUNT"


async def test_above_auto_cap_requires_valid_hmac_signature(repo):
    # ORD-2001 paid_amount = 299.00 (> 50.00 auto cap)
    preview = await tool_preview_settlement_dry_run(
        dispute_id="DSP-SIG-1",
        order_id="ORD-2001",
        action_type="RETURN_REFUND",
        refund_amount_str="299.00",
        repo=repo,
    )
    assert preview["status"] == "DRY_RUN_OK"
    assert preview["requires_human_signature"] is True

    # Unsigned attempt -> AUTH_REQUIRED
    blocked = await tool_execute_settlement_refund(
        dispute_id="DSP-SIG-1",
        order_id="ORD-2001",
        action_type="RETURN_REFUND",
        refund_amount_str="299.00",
        idempotency_key="settle:DSP-SIG-1",
        dry_run=False,
        approver_id="AUTO_L1",
        approval_token=None,
        repo=repo,
    )
    assert blocked["status"] == "AUTH_REQUIRED"

    # Tampered signature -> AUTH_REQUIRED
    tampered = await tool_execute_settlement_refund(
        dispute_id="DSP-SIG-1",
        order_id="ORD-2001",
        action_type="RETURN_REFUND",
        refund_amount_str="299.00",
        idempotency_key="settle:DSP-SIG-1",
        dry_run=False,
        approver_id="SPEC_01",
        approval_token="deadbeef1234",
        repo=repo,
    )
    assert tampered["status"] == "AUTH_REQUIRED"

    # Valid HMAC token -> SUCCESS
    valid_token = sign_approval_token("DSP-SIG-1", "299.00", "SPEC_01")
    ok = await tool_execute_settlement_refund(
        dispute_id="DSP-SIG-1",
        order_id="ORD-2001",
        action_type="RETURN_REFUND",
        refund_amount_str="299.00",
        idempotency_key="settle:DSP-SIG-1",
        dry_run=False,
        approver_id="SPEC_01",
        approval_token=valid_token,
        repo=repo,
    )
    assert ok["status"] == "SUCCESS"
    assert ok["settled_amount"] == "299.00"


async def test_concurrent_idempotent_settlement_single_payout(repo):
    async def call_once():
        return await tool_execute_settlement_refund(
            dispute_id="DSP-IDEMP-1",
            order_id="ORD-1001",
            action_type="FULL_REFUND",
            refund_amount_str="39.90",
            idempotency_key="settle:DSP-IDEMP-1:FULL_REFUND",
            dry_run=False,
            approver_id="AUTO_L1",
            repo=repo,
        )

    results = await asyncio.gather(*[call_once() for _ in range(10)])
    statuses = [r["status"] for r in results]
    assert statuses.count("SUCCESS") == 1
    assert statuses.count("IDEMPOTENT_REPLAY") == 9
    ledger = await repo.list_settlements(dispute_id="DSP-IDEMP-1")
    assert len(ledger) == 1
