from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from data_seed.seed_business_db import seed_all
from engine.event_store import EventStore
from engine.fsm import DisputeStatus, DurableArbitrationFSM, IllegalTransitionError, OptimisticLockError
from infra.sqlite_store import SQLiteArbitrationStore
from workers.timeout_worker import scan_expired_disputes


@pytest.fixture
async def repo(tmp_path):
    store = SQLiteArbitrationStore(str(tmp_path / "test_fsm.db"))
    await store.init_schema()
    await seed_all(store)
    yield store
    await store.close()


async def test_illegal_transition_blocked(repo):
    fsm = DurableArbitrationFSM(repo)
    inst = await fsm.create_instance("DSP-ILL-1", "ORD-1001", {"buyer_claim": "test"})
    # INIT -> SETTLING directly is forbidden!
    with pytest.raises(IllegalTransitionError):
        await fsm.transition(
            dispute_id="DSP-ILL-1",
            expected_version=inst["version"],
            to_status=DisputeStatus.SETTLING,
            state_patch={},
            event_type="ILLEGAL_JUMP",
            actor="ATTACKER",
        )


async def test_optimistic_lock_concurrent_race(repo):
    fsm = DurableArbitrationFSM(repo)
    inst = await fsm.create_instance("DSP-RACE-1", "ORD-1001", {"buyer_claim": "race"})
    expected_v = inst["version"]

    async def worker(idx: int) -> str:
        try:
            await fsm.transition(
                dispute_id="DSP-RACE-1",
                expected_version=expected_v,
                to_status=DisputeStatus.INVESTIGATING,
                state_patch={"winner": idx},
                event_type="RACE_STEP",
                actor=f"W_{idx}",
            )
            return "WIN"
        except OptimisticLockError:
            return "CONFLICT"

    results = await asyncio.gather(*[worker(i) for i in range(8)])
    assert results.count("WIN") == 1
    assert results.count("CONFLICT") == 7


async def test_event_sourcing_time_travel_replay_and_timeout(repo):
    fsm = DurableArbitrationFSM(repo)
    store = EventStore(repo)
    inst = await fsm.create_instance("DSP-TT-1", "ORD-2002", {"step_note": "created"})
    inst = await fsm.transition(
        "DSP-TT-1", inst["version"], DisputeStatus.INVESTIGATING, {"step_note": "investigating"}, "INV", "SYS"
    )
    past_deadline = datetime.now(timezone.utc) - timedelta(minutes=5)
    inst = await fsm.transition(
        "DSP-TT-1",
        inst["version"],
        DisputeStatus.WAITING_EVIDENCE,
        {"step_note": "waiting_buyer"},
        "WAIT",
        "AGENT_L2",
        wait_deadline=past_deadline,
    )

    # Timeout worker automatically escalates expired WAITING_EVIDENCE -> WAITING_HITL
    scan_res = await scan_expired_disputes(repo=repo)
    assert "DSP-TT-1" in scan_res["escalated"]

    # Replay seq=0, seq=1, seq=2, seq=3
    s0 = await store.replay_to_seq("DSP-TT-1", target_seq=0)
    s2 = await store.replay_to_seq("DSP-TT-1", target_seq=2)
    s_latest = await store.replay_to_seq("DSP-TT-1")

    assert s0["status_at_seq"] == "INIT"
    assert s0["reconstructed_state"]["step_note"] == "created"
    assert s2["status_at_seq"] == "WAITING_EVIDENCE"
    assert s_latest["status_at_seq"] == "WAITING_HITL"
    assert s_latest["total_events"] == 4
