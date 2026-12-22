"""Async integration tests for default-off Stage 3 membership events (leave_0, join_0)."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import types
from collections import deque

import pytest

if importlib.util.find_spec("torch") is None and "edge_specsim.target_client" not in sys.modules:
    _stub = types.ModuleType("edge_specsim.target_client")
    _stub.VLLMCandidateVerifier = object
    sys.modules["edge_specsim.target_client"] = _stub
if importlib.util.find_spec("torch") is None and "edge_specsim.draft_worker" not in sys.modules:
    _dw = types.ModuleType("edge_specsim.draft_worker")
    _dw.DraftRequest = object
    _dw.DraftWorker = object
    sys.modules["edge_specsim.draft_worker"] = _dw
if importlib.util.find_spec("datasets") is None and "edge_specsim.dataset" not in sys.modules:
    _ds = types.ModuleType("edge_specsim.dataset")
    _ds.load_samples = lambda *a, **k: []
    _ds.shard_round_robin = lambda *a, **k: []
    sys.modules["edge_specsim.dataset"] = _ds

from edge_specsim.controller import OnlineController  # noqa: E402
from edge_specsim.lag_rule import (  # noqa: E402
    FILL_EMA_W,
    MEMBERSHIP_EVENT_TIME_MS,
    T_OUT_MS,
    LagRuleState,
    membership_event_setting,
)
from edge_specsim.models import ClientProfile, DraftResult, PromptSample, VerificationResult  # noqa: E402
from edge_specsim.simulator import EdgeSpecSimulator  # noqa: E402
from edge_specsim.verification_batcher import VerificationBatcher  # noqa: E402


class _FakeTarget:
    def __init__(self, batch_ms: float = 2000.0) -> None:
        self.batch_ms = batch_ms

    def set_confirmed_prefix(self, client_id, prefix):
        pass

    def verify_batch_sync(self, payload):
        per_req = self.batch_ms / max(1, len(payload))
        return [
            VerificationResult(
                accepted_length=len(draft.token_ids),
                committed_token_ids=list(draft.token_ids) + [99],
                committed_text="",
                target_latency_ms=per_req,
                reached_eos=False,
                finish_reason="length",
            )
            for _ctx, draft, _rem in payload
        ]


class _FakeWorker:
    async def reset_client(self, client_id: int) -> None:
        pass


def _make_client(cid: int) -> ClientProfile:
    return ClientProfile(
        client_id=cid,
        prompt_queue=deque([PromptSample(f"s{cid}", "gsm8k", "hi", 500)]),
        draft_model_id="d",
        draft_device_class="default",
        draft_tokens_per_second=100.0,
        draft_fixed_latency_ms=5.0,
        rtt_ms=20.0,
        uplink_mbps=50.0,
        downlink_mbps=50.0,
        uplink_base_snr_db=15.0,
        downlink_base_snr_db=15.0,
        uplink_snr_jitter_db=0.0,
        downlink_snr_jitter_db=0.0,
        snr_period_ms=1000.0,
        snr_phase_rad=0.0,
        wireless_weight=1.0,
        packet_loss=0.0,
    )


def _run_sim_with_event(event_name: str, num_clients: int = 4, end_ms: float = 70000.0,
                        batch_ms: float = 5000.0, t_event_ms: float = 60000.0):
    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    sim.clients = [_make_client(i) for i in range(num_clients)]
    sim._clients_by_id = {c.client_id: c for c in sim.clients}
    sim.workers = [_FakeWorker()]
    sim.target = _FakeTarget(batch_ms=batch_ms)
    sim._awaiting_verify = set()
    sim._done_clients = set()
    sim.stop_at_measurement_end = True
    sim.measurement_end_ms = end_ms
    sim.virtual_system_time_ms = 0.0
    sim.virtual_target_available_at_ms = 0.0
    sim.total_rounds = 0

    join_at = {0: t_event_ms} if event_name == "join_0" else {}
    leave_at = {0: t_event_ms} if event_name == "leave_0" else {}
    sim._membership_event = event_name
    sim._join_at_ms = dict(join_at)
    sim._leave_at_ms = dict(leave_at)
    sim._pending_joiners = set(join_at)
    sim._join_events = {}
    for cid, t_j in join_at.items():
        sim._clients_by_id[cid].virtual_time_ms = t_j

    sim.controller = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    sim.controller.capacity_dpp_load_ema = FILL_EMA_W
    sim._lag_rule = LagRuleState(
        client_ids=[c.client_id for c in sim.clients],
        theta=2.15, gmax=4, budget=100, bmax=32,
        client_draft_profiles={c.client_id: (5.0, 10.0) for c in sim.clients},
        join_at=join_at, leave_at=leave_at,
    )
    sim.controller.lag_rule = sim._lag_rule

    sim.verifier = VerificationBatcher(
        sim.target, max_batch_size=32, batch_wait_ms=0.0, verify_token_budget=100,
        scheduler_name="capacity_knapsack", service_time_model="batch_wall",
    )
    sim.verifier.dispatch_mode = "continuous"
    sim.verifier.causal_release_bound = True
    sim.verifier.wait_for_all_drafts = True
    sim.verifier.arrival_lower_bound = sim._next_arrival_lower_bound
    sim.verifier.clients_at_work = sim._clients_at_work
    sim.verifier.all_clients_waiting = sim._all_clients_waiting
    sim.verifier.server_queue.lag_rule = sim._lag_rule

    log: list[dict] = []

    async def fake_run_round(client: ClientProfile, round_id: int) -> bool:
        sim.total_rounds += 1
        start_ms = client.virtual_time_ms
        g = sim.controller.choose_gamma(client, sim.total_rounds)
        terms = dict(sim.controller.last_decision_terms)
        draft_ms = (5.0 + 10.0 * g) if g > 0 else 0.0
        arrival_ms = start_ms + draft_ms + client.rtt_ms / 2.0
        await asyncio.sleep(0)
        sim._awaiting_verify.add(client.client_id)
        meta, ver = await sim.verifier.submit(
            client.client_id, [0],
            DraftResult(client.client_id, [1] * g, [0.0] * g, "", 0.0, 0),
            client.remaining_tokens, server_arrival_ms=arrival_ms,
        )
        sim._awaiting_verify.discard(client.client_id)
        client.generated_for_sample += ver.useful_token_count
        vt = sim._advance_virtual_timeline(
            client, draft_ms, 0.0, 0.0, arrival_ms,
            meta.batch_ready_ms, meta.batch_start_ms, meta.verify_finish_ms,
        )
        sim.controller.observe_batch_fill(meta.batch_id, meta.batch_token_cost, meta.batch_token_budget)
        sim._lag_rule.on_receipt(client.client_id, ver.useful_token_count, vt["client_receive_ms"], arrival_ms, client.rtt_ms / 2.0)
        log.append({
            "cid": client.client_id,
            "start_ms": start_ms,
            "arrival_ms": arrival_ms,
            "batch_start_ms": meta.batch_start_ms,
            "rec_ms": vt["client_receive_ms"],
            "drafting": meta.clients_drafting,
            "active_size": meta.lag_rule_active_set_size,
            "S_0": sim._lag_rule.S.get(0),
            "lag_L_i": terms.get("lag_L_i"),
        })
        return False

    sim._run_round = fake_run_round  # type: ignore[method-assign]
    sim._write_results = lambda: None  # type: ignore[method-assign]
    asyncio.run(asyncio.wait_for(sim.run(), timeout=15.0))
    return sim, log


def test_membership_event_setting_validation():
    assert membership_event_setting({}) == ("none", {}, {})
    assert membership_event_setting({"membership_event": "none"}) == ("none", {}, {})
    assert membership_event_setting({"membership_event": "leave_0"}) == ("leave_0", {}, {0: MEMBERSHIP_EVENT_TIME_MS})
    assert membership_event_setting({"membership_event": "join_0"}) == ("join_0", {0: MEMBERSHIP_EVENT_TIME_MS}, {})
    assert membership_event_setting({"membership_event": "join_0"}, {"causal_batching": True}) == (
        "join_0", {0: MEMBERSHIP_EVENT_TIME_MS}, {}
    )
    with pytest.raises(ValueError, match="causal_batching: true"):
        membership_event_setting({"membership_event": "join_0"}, {"causal_batching": False})
    with pytest.raises(ValueError, match="causal_batching: true"):
        membership_event_setting({"membership_event": "join_0"}, {})
    for bad in ("leave_1", "join_6", True, 0, None):
        with pytest.raises(ValueError, match="membership_event"):
            membership_event_setting({"membership_event": bad})


def test_leave_0_stops_at_60s_no_deadlock_and_expires_after_tout():
    sim, log = _run_sim_with_event("leave_0", num_clients=4, end_ms=75000.0, batch_ms=1000.0, t_event_ms=60000.0)
    assert all(row["drafting"] == 0 for row in log)
    c0_rows = [r for r in log if r["cid"] == 0]
    assert c0_rows
    assert c0_rows[-1]["rec_ms"] >= 60000.0
    assert all(r["rec_ms"] < 60000.0 for r in c0_rows[:-1])
    # Staying clients continue past 60s and client 0 expires after T_out = 2000 ms
    assert 0 not in sim._lag_rule.active
    assert sim._lag_rule.active == {1, 2, 3}
    assert any(ev[0] == 0 and ev[1] >= c0_rows[-1]["rec_ms"] + T_OUT_MS for ev in sim._lag_rule.expired_events)


def test_join_0_starts_at_60s_with_47_of_48_active_no_deadlock_and_lifts_S():
    # Use 6 total clients (5 active initially + client 0 joining at 60000 ms)
    sim, log = _run_sim_with_event("join_0", num_clients=6, end_ms=70000.0, batch_ms=2000.0, t_event_ms=60000.0)
    assert all(row["drafting"] == 0 for row in log)
    before_60 = [r for r in log if r["batch_start_ms"] < 60000.0]
    assert before_60
    assert all(r["active_size"] == 5 for r in before_60)
    assert all(r["cid"] != 0 for r in before_60)

    c0_rows = [r for r in log if r["cid"] == 0]
    assert c0_rows
    assert c0_rows[0]["start_ms"] == 60000.0
    assert c0_rows[0]["lag_L_i"] == 0.0
    # After admission, S_0 is lifted to the mean of the active set (strictly > 0)
    assert c0_rows[0]["S_0"] > 0.0
    assert sim._lag_rule.active == {0, 1, 2, 3, 4, 5}


def test_join_0_does_not_wake_prematurely_on_out_of_order_arrival():
    """c1@60010 arrives before c2@59995 while free_ms=59990, t_join=60000.
    c0 must NOT wake prematurely; c2@59995 runs with clients_drafting == 0."""
    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    sim.clients = [_make_client(i) for i in range(3)]
    sim._clients_by_id = {c.client_id: c for c in sim.clients}
    sim.clients[0].virtual_time_ms = 60000.0
    sim.clients[1].virtual_time_ms = 60010.0
    sim.clients[2].virtual_time_ms = 59995.0
    sim._awaiting_verify = {1}
    sim._done_clients = set()
    sim._pending_joiners = {0}
    sim._join_at_ms = {0: 60000.0}
    sim._join_events = {0: asyncio.Event()}

    v = VerificationBatcher(_FakeTarget(batch_ms=5.0), max_batch_size=32, batch_wait_ms=0.0,
                            verify_token_budget=100, scheduler_name="capacity_knapsack",
                            service_time_model="batch_wall")
    v.dispatch_mode = "continuous"
    v.causal_release_bound = True
    v.wait_for_all_drafts = True
    v.server_available_at_ms = 59990.0
    v.arrival_lower_bound = sim._next_arrival_lower_bound
    v.clients_at_work = sim._clients_at_work
    sim.verifier = v

    # c1@60010 is queued, c2 is still at 59995 -> other_bound = 59995 < 60000 -> c0 must NOT wake
    from edge_specsim.verification_queue import VerificationRequest
    req1 = VerificationRequest(1, 60010.0, 0, [], 1.0, None, 0.5, [], [0], DraftResult(1, [], [], "", 0.0, 0), 10, None)  # type: ignore[arg-type]
    v.server_queue.push(req1)
    assert sim._next_arrival_lower_bound() == 59995.0
    assert not sim._join_events[0].is_set()
    assert v._clients_drafting() == 1  # only c2

    # c2 submits at 59995 -> head_ms is now 59995 < 60000 -> c0 stays pending, clients_drafting == 0
    sim._awaiting_verify.add(2)
    req2 = VerificationRequest(2, 59995.0, 0, [], 1.0, None, 0.5, [], [0], DraftResult(2, [], [], "", 0.0, 0), 10, None)  # type: ignore[arg-type]
    v.server_queue.push(req2)
    assert sim._next_arrival_lower_bound() == 60000.0
    assert not sim._join_events[0].is_set()
    assert v._clients_drafting() == 0

    # Also test _released_bound blocking premature wake when c2 is released at 59998 < 60000
    v.server_queue.waiting = [req1]
    sim._awaiting_verify.discard(2)
    sim.clients[2].virtual_time_ms = 60050.0  # stale/not yet updated, released bound holds 59998
    v._released_bound[2] = 59998.0
    assert sim._next_arrival_lower_bound() == 60000.0
    assert not sim._join_events[0].is_set()

    # Once released bound advances to >= 60000, head_ms=60010 >= 60000 AND other_bound >= 60000 -> c0 wakes
    v._released_bound[2] = 60000.0
    sim._wake_ready_joiners()
    assert sim._join_events[0].is_set()


def test_leave_0_increments_samples_completed_on_eos():
    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    c = _make_client(0)
    c.prompt_queue = deque([PromptSample("s0", "gsm8k", "hi", 1)])
    sim.clients = [c]
    sim.workers = [_FakeWorker()]
    sim.target = _FakeTarget()
    sim.stop_at_measurement_end = False
    sim.measurement_end_ms = None
    sim._leave_at_ms = {0: 60000.0}
    sim._lag_rule = LagRuleState([0], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5, 10)}, leave_at={0: 60000.0})

    async def one_round(client, rid):
        client.virtual_time_ms = 60010.0
        client.generated_for_sample += 1
        return True  # reached_eos

    sim._run_round = one_round  # type: ignore[method-assign]
    asyncio.run(sim._run_client_rounds(c))
    assert c.samples_completed == 1


def test_membership_event_none_matches_absent_bit_identically():
    ev_absent, j_absent, l_absent = membership_event_setting({}, {"causal_batching": True})
    ev_none, j_none, l_none = membership_event_setting({"membership_event": "none"}, {"causal_batching": True})
    assert (ev_absent, j_absent, l_absent) == (ev_none, j_none, l_none) == ("none", {}, {})
    _, log_a = _run_sim_with_event(ev_absent, num_clients=3, end_ms=10000.0, batch_ms=2000.0)
    _, log_b = _run_sim_with_event(ev_none, num_clients=3, end_ms=10000.0, batch_ms=2000.0)
    assert log_a == log_b


def test_fanout_dyn_membership_event_settings():
    ev510, j510, l510 = membership_event_setting(
        {"membership_event": "fanout_dyn_510s"}, {"causal_batching": True}
    )
    assert ev510 == "fanout_dyn_510s"
    assert len(j510) == 48
    assert all(j510[c] == 150000.0 for c in range(16, 48))
    assert all(j510[c] == 270000.0 for c in range(48, 64))
    assert len(l510) == 40
    assert all(l510[c] == 390000.0 for c in range(24, 64))

    evsmk, jsmk, lsmk = membership_event_setting(
        {"membership_event": "fanout_dyn_smoke"}, {"causal_batching": True}
    )
    assert evsmk == "fanout_dyn_smoke"
    assert all(jsmk[c] == 30000.0 for c in range(16, 48))
    assert all(jsmk[c] == 45000.0 for c in range(48, 64))
    assert all(lsmk[c] == 60000.0 for c in range(24, 64))

    for ev in ("fanout_dyn_510s", "fanout_dyn_smoke", "native_dyn_510s"):
        with pytest.raises(ValueError, match="causal_batching: true"):
            membership_event_setting({"membership_event": ev}, {"causal_batching": False})

    evnat, jnat, lnat = membership_event_setting(
        {"membership_event": "native_dyn_510s"}, {"causal_batching": True}
    )
    assert evnat == "native_dyn_510s"
    assert len(jnat) == 112
    assert all(jnat[c] == 150000.0 for c in range(16, 64))
    assert all(jnat[c] == 270000.0 for c in range(64, 128))
    assert len(lnat) == 96
    assert all(lnat[c] == 390000.0 for c in range(32, 128))


def _run_fanout_dyn_smoke_arm(arm: str, end_ms: float = 75000.0, batch_ms: float = 1000.0):
    from edge_specsim.lag_rule import BetaFairRAState

    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    sim.clients = [_make_client(i) for i in range(64)]
    sim._clients_by_id = {c.client_id: c for c in sim.clients}
    sim.workers = [_FakeWorker()]
    sim.target = _FakeTarget(batch_ms=batch_ms)
    sim._awaiting_verify = set()
    sim._done_clients = set()
    sim.stop_at_measurement_end = True
    sim.measurement_end_ms = end_ms
    sim.virtual_system_time_ms = 0.0
    sim.virtual_target_available_at_ms = 0.0
    sim.total_rounds = 0

    ev, join_at, leave_at = membership_event_setting(
        {"membership_event": "fanout_dyn_smoke"}, {"causal_batching": True}
    )
    sim._membership_event = ev
    sim._join_at_ms = dict(join_at)
    sim._leave_at_ms = dict(leave_at)
    sim._pending_joiners = set(join_at)
    sim._join_events = {}
    for cid, t_j in join_at.items():
        sim._clients_by_id[cid].virtual_time_ms = t_j
    sim._active_client_ids = {c.client_id for c in sim.clients if c.client_id not in sim._pending_joiners}

    sim.controller = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=9.7, server_price_scale=0.02, policy="capacity_dpp")
    sim.controller.capacity_dpp_clients = list(sim.clients)
    sim.controller.capacity_dpp_active_client_ids = sim._active_client_ids
    sim.controller.capacity_dpp_z_relative = True
    sim.controller.capacity_dpp_z_weight = 500.0
    sim.controller.capacity_dpp_z_load_damping = 0.8
    sim.controller.capacity_dpp_load_ema = FILL_EMA_W

    draft_profiles = {c.client_id: (5.0, 10.0) for c in sim.clients}
    if arm == "ra":
        sim._lag_rule = LagRuleState(
            client_ids=[c.client_id for c in sim.clients],
            theta=2.15, gmax=4, budget=100, bmax=32,
            client_draft_profiles=draft_profiles,
            join_at=join_at, leave_at=leave_at,
        )
    elif arm == "beta1_ra":
        sim._lag_rule = BetaFairRAState(
            client_ids=[c.client_id for c in sim.clients],
            theta=2.15, gmax=4, budget=100, bmax=32,
            client_draft_profiles=draft_profiles,
            join_at=join_at, leave_at=leave_at,
        )
    else:
        assert arm == "lift"
        sim._lag_rule = None

    sim.controller.lag_rule = sim._lag_rule

    sim.verifier = VerificationBatcher(
        sim.target, max_batch_size=32, batch_wait_ms=0.0, verify_token_budget=100,
        scheduler_name="capacity_knapsack", service_time_model="batch_wall",
    )
    sim.verifier.dispatch_mode = "continuous"
    sim.verifier.causal_release_bound = True
    sim.verifier.wait_for_all_drafts = True
    sim.verifier.arrival_lower_bound = sim._next_arrival_lower_bound
    sim.verifier.clients_at_work = sim._clients_at_work
    sim.verifier.all_clients_waiting = sim._all_clients_waiting
    sim.verifier.server_queue.lag_rule = sim._lag_rule

    log: list[dict] = []

    async def fake_run_round(client: ClientProfile, round_id: int) -> bool:
        sim.total_rounds += 1
        start_ms = client.virtual_time_ms
        g = sim.controller.choose_gamma(client, sim.total_rounds)
        draft_ms = (5.0 + 10.0 * g) if g > 0 else 0.0
        arrival_ms = start_ms + draft_ms + client.rtt_ms / 2.0
        await asyncio.sleep(0)
        sim._awaiting_verify.add(client.client_id)
        meta, ver = await sim.verifier.submit(
            client.client_id, [0],
            DraftResult(client.client_id, [1] * g, [0.0] * g, "", 0.0, 0),
            client.remaining_tokens, server_arrival_ms=arrival_ms,
        )
        sim._awaiting_verify.discard(client.client_id)
        client.generated_for_sample += ver.useful_token_count
        vt = sim._advance_virtual_timeline(
            client, draft_ms, 0.0, 0.0, arrival_ms,
            meta.batch_ready_ms, meta.batch_start_ms, meta.verify_finish_ms,
        )
        sim.controller.observe_batch_fill(meta.batch_id, meta.batch_token_cost, meta.batch_token_budget)
        if sim._lag_rule is not None:
            sim._lag_rule.on_receipt(
                client.client_id, ver.useful_token_count, vt["client_receive_ms"], arrival_ms, client.rtt_ms / 2.0
            )
        else:
            sim.controller.observe_completion(client, vt["client_receive_ms"], ver.useful_token_count)
        log.append({
            "cid": client.client_id,
            "start_ms": start_ms,
            "rec_ms": vt["client_receive_ms"],
            "drafting": meta.clients_drafting,
        })
        return False

    sim._run_round = fake_run_round  # type: ignore[method-assign]
    sim._write_results = lambda: None  # type: ignore[method-assign]
    asyncio.run(asyncio.wait_for(sim.run(), timeout=30.0))
    return sim, log


@pytest.mark.parametrize("arm", ["ra", "lift", "beta1_ra"])
def test_fanout_dyn_smoke_all_three_arms(arm):
    sim, log = _run_fanout_dyn_smoke_arm(arm)
    assert log
    assert all(r["drafting"] == 0 for r in log)

    first_start = {}
    last_rec = {}
    for r in log:
        cid = r["cid"]
        if cid not in first_start:
            first_start[cid] = r["start_ms"]
        last_rec[cid] = r["rec_ms"]

    # Every one of the 64 clients participated in its phase
    assert set(first_start) == set(range(64))
    assert all(first_start[c] == 0.0 for c in range(16))
    assert all(first_start[c] == 30000.0 for c in range(16, 48))
    assert all(first_start[c] == 45000.0 for c in range(48, 64))

    # Leavers 24..63 stopped after their first receipt >= 60000 ms; 0..23 continued until end_ms
    for c in range(24, 64):
        c_recs = [r["rec_ms"] for r in log if r["cid"] == c]
        assert c_recs[-1] >= 60000.0
        assert all(t < 60000.0 for t in c_recs[:-1])
    for c in range(24):
        assert last_rec[c] >= 70000.0

    if sim._lag_rule is not None:
        assert sim._lag_rule.active == set(range(24))


def test_lift_active_client_mask_for_relative_z():
    clients = [_make_client(i) for i in range(4)]
    clients[0].z_queue = 10.0
    clients[1].z_queue = 20.0
    clients[2].z_queue = 100.0  # inactive leaver/joiner
    clients[3].z_queue = 100.0

    ctrl = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    ctrl.capacity_dpp_z_relative = True
    ctrl.capacity_dpp_z_weight = 1.0
    ctrl.capacity_dpp_clients = clients

    # Default None = all 4 clients (mean = 57.5)
    assert math.isclose(ctrl.capacity_dpp_gamma_z(clients[0]), 10.0 - 57.5, abs_tol=1e-12)

    # With active mask {0, 1}, mean = 15.0 (inactive clients 2, 3 do not bias mean)
    ctrl.capacity_dpp_active_client_ids = {0, 1}
    assert math.isclose(ctrl.capacity_dpp_gamma_z(clients[0]), 10.0 - 15.0, abs_tol=1e-12)
    assert math.isclose(ctrl.capacity_dpp_gamma_z(clients[1]), 20.0 - 15.0, abs_tol=1e-12)


def test_lift_join_active_mean_setting_and_joiner_z_init():
    from edge_specsim.lag_rule import lift_join_active_mean_setting

    assert lift_join_active_mean_setting({}) is False
    assert lift_join_active_mean_setting({"lift_join_active_mean": False}) is False
    assert lift_join_active_mean_setting({"lift_join_active_mean": True, "policy": "capacity_dpp"}) is True

    with pytest.raises(ValueError, match="lift_join_active_mean must be true or false"):
        lift_join_active_mean_setting({"lift_join_active_mean": "true"})
    with pytest.raises(ValueError, match="lag_rule: false"):
        lift_join_active_mean_setting({"lift_join_active_mean": True, "policy": "capacity_dpp", "lag_rule": True})
    with pytest.raises(ValueError, match="beta_fair_ra: false"):
        lift_join_active_mean_setting({"lift_join_active_mean": True, "policy": "capacity_dpp", "beta_fair_ra": True})
    with pytest.raises(ValueError, match="capacity_dpp"):
        lift_join_active_mean_setting({"lift_join_active_mean": True, "policy": "wisp"})

    # Verify _init_joiner_active_mean_z sets joiner's z_queue to active-set mean and clears _slot_state
    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    sim.clients = [_make_client(i) for i in range(4)]
    sim._clients_by_id = {c.client_id: c for c in sim.clients}
    sim.clients[0].z_queue = 12.0
    sim.clients[1].z_queue = 24.0
    sim.clients[2].z_queue = 0.0   # joiner
    sim.clients[3].z_queue = 999.0  # inactive
    sim._active_client_ids = {0, 1}
    sim.controller = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=11.0, server_price_scale=0.02, policy="capacity_dpp")
    sim.controller._slot_state[2] = (5, 0.0, 0)

    sim._init_joiner_active_mean_z(sim.clients[2])
    assert math.isclose(sim.clients[2].z_queue, 18.0, abs_tol=1e-12)
    assert 2 not in sim.controller._slot_state
    # Subsequent observe_completion starts cleanly from z_queue=18.0
    sim.controller.observe_completion(sim.clients[2], client_receive_ms=150100.0, useful_tokens=2)
    assert sim.controller._slot_state[2][1] == pytest.approx(18.0)

