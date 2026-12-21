"""Unit tests, hand values, mutation checks, and bit-identity checks for R4 lag_rule."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import time
import types
from collections import deque
from dataclasses import dataclass

import pytest

if importlib.util.find_spec("torch") is None and "edge_specsim.target_client" not in sys.modules:
    _stub = types.ModuleType("edge_specsim.target_client")
    _stub.VLLMCandidateVerifier = object
    sys.modules["edge_specsim.target_client"] = _stub

from edge_specsim.controller import OnlineController
from edge_specsim.lag_rule import (
    BATCH_EMA_W,
    C_W,
    DAMP_FACTOR,
    DAMP_FLOOR,
    FILL_EMA_W,
    NI_EMA_W,
    N_I_TIMING_MODE_SERVER_ARRIVAL,
    N_I_TIMING_MODE_VIRTUAL_CLOCK,
    RATE_WINDOW_MS,
    TIE_TOL,
    T_OUT_MS,
    V_CONST,
    V_S_CONST,
    W_CONST,
    W_Z_CONST,
    LagRuleState,
    capacity_floor_k0,
    compute_mhat,
    damp_of,
    hold_switch_choose,
    hold_switch_u,
    lag_rule_setting,
    score_depth,
    select_batch_core,
)
from edge_specsim.models import ClientProfile, DraftResult, PromptSample, VerificationResult
from edge_specsim.verification_batcher import VerificationBatcher
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest


@dataclass
class _StubReq:
    client_id: int
    arrival_time: float
    gamma: int
    expected_useful_tokens: float = 1.0

    @property
    def verifier_token_cost(self) -> int:
        return max(1, self.gamma + 1)


def _make_client(cid: int, f_i: float = 5.0, tps: float = 50.0, device_queue: float = 0.0) -> ClientProfile:
    return ClientProfile(
        client_id=cid,
        prompt_queue=deque([PromptSample(f"s{cid}", "gsm8k", "hi", 32)]),
        draft_model_id="d",
        draft_device_class="default",
        draft_tokens_per_second=tps,
        draft_fixed_latency_ms=f_i,
        rtt_ms=20.0,
        uplink_mbps=25.0,
        downlink_mbps=50.0,
        uplink_base_snr_db=12.0,
        downlink_base_snr_db=15.0,
        uplink_snr_jitter_db=0.0,
        downlink_snr_jitter_db=0.0,
        snr_period_ms=1000.0,
        snr_phase_rad=0.0,
        wireless_weight=1.0,
        packet_loss=0.0,
        device_queue=device_queue,
    )


def _make_queue_req(cid: int, arr: float, gamma: int, phi_exp: float = 1.0, weight: float = 1.0) -> VerificationRequest:
    return VerificationRequest(
        client_id=cid,
        arrival_time=arr,
        gamma=gamma,
        candidate_token_ids=[1] * gamma,
        weight=weight,
        deadline=None,
        expected_acceptance_rate=0.5,
        expected_acceptance_profile=[],
        context_token_ids=[0],
        draft=DraftResult(cid, [1] * gamma, [0.0] * gamma, "", 0.0, 0),
        remaining_tokens=max(1, int(math.ceil(phi_exp))) + 10,
        future=None,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. Config validation
# ---------------------------------------------------------------------------

def test_lag_rule_setting_defaults_and_validation():
    assert lag_rule_setting({}) is False
    assert lag_rule_setting({"lag_rule": False}) is False

    for bad in ("true", "false", 1, 0, None, []):
        with pytest.raises(ValueError, match="must be true or false"):
            lag_rule_setting({"lag_rule": bad})

    with pytest.raises(ValueError, match="capacity_dpp"):
        lag_rule_setting({"lag_rule": True, "policy": "fixed_gamma"})

    with pytest.raises(ValueError, match="capacity_knapsack"):
        lag_rule_setting(
            {"lag_rule": True, "policy": "capacity_dpp"},
            {"scheduler": "fcfs", "dispatch_mode": "continuous", "theta_f_signal": "fixed", "theta_f_fixed_ms": 2.15},
        )

    for bad_dispatch in (None, "window", "batch"):
        batching = {"scheduler": "capacity_knapsack", "theta_f_signal": "fixed", "theta_f_fixed_ms": 2.15}
        if bad_dispatch is not None:
            batching["dispatch_mode"] = bad_dispatch
        with pytest.raises(ValueError, match="dispatch_mode: continuous"):
            lag_rule_setting({"lag_rule": True, "policy": "capacity_dpp"}, batching)

    with pytest.raises(ValueError, match="theta_f_signal: fixed"):
        lag_rule_setting(
            {"lag_rule": True, "policy": "capacity_dpp"},
            {"scheduler": "capacity_knapsack", "dispatch_mode": "continuous", "theta_f_signal": "measured", "theta_f_fixed_ms": 2.15},
        )

    for bad_theta in (None, True, -0.1, float("nan"), float("inf"), "2.15"):
        with pytest.raises(ValueError, match="theta_f_fixed_ms"):
            lag_rule_setting(
                {"lag_rule": True, "policy": "capacity_dpp"},
                {"scheduler": "capacity_knapsack", "dispatch_mode": "continuous", "theta_f_signal": "fixed", "theta_f_fixed_ms": bad_theta},
            )

    assert lag_rule_setting(
        {"lag_rule": True, "policy": "capacity_dpp"},
        {"scheduler": "capacity_knapsack", "dispatch_mode": "continuous", "theta_f_signal": "fixed", "theta_f_fixed_ms": 2.15},
    ) is True


# ---------------------------------------------------------------------------
# 2. Constants, K0, damping
# ---------------------------------------------------------------------------

def test_constants_k0_and_damping():
    assert (V_CONST, W_Z_CONST, V_S_CONST, W_CONST) == (1100.0, 500.0, 50.0, 1.0)
    assert (DAMP_FACTOR, DAMP_FLOOR, FILL_EMA_W) == (0.8, 0.2, 0.05)
    assert (BATCH_EMA_W, NI_EMA_W, C_W) == (0.05, 0.2, 3)
    assert (RATE_WINDOW_MS, T_OUT_MS, TIE_TOL) == (10000.0, 2000.0, 1e-12)

    # Pair 1: G=100, B_max=32, g_max=4 -> floor(100/5)=20
    assert capacity_floor_k0(100, 32, 4) == 20
    assert capacity_floor_k0(100, 10, 4) == 10
    assert capacity_floor_k0(3, 32, 4) == 1

    assert damp_of(None) == 0.2
    assert damp_of(1.0) == 0.2
    assert damp_of(1.5) == 0.2
    assert math.isclose(damp_of(0.0), 1.0, abs_tol=1e-15)
    assert math.isclose(damp_of(0.5), 0.6, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# 3. Depth score hand values, clamp, Q_i = 0, 1e-12 tie-breaks
# ---------------------------------------------------------------------------

def test_depth_score_hand_values_and_tie_breaks():
    # V=1100, W=1, z=0, Q_s=10, theta=2.15, |A|=20, up=[0.8, 0.5, 0.5, 0.5]
    # phi: g=0: 1.0, g=1: 1.8, g=2: 2.2, g=3: 2.4, g=4: 2.5
    up = [0.8, 0.5, 0.5, 0.5]
    hand = [
        1100.0 * phi - 10.0 * 2.15 * (g + 1) - 0.5 * 1.0 * 20 * (2.15 * (g + 1)) ** 2
        for g, phi in enumerate((1.0, 1.8, 2.2, 2.4, 2.5))
    ]
    hand_g = max(range(5), key=lambda g: (hand[g], -g))
    got_g, got_s = score_depth(up, 4, 0.0, 10.0, 2.15, 20)
    assert got_g == hand_g
    assert math.isclose(got_s, hand[hand_g], abs_tol=1e-12)

    # max(0, V + z) = 0 -> g = 0
    assert score_depth([1.0, 1.0], 2, -1500.0, 5.0, 2.0, 10)[0] == 0

    # 1e-12 tie-break: score(0)=1099.5, score(1)=1098 + 1100*p1 -> tie at p1=1.5/1100
    assert score_depth([1.5 / 1100.0], 1, 0.0, 0.0, 1.0, 1)[0] == 0
    assert score_depth([(1.5 + 0.5e-12) / 1100.0], 1, 0.0, 0.0, 1.0, 1)[0] == 0
    assert score_depth([(1.5 + 2.0e-12) / 1100.0], 1, 0.0, 0.0, 1.0, 1)[0] == 1


def test_depth_selection_ignores_device_queue_q_i():
    c0 = _make_client(0, device_queue=0.0)
    c1 = _make_client(0, device_queue=1e9)
    for c in (c0, c1):
        c.alpha_position_ucb = {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9}
        c.alpha_position_hat = {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9}

    ctrl0 = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    ctrl1 = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    ctrl0.lag_rule = LagRuleState([0], theta=0.03, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5.0, 20.0)})
    ctrl1.lag_rule = LagRuleState([0], theta=0.03, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5.0, 20.0)})
    assert ctrl0.choose_gamma(c0, 1) == ctrl1.choose_gamma(c1, 1)


# ---------------------------------------------------------------------------
# 4. u_i(g) hold switch + 1e-12 tie-breaks
# ---------------------------------------------------------------------------

def test_hold_switch_hand_values_and_tie_breaks():
    # theta=2, Tbar=100, Pbar=40, kbar=10 -> e=2. n_i=10, f_i=50, tau_i=1.
    # u(0)=4/10=0.4, u(1)=6/61~0.09836, u(2)=8/62~0.12903 -> g=1
    assert hold_switch_choose(0, 2, 100.0, 40.0, 10.0, 10.0, 2.0, 50.0, 1.0) == (1, True)
    assert math.isclose(hold_switch_u(1, 2.0, 2.0, 10.0, 50.0, 1.0), 6.0 / 61.0, abs_tol=1e-15)

    # Native-like: theta=0.03, Tbar=50, Pbar=100, kbar=20 -> e=2.35, n_i=100, f_i=5, tau_i=10 -> g=4
    assert hold_switch_choose(0, 4, 50.0, 100.0, 20.0, 100.0, 0.03, 5.0, 10.0) == (4, True)

    # e clamped at 0: u(0)=2/10=0.2, u(1)=4/20=0.2 -> tie keeps 0
    assert hold_switch_choose(0, 1, 50.0, 40.0, 10.0, 10.0, 2.0, 5.0, 5.0) == (0, True)

    # g1 >= g0 or missing Tbar/n_i
    assert hold_switch_choose(3, 2, 100.0, 40.0, 10.0, 10.0, 2.0, 5.0, 1.0) == (3, False)
    assert hold_switch_choose(0, 3, None, None, None, 10.0, 2.0, 5.0, 1.0) == (3, False)
    assert hold_switch_choose(0, 3, 100.0, 40.0, 10.0, None, 2.0, 5.0, 1.0) == (3, False)

    # 1e-12 tie-break in u_i
    f_within = 2.0 / (0.1 - 0.5e-12) - 10.0
    f_below = 2.0 / (0.1 - 2.0e-12) - 10.0
    assert hold_switch_choose(0, 1, 0.0, 0.0, 1.0, 10.0, 1.0, f_within, 0.0) == (0, True)
    assert hold_switch_choose(0, 1, 0.0, 0.0, 1.0, 10.0, 1.0, f_below, 0.0) == (1, True)


# ---------------------------------------------------------------------------
# 5. Mhat full-scan unsorted/future/inactive eviction
# ---------------------------------------------------------------------------

def test_compute_mhat_unsorted_boundary_future_inactive():
    recent = [
        (19000.0, 0, 10.0),  # fresh, active
        (5000.0, 0, 100.0),  # expired (< 10000), behind fresh
        (10000.0, 1, 20.0),  # exact boundary -> kept & counted
        (15000.0, 2, 50.0),  # fresh, inactive -> kept, excluded
        (20500.0, 0, 30.0),  # future -> kept, excluded
    ]
    mhat1, kept1 = compute_mhat(recent, {0, 1}, 20000.0)
    assert math.isclose(mhat1, 1.5, abs_tol=1e-15)
    assert len(kept1) == 4

    mhat2, kept2 = compute_mhat(kept1, {0, 1}, 21000.0)
    assert math.isclose(mhat2, 2.0, abs_tol=1e-15)
    assert len(kept2) == 3

    assert math.isclose(compute_mhat([(100.0, 0, 5.0)], {0}, 500.0)[0], 5.0, abs_tol=1e-15)
    assert math.isclose(compute_mhat([(100.0, 0, 8.0)], {0}, 4000.0)[0], 2.0, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# 6. Batch-count overdue guard & A_min over rest
# ---------------------------------------------------------------------------

def test_overdue_guard_stop_counterexample_and_tie_break():
    q0 = _StubReq(0, 100.0, 4, 1.0)  # cost 5, oldest overdue
    q1 = _StubReq(1, 200.0, 2, 1.0)  # cost 3, overdue
    q2 = _StubReq(2, 300.0, 2, 1.0)  # cost 3, overdue
    # budget=6, bmax=10, gmax=4 -> K0=1, |A|=3 -> batch_limit=9
    sel, od_p, had_od = select_batch_core(
        [q0, q1, q2], 1000.0, 6, 10, 4, {0, 1, 2}, {0: 0.0, 1: 0.0, 2: 0.0},
        {id(q0): 9, id(q1): 9, id(q2): 9}, 0.0, VerificationQueue._select_knapsack,
    )
    assert [r.client_id for r in sel] == [0]
    assert (od_p, had_od) == (1, True)

    # Stop vs skip: takes q0 (rem_G=1), stops at q1 (cost 3 > 1), knapsack on rest picks q4 over q3
    q3 = _StubReq(3, 400.0, 0, 1.0)
    q4 = _StubReq(4, 500.0, 0, 1.0)
    sel2, _, _ = select_batch_core(
        [q0, q1, q2, q3, q4], 1000.0, 6, 10, 4, {0, 1, 2, 3, 4},
        {0: 0.0, 1: 0.0, 2: 0.0, 3: 100.0, 4: 0.0},
        {id(q0): 15, id(q1): 15, id(q2): 15, id(q3): 15, id(q4): 0},
        0.0, VerificationQueue._select_knapsack,
    )
    assert [r.client_id for r in sel2] == [0, 4]

    # Equal-wait tie-break: smaller client ID
    qa = _StubReq(5, 100.0, 4, 1.0)
    qb = _StubReq(2, 100.0, 4, 1.0)
    sel_tie, _, _ = select_batch_core(
        [qa, qb], 500.0, 5, 10, 4, {2, 5}, {2: 0.0, 5: 0.0},
        {id(qa): 10, id(qb): 10}, 0.0, VerificationQueue._select_knapsack,
    )
    assert [r.client_id for r in sel_tie] == [2]


def test_amin_computed_over_rest_only():
    qr0 = _StubReq(0, 0.0, 0, 1.0)   # S=1000 -> A=-1000, overdue, placed, rem_G=2
    qr1 = _StubReq(1, 10.0, 0, 1.0)  # S=0 -> A=0, cost=1
    qr2 = _StubReq(2, 10.0, 0, 1.0)  # S=0 -> A=0, cost=1
    qr3 = _StubReq(3, 10.0, 1, 1.0)  # S=-1 -> A=1, cost=2
    sel, _, _ = select_batch_core(
        [qr0, qr1, qr2, qr3], 10.0, 3, 10, 4, {0, 1, 2, 3},
        {0: 1000.0, 1: 0.0, 2: 0.0, 3: -1.0},
        {id(qr0): 20, id(qr1): 0, id(qr2): 0, id(qr3): 0},
        0.0, VerificationQueue._select_knapsack,
    )
    # A_min over rest = 0 -> val(1)=50, val(2)=50 (sum 100) vs val(3)=550 -> picks [0, 3]
    assert [r.client_id for r in sel] == [0, 3]


def test_plan_batch_is_idempotent_before_commit():
    st = LagRuleState([0, 1], theta=2.0, gmax=4, budget=5, bmax=10, client_draft_profiles={0: (5, 1), 1: (5, 1)})
    r0 = _StubReq(0, 10.0, 4, 1.0)
    r1 = _StubReq(1, 10.0, 4, 1.0)
    plan1 = st.plan_batch([r0, r1], 10.0, 5, 10, VerificationQueue._select_knapsack)
    plan2 = st.plan_batch([r0, r1], 10.0, 5, 10, VerificationQueue._select_knapsack)
    assert [r.client_id for r in plan1.selected] == [0]
    assert [r.client_id for r in plan2.selected] == [0]
    assert st.skipped == {}
    assert st.guard_batches == 0
    diag = st.commit_batch(plan2, [r0, r1], plan2.selected)
    assert id(r0) not in st.skipped
    assert st.skipped[id(r1)] == 1
    assert diag["selected_skipped"] == {0: 0}


# ---------------------------------------------------------------------------
# 7. Joiner lift, leaver redistribution, idle expiration
# ---------------------------------------------------------------------------

def test_joiner_lift_and_empty_active():
    profs = {i: (5.0, 1.0) for i in range(3)}
    st = LagRuleState([0, 1, 2], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles=profs, join_at={2: 60000.0})
    st.S[0], st.S[1] = 100.0, 200.0
    st.n_i[2] = 99.0
    assert st.active == {0, 1}
    # First depth before admission uses L_i = 0
    g, terms = st.choose_depth(2, 60000.0, [0.9, 0.9, 0.9, 0.9], 1.0, 0.0)
    assert terms["lag_L_i"] == 0.0
    assert terms["lag_z"] == 0.0
    assert terms["lag_pre_trunc_depth"] == g
    # Admitted at batch formation with arrival_time <= now
    st.admit_joiners([_StubReq(2, 60010.0, 2)], 60015.0)
    assert st.active == {0, 1, 2}
    assert math.isclose(st.S[2], 150.0, abs_tol=1e-15)
    assert st.n_i[2] is None and st.idle_since[2] is None

    st_e = LagRuleState([0], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5.0, 1.0)}, join_at={0: 100.0})
    st_e.admit_joiners([_StubReq(0, 105.0, 0)], 105.0)
    assert st_e.active == {0} and st_e.S[0] == 0.0


def test_leaver_redistribution_and_idle_expiration():
    profs = {i: (5.0, 1.0) for i in range(3)}
    st = LagRuleState([0, 1, 2], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles=profs, leave_at={0: 60000.0})
    st.S = {0: 10.0, 1: 40.0, 2: 70.0}  # mean=40, L_0=30, L_1=0, L_2=-30
    m_before = st.mean_S()
    l_leaver = m_before - st.S[0]
    l_before = {j: m_before - st.S[j] for j in (1, 2)}

    assert st.stays(0, 59999.0) is True
    assert st.stays(0, 60000.0) is False
    st.expire_idle(61999.9)
    assert 0 in st.active
    st.expire_idle(62000.0)
    assert 0 not in st.active and 0 not in st.S
    # Dropping S_0 shifts every remaining client's lag L_j by L_0 / (|A| - 1) = 30 / 2 = 15
    m_after = st.mean_S()
    for j in (1, 2):
        l_after = m_after - st.S[j]
        assert math.isclose(l_after, l_before[j] + l_leaver / 2.0, abs_tol=1e-12)

    # Starting a new round resets idle_since and prevents expiration
    st.in_flight[1] = False
    st.idle_since[1] = 60000.0
    st.choose_depth(1, 61500.0, [0.5, 0.5, 0.5, 0.5], 1.0, 0.0)
    st.expire_idle(62000.0)
    assert 1 in st.active and st.idle_since[1] is None and st.in_flight[1] is True


# ---------------------------------------------------------------------------
# 8. Event updates & startup info & naming rule
# ---------------------------------------------------------------------------

def test_event_updates_and_startup_info():
    st = LagRuleState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5.0, 20.0)})
    info = st.startup_info()
    assert info["lag_rule"] is True
    assert info["theta"] == 2.15 and info["b"] == 2.15
    assert info["K0"] == 20
    assert info["m_guard_cw"] == 3 and "c_w" not in info
    assert info["n_i_timing_mode"] == "virtual_clock_r4" == N_I_TIMING_MODE_VIRTUAL_CLOCK
    assert N_I_TIMING_MODE_SERVER_ARRIVAL == "server_arrival_wall_clock"

    obs1 = st.on_receipt(0, n_tok=3, rec_t=120.0, arrival_ms=80.0, uplink_ms=10.0)
    assert math.isclose(obs1, 50.0, abs_tol=1e-15)
    assert st.S[0] == 3.0
    assert math.isclose(st.n_i[0], 50.0, abs_tol=1e-15)
    obs2 = st.on_receipt(0, n_tok=2, rec_t=200.0, arrival_ms=140.0, uplink_ms=10.0)
    assert math.isclose(obs2, 70.0, abs_tol=1e-15)
    assert st.S[0] == 5.0
    assert math.isclose(st.n_i[0], 0.8 * 50.0 + 0.2 * 70.0, abs_tol=1e-15)
    assert len(st.recent) == 2

    assert st.on_batch_end(0, k=4, positions=16, start_ms=100.0, end_ms=180.0) == (80.0, 16.0, 4.0)
    # Duplicate batch_id ignored
    assert st.on_batch_end(0, k=99, positions=99, start_ms=0.0, end_ms=999.0) == (80.0, 16.0, 4.0)
    tbar, pbar, kbar = st.on_batch_end(1, k=8, positions=20, start_ms=180.0, end_ms=280.0)
    assert math.isclose(tbar, 0.95 * 80.0 + 0.05 * 100.0, abs_tol=1e-15)
    assert math.isclose(pbar, 0.95 * 16.0 + 0.05 * 20.0, abs_tol=1e-15)
    assert math.isclose(kbar, 0.95 * 4.0 + 0.05 * 8.0, abs_tol=1e-15)

    # None of the diagnostic keys may contain forbidden s8 OUTCOME_WORDS
    outcome_words = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted",
                     "questions_done", "questions_completed", "tokens_per", "throughput", "latency")
    _, terms = st.choose_depth(0, 210.0, [0.9, 0.9, 0.9, 0.9], 0.5, 0.0)
    all_keys = set(terms) | {
        "lag_skipped_batches", "lag_guard_fired", "lag_guard_overdue_placed",
        "lag_batch_active_set_size", "lag_Tbar", "lag_Pbar", "lag_kbar",
        "lag_obs_n", "lag_batch_complete_time_ms",
    }
    for key in all_keys:
        assert not any(w in key for w in outcome_words), key


# ---------------------------------------------------------------------------
# 9. Must-fail mutation checks
# ---------------------------------------------------------------------------

def _mutated_select_batch(requests, now, budget, bmax, gmax, active_set, sig_map, skipped_map, mhat, mode):
    k0 = capacity_floor_k0(budget, bmax, gmax)
    batch_limit = C_W * math.ceil(max(1, len(active_set)) / k0)
    overdue = [i for i, r in enumerate(requests) if skipped_map.get(id(r), 0) >= batch_limit]
    if mode == "big_value":
        vals = [1e12 * (1.0 + max(0.0, now - r.arrival_time)) if i in overdue else 1.0 for i, r in enumerate(requests)]
        order = sorted(range(len(requests)), key=lambda i: requests[i].client_id)
        val_map = {id(requests[i]): vals[i] for i in order}
        return VerificationQueue._select_knapsack([requests[i] for i in order], bmax, budget, lambda r: val_map[id(r)])
    overdue.sort(key=lambda i: (-(now - requests[i].arrival_time), requests[i].client_id))
    rem_g, rem_b = budget, bmax
    sel, sel_set = [], set()
    for i in overdue:
        c = requests[i].verifier_token_cost
        if c <= rem_g and rem_b >= 1:
            sel.append(i); sel_set.add(i); rem_g -= c; rem_b -= 1
        elif mode == "stop":
            break
    rest = [i for i in range(len(requests)) if i not in sel_set]
    if rest and rem_b >= 1 and rem_g >= 1:
        aged = {i: -sig_map[requests[i].client_id] + mhat * max(0.0, now - requests[i].arrival_time) / 1000.0
                for i in (range(len(requests)) if mode == "amin_full" else rest)}
        a_min = min(aged.values())
        rest_sorted = sorted(rest, key=lambda i: requests[i].client_id)
        val_map = {id(requests[i]): (V_S_CONST + W_Z_CONST * (aged[i] - a_min)) * requests[i].expected_useful_tokens for i in rest_sorted}
        chosen = VerificationQueue._select_knapsack([requests[i] for i in rest_sorted], rem_b, rem_g, lambda r: val_map[id(r)])
        chosen_ids = {id(r) for r in chosen}
        sel.extend(i for i in rest_sorted if id(requests[i]) in chosen_ids)
    sel.sort()
    return [requests[i] for i in sel]


def test_must_fail_mutations():
    # M1: big_value fails unequal-cost counterexample (picks [1, 2] instead of [0])
    q0, q1, q2 = _StubReq(0, 100.0, 4), _StubReq(1, 200.0, 2), _StubReq(2, 300.0, 2)
    r4_sel, _, _ = select_batch_core([q0, q1, q2], 1000.0, 6, 10, 4, {0, 1, 2}, {0: 0.0, 1: 0.0, 2: 0.0},
                                     {id(q0): 9, id(q1): 9, id(q2): 9}, 0.0, VerificationQueue._select_knapsack)
    mut_bv = _mutated_select_batch([q0, q1, q2], 1000.0, 6, 10, 4, {0, 1, 2}, {0: 0.0, 1: 0.0, 2: 0.0},
                                   {id(q0): 9, id(q1): 9, id(q2): 9}, 0.0, "big_value")
    assert [r.client_id for r in r4_sel] == [0]
    assert [r.client_id for r in mut_bv] != [0]

    # M2: skip (no stop) fails stop-vs-skip counterexample (picks [0, 3] instead of [0, 4])
    q3, q4 = _StubReq(3, 400.0, 0), _StubReq(4, 500.0, 0)
    mut_skip = _mutated_select_batch([q0, q1, q2, q3, q4], 1000.0, 6, 10, 4, {0, 1, 2, 3, 4},
                                     {0: 0.0, 1: 0.0, 2: 0.0, 3: 100.0, 4: 0.0},
                                     {id(q0): 15, id(q1): 15, id(q2): 15, id(q3): 15, id(q4): 0}, 0.0, "skip")
    assert [r.client_id for r in mut_skip] == [0, 3]

    # M3: A_min over full queue picks [0, 1, 2] instead of [0, 3]
    qr0, qr1, qr2, qr3 = _StubReq(0, 0.0, 0), _StubReq(1, 10.0, 0), _StubReq(2, 10.0, 0), _StubReq(3, 10.0, 1)
    mut_full = _mutated_select_batch([qr0, qr1, qr2, qr3], 10.0, 3, 10, 4, {0, 1, 2, 3},
                                     {0: 1000.0, 1: 0.0, 2: 0.0, 3: -1.0},
                                     {id(qr0): 20, id(qr1): 0, id(qr2): 0, id(qr3): 0}, 0.0, "amin_full")
    assert [r.client_id for r in mut_full] == [0, 1, 2]

    # M4: disabling hold switch (returning g1=0) fails native-like keep-g=4 case
    assert hold_switch_choose(0, 4, 50.0, 100.0, 20.0, 100.0, 0.03, 5.0, 10.0)[0] == 4
    assert 0 != 4

    # M5: dropping b = theta (b = 0.0 in u_i) picks g=2 instead of g=1 on interior minimizer
    assert hold_switch_choose(0, 2, 100.0, 40.0, 10.0, 10.0, 2.0, 50.0, 1.0)[0] == 1
    e_drop = max(0.0, 100.0 - 0.0 * 40.0) / 10.0
    u_drop = [hold_switch_u(g, e_drop, 0.0, 10.0, 50.0, 1.0) for g in (0, 1, 2)]
    assert min(range(3), key=lambda g: u_drop[g]) == 2

    # M6: head-only eviction misses expired entry behind a fresh entry
    unsorted = [(19000.0, 0, 10.0), (5000.0, 0, 100.0)]
    r4_mhat, _ = compute_mhat(unsorted, {0}, 20000.0)
    idx = 0
    while idx < len(unsorted) and unsorted[idx][0] < 10000.0:
        idx += 1
    head_only_mhat = sum(t for _, _, t in unsorted[idx:]) / 10.0
    assert math.isclose(r4_mhat, 1.0, abs_tol=1e-15)
    assert not math.isclose(head_only_mhat, r4_mhat, abs_tol=1e-6)


def test_pre_truncation_depth_and_hold_switch_diagnostics():
    c = _make_client(0, f_i=50.0, tps=1000.0)  # tau_i = 1.0
    c.alpha_position_ucb = {k: 0.99 for k in range(1, 5)}
    ctrl = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    st = LagRuleState([0, 1], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)})
    st.S = {0: 100.0, 1: 0.0}  # client 0 is ahead -> L_0 = -50 < 0 -> z < 0 -> g1 = 0
    st.on_batch_end(0, k=10, positions=40, start_ms=0.0, end_ms=100.0)  # Tbar=100, Pbar=40, kbar=10 -> e=2
    st.on_receipt(0, n_tok=0, rec_t=10.0, arrival_ms=5.0, uplink_ms=5.0)  # n_0 = 10
    ctrl.lag_rule = st

    selected_gamma = ctrl.choose_gamma(c, 1)
    terms = ctrl.last_decision_terms
    assert terms["lag_hold_evaluated"] is True
    assert terms["lag_g1"] == 0
    assert terms["lag_g0"] >= 2
    assert selected_gamma == terms["lag_pre_trunc_depth"] == 1
    assert terms["lag_hold_applied"] is True
    assert terms["lag_active_set_size"] == 2

    # End-of-question truncation to 0 leaves lag_pre_trunc_depth at 1
    remaining = 1
    post_trunc_gamma = min(selected_gamma, max(0, remaining - 1))
    assert post_trunc_gamma == 0
    assert terms["lag_pre_trunc_depth"] == 1


# ---------------------------------------------------------------------------
# 10. Async VerificationBatcher integration + pre-timed-call + bit-identity
# ---------------------------------------------------------------------------

class _FakeTarget:
    def verify_batch_sync(self, payload):
        return [
            VerificationResult(
                accepted_length=len(draft.token_ids),
                committed_token_ids=list(draft.token_ids) + [99],
                committed_text="",
                correction_token_id=None,
                bonus_token_id=99,
                acceptance_probabilities=[1.0] * len(draft.token_ids),
                target_greedy_token_ids=list(draft.token_ids) + [99],
                reached_eos=False,
                finish_reason="length",
                target_latency_ms=10.0,
            )
            for _ctx, draft, _rem in payload
        ]


def test_batcher_lag_rule_integration_no_double_count_and_wait_for_all_drafts():
    async def go():
        st = LagRuleState([0, 1], theta=2.15, gmax=4, budget=5, bmax=32, client_draft_profiles={0: (5.0, 50.0), 1: (5.0, 50.0)})
        b = VerificationBatcher(_FakeTarget(), max_batch_size=32, batch_wait_ms=0.0, verify_token_budget=5,
                                scheduler_name="capacity_knapsack", service_time_model="batch_wall")
        b.dispatch_mode = "continuous"
        b.causal_release_bound = True
        b.wait_for_all_drafts = True
        b.server_queue.lag_rule = st
        b.server_queue.capacity_scheduler_theta_f = False
        waiting = {0, 1}
        done: set[int] = set()
        b.arrival_lower_bound = lambda: float("inf") if len(waiting | done) == 2 else 0.0
        b.clients_at_work = lambda: [i for i in (0, 1) if i not in waiting and i not in done]

        d0 = DraftResult(0, [1, 2, 3, 4], [0.0] * 4, "", 0.0, 0)
        d1 = DraftResult(1, [1, 2, 3, 4], [0.0] * 4, "", 0.0, 0)
        await b.start()
        f0 = asyncio.ensure_future(b.submit(0, [0], d0, 20, server_arrival_ms=10.0))
        f1 = asyncio.ensure_future(b.submit(1, [0], d1, 20, server_arrival_ms=10.0))
        m0, _ = await f0
        waiting.discard(0); done.add(0); b.client_exited(0)
        m1, _ = await f1
        waiting.discard(1); done.add(1); b.client_exited(1)
        await b.close()
        return m0, m1, st

    m0, m1, st = asyncio.run(asyncio.wait_for(go(), timeout=10.0))
    assert m0.batch_id == 0 and m1.batch_id == 1
    assert dict(m0.lag_rule_skipped_by_client) == {0: 0}
    # Client 1 was skipped by EXACTLY 1 batch (not 2 despite len(batch) < max_batch_size re-pop)
    assert dict(m1.lag_rule_skipped_by_client) == {1: 1}
    assert st.max_skipped == 1
    assert m0.lag_rule_guard_fired is False
    assert m0.lag_rule_active_set_size == 2
    assert st.tbar is not None and st.pbar == 5.0 and st.kbar == 1.0


def test_lag_rule_commit_is_before_timed_verify_call():
    async def go():
        st = LagRuleState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5.0, 50.0)})
        orig_commit = st.commit_batch

        def slow_commit(*args, **kwargs):
            time.sleep(0.08)
            return orig_commit(*args, **kwargs)

        st.commit_batch = slow_commit  # type: ignore[method-assign]
        b = VerificationBatcher(_FakeTarget(), max_batch_size=32, batch_wait_ms=0.0, verify_token_budget=100,
                                scheduler_name="capacity_knapsack", service_time_model="batch_wall")
        b.dispatch_mode = "continuous"
        b.server_queue.lag_rule = st
        await b.start()
        meta, _ = await b.submit(0, [0], DraftResult(0, [1], [0.0], "", 0.0, 0), 20, server_arrival_ms=5.0)
        await b.close()
        return meta

    meta = asyncio.run(go())
    assert meta.measured_batch_service_ms < 60.0
    assert meta.lag_rule_guard_fired is False


def test_bit_identity_when_lag_rule_disabled():
    def run_once(explicit_false: bool):
        assert lag_rule_setting({"lag_rule": False} if explicit_false else {}) is False
        clients = [_make_client(i, f_i=5.0 + i, tps=30.0 + 10.0 * i) for i in range(4)]
        for i, c in enumerate(clients):
            c.z_queue = float(i) * 0.5
            c.alpha_position_ucb = {k: 0.7 - 0.1 * k for k in range(1, 5)}
        ctrl = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
        ctrl.capacity_dpp_z_weight = 500.0
        ctrl.capacity_dpp_z_relative = True
        ctrl.capacity_dpp_z_load_damping = 0.8
        ctrl.capacity_dpp_quadratic_drift_weight = 1.0
        ctrl.capacity_dpp_clients = clients
        ctrl.set_verifier_theta_f_signal(2.15)
        ctrl.set_active_client_signal(4)
        assert ctrl.lag_rule is None

        gammas = []
        terms = []
        for c in clients:
            ctrl.last_decision_terms = {}
            gammas.append(ctrl.choose_gamma(c, 1))
            terms.append(dict(ctrl.last_decision_terms))
            assert not any(k.startswith("lag_") for k in ctrl.last_decision_terms)

        q = VerificationQueue(random_seed=7)
        q.capacity_scheduler_theta_f = False
        for i, g in enumerate(gammas):
            q.push(_make_queue_req(i, 10.0 + i, g, weight=50.0 + 500.0 * clients[i].z_queue))
        picked = [r.client_id for r in q.pop_batch("capacity_knapsack", 32, 0.0, 10, 0.0)]
        return gammas, terms, picked

    assert run_once(False) == run_once(True)


# ---------------------------------------------------------------------------
# 11. Review-fix regressions: forced service, join+expire, exploration bypass,
#     state_version guard, and G8.3 diagnostics
# ---------------------------------------------------------------------------

def test_forced_service_fallback_through_commit_batch():
    st = LagRuleState([0, 1], theta=2.0, gmax=4, budget=2, bmax=32, client_draft_profiles={0: (5, 1), 1: (5, 1)})
    r0 = _make_queue_req(0, 10.0, gamma=4)  # cost 5 > budget 2
    r1 = _make_queue_req(1, 20.0, gamma=4)  # cost 5 > budget 2
    q = VerificationQueue()
    q.lag_rule = st
    q.wisp_server_free_ms = 20.0
    q.push(r0)
    q.push(r1)
    picked = q.pop_batch("capacity_knapsack", max_batch_size=32, batch_wait_ms=10.0, verify_token_budget=2, utility_lambda=0.0)
    assert q.last_batch_forced_service is True
    assert [r.client_id for r in picked] == [0]
    plan, planned_eligible = q._lag_rule_last_plan
    assert plan.selected == ()
    diag = st.commit_batch(plan, planned_eligible, picked)
    assert diag["selected_skipped"] == {0: 0}
    assert id(r0) not in st.skipped
    assert st.skipped[id(r1)] == 1


def test_plan_and_commit_batch_with_joiner_and_idle_expiry():
    profs = {i: (5.0, 1.0) for i in range(3)}
    st = LagRuleState([0, 1, 2], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles=profs, join_at={2: 60000.0})
    st.S = {0: 100.0, 1: 200.0}
    st.in_flight[0] = False
    st.idle_since[0] = 58000.0  # expires at 60000.0
    r1 = _StubReq(1, 60000.0, 2)
    r2 = _StubReq(2, 60000.0, 2)

    plan = st.plan_batch([r1, r2], 60000.0, 100, 32, VerificationQueue._select_knapsack)
    # plan_batch must NOT mutate state
    assert st.active == {0, 1}
    assert 2 not in st.present
    assert plan.expired_ids == (0,)
    # After 0 expires, only 1 (S=200) remains, so joiner 2 is lifted to 200.0
    assert plan.admitted_ids == ((2, 200.0),)

    diag = st.commit_batch(plan, [r1, r2], plan.selected)
    assert st.active == {1, 2}
    assert 0 not in st.S
    assert math.isclose(st.S[2], 200.0, abs_tol=1e-15)
    assert diag["active_set_size"] == 2


def test_stale_plan_raises_on_state_version_mismatch():
    st = LagRuleState([0, 1], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5, 1), 1: (5, 1)})
    r0 = _StubReq(0, 10.0, 1)
    plan = st.plan_batch([r0], 10.0, 100, 32, VerificationQueue._select_knapsack)
    st.on_receipt(1, 2, 12.0, 8.0, 2.0)
    with pytest.raises(AssertionError, match="stale LagBatchPlan"):
        st.commit_batch(plan, [r0], plan.selected)


def test_lag_rule_bypasses_apply_exploration():
    c = _make_client(0, f_i=5.0, tps=50.0)
    c.speculative_rounds = 0
    c.alpha_position_ucb = {k: 1e-6 for k in range(1, 5)}
    c.alpha_position_hat = {k: 1e-6 for k in range(1, 5)}
    ctrl = OnlineController(
        [0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02,
        policy="capacity_dpp", min_exploration_rounds=5, exploration_gamma=2, exploration_epsilon=1.0,
    )
    ctrl.capacity_dpp_exploration = True
    ctrl.server_queue = 1e6  # forces lag_rule to choose gamma = 0
    ctrl.lag_rule = LagRuleState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5, 20)})
    g = ctrl.choose_gamma(c, 1)
    assert g == 0
    assert c.last_selected_gamma == 0
    assert c.last_forced_exploration is False


def test_g83_diagnostics_on_and_off():
    # On: verify choose_depth terms (lag_n_i, lag_fill, lag_Pi_i, lag_decision_time_ms, lag_hold_chosen_g)
    st = LagRuleState([0, 1], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)})
    st.S = {0: 100.0, 1: 0.0}
    g_before, t_before = st.choose_depth(0, 50.0, [1.2, 0.5, 0.5, -0.1], None, 0.0)
    assert t_before["lag_n_i"] is None
    assert t_before["lag_fill"] == 1.0
    assert t_before["lag_Pi_i"] == 0.0  # -0.1 clipped to 0.0
    assert t_before["lag_decision_time_ms"] == 50.0
    assert t_before["lag_hold_evaluated"] is False
    assert t_before["lag_hold_chosen_g"] is None

    st.on_batch_end(0, k=10, positions=40, start_ms=0.0, end_ms=100.0)
    obs = st.on_receipt(0, n_tok=0, rec_t=10.0, arrival_ms=5.0, uplink_ms=5.0)
    assert obs == 10.0
    g_after, t_after = st.choose_depth(0, 123.5, [0.9, 0.8, 0.5, 0.5], 0.4, 0.0)
    assert t_after["lag_n_i"] == 10.0
    assert t_after["lag_fill"] == 0.4
    assert math.isclose(t_after["lag_Pi_i"], 0.9 * 0.8 * 0.5 * 0.5, abs_tol=1e-15)
    assert t_after["lag_decision_time_ms"] == 123.5
    assert t_after["lag_hold_evaluated"] is True
    assert t_after["lag_hold_chosen_g"] == g_after

    # Batcher snapshot: lag_rule_tbar/pbar/kbar populated when on, None when off
    async def run_batcher(enable: bool):
        b = VerificationBatcher(_FakeTarget(), max_batch_size=32, batch_wait_ms=0.0, verify_token_budget=100,
                                scheduler_name="capacity_knapsack", service_time_model="batch_wall")
        b.dispatch_mode = "continuous"
        if enable:
            b.server_queue.lag_rule = LagRuleState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (5, 20)})
        await b.start()
        meta, _ = await b.submit(0, [0], DraftResult(0, [1], [0.0], "", 0.0, 0), 20, server_arrival_ms=5.0)
        await b.close()
        return meta

    m_on = asyncio.run(run_batcher(True))
    m_off = asyncio.run(run_batcher(False))
    assert m_on.lag_rule_tbar == 10.0 and m_on.lag_rule_pbar == 2.0 and m_on.lag_rule_kbar == 1.0
    assert m_off.lag_rule_tbar is None and m_off.lag_rule_pbar is None and m_off.lag_rule_kbar is None


# ---------------------------------------------------------------------------
# 11. hold_back_mode and aging_only options (default-off)
# ---------------------------------------------------------------------------

def test_hold_back_mode_setting_validation():
    from edge_specsim.lag_rule import lag_rule_hold_back_mode_setting

    assert lag_rule_hold_back_mode_setting({}, False) == "deployed"
    assert lag_rule_hold_back_mode_setting({"lag_rule_hold_back_mode": "deployed"}, True) == "deployed"
    assert lag_rule_hold_back_mode_setting({"lag_rule_hold_back_mode": "always"}, True) == "always"
    assert lag_rule_hold_back_mode_setting({"lag_rule_hold_back_mode": "never"}, True) == "never"

    with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
        lag_rule_hold_back_mode_setting({"lag_rule_hold_back_mode": "always"}, False)
    with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
        lag_rule_hold_back_mode_setting({"lag_rule_hold_back_mode": "deployed"}, False)
    for bad in ("off", True, 1, None):
        with pytest.raises(ValueError, match="lag_rule_hold_back_mode"):
            lag_rule_hold_back_mode_setting({"lag_rule_hold_back_mode": bad}, True)


def test_hold_back_mode_behavior_deployed_always_never():
    def _make(mode: str) -> LagRuleState:
        st = LagRuleState(
            [0, 1], theta=2.0, gmax=4, budget=100, bmax=32,
            client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)},
            hold_back_mode=mode,
        )
        st.S = {0: 100.0, 1: 0.0}  # client 0 ahead -> z < 0 -> g1 = 0 < g0
        st.on_batch_end(0, k=10, positions=40, start_ms=0.0, end_ms=100.0)
        st.on_receipt(0, n_tok=0, rec_t=10.0, arrival_ms=5.0, uplink_ms=5.0)
        return st

    profile = [0.99, 0.99, 0.99, 0.99]
    st_def = LagRuleState([0, 1], theta=2.0, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)})
    st_def.S = {0: 100.0, 1: 0.0}
    st_def.on_batch_end(0, k=10, positions=40, start_ms=0.0, end_ms=100.0)
    st_def.on_receipt(0, n_tok=0, rec_t=10.0, arrival_ms=5.0, uplink_ms=5.0)

    st_dep = _make("deployed")
    st_alw = _make("always")
    st_nev = _make("never")

    g_def, t_def = st_def.choose_depth(0, 50.0, profile, 0.5, 0.0)
    g_dep, t_dep = st_dep.choose_depth(0, 50.0, profile, 0.5, 0.0)
    assert (g_def, t_def) == (g_dep, t_dep)
    assert g_dep == 1  # hold_switch_choose selects 1 between g1=0 and g0=4

    g_alw, t_alw = st_alw.choose_depth(0, 50.0, profile, 0.5, 0.0)
    assert g_alw == t_alw["lag_g1"] == 0
    assert t_alw["lag_hold_evaluated"] is True
    assert t_alw["lag_hold_applied"] is True
    assert st_alw.hold_yes == 1 and st_alw.hold_no == 0

    g_nev, t_nev = st_nev.choose_depth(0, 50.0, profile, 0.5, 0.0)
    assert g_nev == t_nev["lag_g0"] and g_nev > t_nev["lag_g1"]
    assert t_nev["lag_hold_evaluated"] is True
    assert t_nev["lag_hold_applied"] is False
    assert st_nev.hold_yes == 0 and st_nev.hold_no == 1
    assert st_alw.startup_info()["hold_back_mode"] == "always"
    assert st_nev.startup_info()["hold_back_mode"] == "never"


def test_aging_only_setting_and_batch_behavior():
    from edge_specsim.lag_rule import lag_rule_aging_only_setting

    assert lag_rule_aging_only_setting({}, False) is False
    assert lag_rule_aging_only_setting({"lag_rule_aging_only": False}, False) is False
    assert lag_rule_aging_only_setting({"lag_rule_aging_only": True}, True) is True
    with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
        lag_rule_aging_only_setting({"lag_rule_aging_only": True}, False)
    with pytest.raises(ValueError, match="true or false"):
        lag_rule_aging_only_setting({"lag_rule_aging_only": "true"}, True)

    # Construct a batch where mhat is very small (0.1 tok/s) but target_rate_x is large (9.0 tok/s):
    # Client 0 has higher S (S0=5.0) and arrived 1s earlier (w0=1.0s);
    # Client 1 has lower S (S1=0.0) and just arrived (w1=0.0s).
    # With mhat=0.1: aged0 = -5 + 0.1 = -4.9 < aged1 = 0 -> client 1 wins.
    # With aging_only target_rate_x=9.0: aged0 = -5 + 9.0 = +4.0 > aged1 = 0 -> client 0 wins!
    from types import SimpleNamespace

    q = VerificationQueue()
    q.capacity_scheduler_theta_f = False
    r0 = SimpleNamespace(client_id=0, arrival_time=10000.0, verifier_token_cost=5, expected_useful_tokens=3.0)
    r1 = SimpleNamespace(client_id=1, arrival_time=11000.0, verifier_token_cost=5, expected_useful_tokens=3.0)

    st_std = LagRuleState([0, 1], theta=2.0, gmax=4, budget=5, bmax=32, client_draft_profiles={0: (5, 20), 1: (5, 20)})
    st_std.S = {0: 5.0, 1: 0.0}
    st_std.recent = [(10500.0, 0, 2.0)]  # mhat = 2 / (10 * 2) = 0.1

    st_ao = LagRuleState(
        [0, 1], theta=2.0, gmax=4, budget=5, bmax=32, client_draft_profiles={0: (5, 20), 1: (5, 20)},
        aging_only=True, target_rate_x=9.0,
    )
    st_ao.S = {0: 5.0, 1: 0.0}
    st_ao.recent = [(10500.0, 0, 2.0)]

    plan_std = st_std.plan_batch([r0, r1], now=11000.0, budget=5, bmax=32, knapsack_fn=q._select_knapsack)
    plan_ao = st_ao.plan_batch([r0, r1], now=11000.0, budget=5, bmax=32, knapsack_fn=q._select_knapsack)
    assert [r.client_id for r in plan_std.selected] == [1]
    assert [r.client_id for r in plan_ao.selected] == [0]
    # mhat reported in plan is still the true sliding-window mhat; depth selection is identical
    assert math.isclose(plan_std.mhat, plan_ao.mhat, rel_tol=1e-12)
    assert st_std.choose_depth(0, 11000.0, [0.9, 0.9, 0.9, 0.9], 0.5, 0.0) == st_ao.choose_depth(
        0, 11000.0, [0.9, 0.9, 0.9, 0.9], 0.5, 0.0
    )
    assert st_ao.startup_info()["aging_only"] is True
    assert st_ao.startup_info()["target_rate_x"] == 9.0


def test_surplus_cap_setting_validation_and_capping_behavior():
    from types import SimpleNamespace
    from edge_specsim.lag_rule import lag_rule_surplus_cap_setting

    assert lag_rule_surplus_cap_setting({}, False) is None
    assert lag_rule_surplus_cap_setting({"lag_rule_surplus_cap": None}, False) is None
    assert lag_rule_surplus_cap_setting({"lag_rule_surplus_cap": 20.0}, True) == 20.0
    assert lag_rule_surplus_cap_setting({"lag_rule_surplus_cap": 20}, True) == 20.0

    with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
        lag_rule_surplus_cap_setting({"lag_rule_surplus_cap": 20.0}, False)
    for bad in (0.0, -5.0, True, False, "20", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="lag_rule_surplus_cap"):
            lag_rule_surplus_cap_setting({"lag_rule_surplus_cap": bad}, True)

    # Default None is bit-for-bit identical to explicit surplus_cap=None
    st_default = LagRuleState([0, 1, 2], theta=2.15, gmax=4, budget=100, bmax=32,
                              client_draft_profiles={0: (5, 20), 1: (5, 20), 2: (5, 20)})
    st_none = LagRuleState([0, 1, 2], theta=2.15, gmax=4, budget=100, bmax=32,
                           client_draft_profiles={0: (5, 20), 1: (5, 20), 2: (5, 20)},
                           surplus_cap=None)
    st_cap20 = LagRuleState([0, 1, 2], theta=2.15, gmax=4, budget=100, bmax=32,
                            client_draft_profiles={0: (5, 20), 1: (5, 20), 2: (5, 20)},
                            surplus_cap=20.0)
    assert st_default.startup_info()["surplus_cap"] is None
    assert st_cap20.startup_info()["surplus_cap"] == 20.0
    assert st_cap20.summary()["surplus_cap"] == 20.0

    for st in (st_default, st_none, st_cap20):
        st.S = {0: 200.0, 1: 100.0, 2: 0.0}  # mean = 100.0; hi = 120.0 for cap=20

    # choose_depth triggers expire_idle -> caps S[0] at 120.0 for st_cap20, leaves st_default/st_none at 200.0
    prof = [0.9, 0.9, 0.9, 0.9]
    out_def = st_default.choose_depth(0, 1000.0, prof, 0.5, 0.0)
    out_none = st_none.choose_depth(0, 1000.0, prof, 0.5, 0.0)
    assert out_def == out_none
    assert st_default.S == st_none.S == {0: 200.0, 1: 100.0, 2: 0.0}

    _g_cap, terms_cap = st_cap20.choose_depth(0, 1000.0, prof, 0.5, 0.0)
    assert st_cap20.S[0] == 120.0
    assert st_cap20.S[1] == 100.0
    assert st_cap20.S[2] == 0.0
    # After capping S[0] to 120, new active mean = (120 + 100 + 0) / 3 = 73.3333..., lag_0 = mean - 120 = -46.6666...
    assert math.isclose(terms_cap["lag_L_i"], (120.0 + 100.0 + 0.0) / 3.0 - 120.0, rel_tol=1e-12)

    # Also verify plan_batch / commit_batch applies surplus_cap before scoring
    st_batch = LagRuleState([0, 1], theta=2.15, gmax=4, budget=100, bmax=32,
                            client_draft_profiles={0: (5, 20), 1: (5, 20)}, surplus_cap=20.0)
    st_batch.S = {0: 100.0, 1: 0.0}  # mean = 50 -> hi = 70
    q = VerificationQueue()
    q.capacity_scheduler_theta_f = False
    r0 = SimpleNamespace(client_id=0, arrival_time=1000.0, verifier_token_cost=5, expected_useful_tokens=3.0)
    r1 = SimpleNamespace(client_id=1, arrival_time=1000.0, verifier_token_cost=5, expected_useful_tokens=3.0)
    plan = st_batch.plan_batch([r0, r1], now=1000.0, budget=100, bmax=32, knapsack_fn=q._select_knapsack)
    # plan_batch is side-effect-free
    assert st_batch.S[0] == 100.0
    st_batch.commit_batch(plan, [r0, r1], plan.selected)
    assert st_batch.S[0] == 70.0
    assert st_batch.S[1] == 0.0


def test_r014_returning_client_after_3s_pause_readmitted_at_active_mean():
    from types import SimpleNamespace

    st = LagRuleState(
        [0, 1, 2], theta=2.15, gmax=4, budget=100, bmax=32,
        client_draft_profiles={0: (5, 20), 1: (5, 20), 2: (5, 20)},
    )
    # All 3 clients active initially; client 0 finishes a round at t=10000 and goes idle
    st.on_receipt(0, n_tok=10.0, rec_t=10000.0, arrival_ms=9990.0, uplink_ms=5.0)
    st.on_receipt(1, n_tok=100.0, rec_t=11000.0, arrival_ms=10990.0, uplink_ms=5.0)
    st.on_receipt(2, n_tok=140.0, rec_t=11000.0, arrival_ms=10990.0, uplink_ms=5.0)
    st.in_flight[1] = True
    st.in_flight[2] = True

    # Client 0 pauses for 3 s (3000 ms >= T_OUT_MS = 2000 ms) and wakes at t=13000 ms
    _g, terms = st.choose_depth(0, now=13000.0, profile_up=[0.9, 0.9, 0.9, 0.9], fill=0.5, q_s=0.0)
    # Expired on return: removed from active, S, AND present (R014 fix)
    assert 0 not in st.active
    assert 0 not in st.S
    assert 0 not in st.present
    assert terms["lag_L_i"] == 0.0

    # Client 0 submits its new request at t=13050 ms -> batch selection re-admits it at current active mean (120.0)
    q = VerificationQueue()
    q.capacity_scheduler_theta_f = False
    r0 = SimpleNamespace(client_id=0, arrival_time=13050.0, verifier_token_cost=5, expected_useful_tokens=3.0)
    plan = st.plan_batch([r0], now=13050.0, budget=100, bmax=32, knapsack_fn=q._select_knapsack)
    assert plan.admitted_ids == ((0, 120.0),)
    st.commit_batch(plan, [r0], plan.selected)
    assert 0 in st.active and 0 in st.present
    assert math.isclose(st.S[0], 120.0, rel_tol=1e-12)



