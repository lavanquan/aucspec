"""Unit tests for the default-off beta1_ra (BetaFairRAState) controller mode."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from edge_specsim.controller import OnlineController
from edge_specsim.lag_rule import (
    C_W,
    V_S_CONST,
    BetaFairRAState,
    beta_fair_ra_setting,
    compute_client_inv_rates,
    damp_of,
    score_depth,
)
from edge_specsim.models import ClientProfile
from edge_specsim.verification_queue import VerificationQueue


def _valid_batching() -> dict:
    return {
        "scheduler": "capacity_knapsack",
        "dispatch_mode": "continuous",
        "theta_f_signal": "fixed",
        "theta_f_fixed_ms": 2.15,
    }


def _req(cid: int, arrival: float, gamma: int, phi: float) -> SimpleNamespace:
    return SimpleNamespace(
        client_id=cid,
        arrival_time=float(arrival),
        verifier_token_cost=int(gamma) + 1,
        expected_useful_tokens=float(phi),
    )


def _knapsack_fn():
    q = VerificationQueue()
    q.capacity_scheduler_theta_f = False
    return q._select_knapsack


def test_beta_fair_ra_setting_default_off_and_validation():
    assert beta_fair_ra_setting({}) is None
    assert beta_fair_ra_setting({"beta_fair_ra": False}) is None
    assert beta_fair_ra_setting({"beta_fair_ra": False}, {"scheduler": "fcfs"}) is None

    cfg = {"beta_fair_ra": True, "policy": "capacity_dpp"}
    parsed = beta_fair_ra_setting(cfg, _valid_batching())
    assert parsed == {
        "beta": 1.0,
        "eps": 1.0,
        "scale": 1000.0,
        "alpha_age": 1.0,
        "rate_window_ms": 10000.0,
        "join_warmup_ms": 0.0,
    }

    custom = {
        "beta_fair_ra": True,
        "policy": "capacity_dpp",
        "beta_fair_beta": 2.0,
        "beta_fair_eps": 0.5,
        "beta_fair_scale": 600000.0,
        "beta_fair_alpha_age": 0.1,
        "beta_fair_rate_window_ms": 60000.0,
        "beta_fair_join_warmup_ms": 3000.0,
    }
    assert beta_fair_ra_setting(custom, _valid_batching()) == {
        "beta": 2.0,
        "eps": 0.5,
        "scale": 600000.0,
        "alpha_age": 0.1,
        "rate_window_ms": 60000.0,
        "join_warmup_ms": 3000.0,
    }

    with pytest.raises(ValueError, match="beta_fair_ra must be true or false"):
        beta_fair_ra_setting({"beta_fair_ra": "true"})
    with pytest.raises(ValueError, match="lag_rule: false"):
        beta_fair_ra_setting({"beta_fair_ra": True, "lag_rule": True, "policy": "capacity_dpp"}, _valid_batching())
    with pytest.raises(ValueError, match="capacity_dpp"):
        beta_fair_ra_setting({"beta_fair_ra": True, "policy": "fixed_gamma"}, _valid_batching())
    with pytest.raises(ValueError, match="capacity_knapsack"):
        beta_fair_ra_setting(cfg, {**_valid_batching(), "scheduler": "fcfs"})
    with pytest.raises(ValueError, match="continuous"):
        beta_fair_ra_setting(cfg, {**_valid_batching(), "dispatch_mode": "window"})
    with pytest.raises(ValueError, match="theta_f_signal: fixed"):
        beta_fair_ra_setting(cfg, {**_valid_batching(), "theta_f_signal": "measured"})
    with pytest.raises(ValueError, match="theta_f_fixed_ms"):
        beta_fair_ra_setting(cfg, {**_valid_batching(), "theta_f_fixed_ms": -1.0})
    with pytest.raises(ValueError, match="beta_fair_eps"):
        beta_fair_ra_setting({**cfg, "beta_fair_eps": 0.0}, _valid_batching())
    with pytest.raises(ValueError, match="beta_fair_beta"):
        beta_fair_ra_setting({**cfg, "beta_fair_beta": True}, _valid_batching())
    with pytest.raises(ValueError, match="beta_fair_rate_window_ms"):
        beta_fair_ra_setting({**cfg, "beta_fair_rate_window_ms": 0.0}, _valid_batching())
    with pytest.raises(ValueError, match="beta_fair_rate_window_ms"):
        beta_fair_ra_setting({**cfg, "beta_fair_rate_window_ms": True}, _valid_batching())
    with pytest.raises(ValueError, match="beta_fair_join_warmup_ms"):
        beta_fair_ra_setting({**cfg, "beta_fair_join_warmup_ms": -1.0}, _valid_batching())
    with pytest.raises(ValueError, match="beta_fair_join_warmup_ms"):
        beta_fair_ra_setting({**cfg, "beta_fair_join_warmup_ms": True}, _valid_batching())


def test_compute_client_inv_rates_eviction_and_floor():
    recent = [
        (5000.0, 0, 100.0),   # evicted at now=20000 (< 10000)
        (10000.0, 0, 40.0),   # kept (boundary == cutoff)
        (15000.0, 0, 10.0),   # kept -> client 0 total = 50 -> r_hat=5.0 -> inv=0.2
        (18000.0, 1, 5.0),    # client 1 total = 5 -> r_hat=0.5 < eps=1.0 -> inv=1.0
        (25000.0, 1, 90.0),   # future (> now): kept in list, excluded from sum
        (16000.0, 2, 80.0),   # inactive client: kept in list, excluded from inv_r
    ]
    inv_r, kept = compute_client_inv_rates(recent, {0, 1}, now=20000.0, beta=1.0, eps=1.0)
    assert len(kept) == 5
    assert math.isclose(inv_r[0], 1.0 / 5.0, rel_tol=1e-12)
    assert math.isclose(inv_r[1], 1.0 / 1.0, rel_tol=1e-12)
    assert 2 not in inv_r

    # Early-time window clamping: now=500ms -> win_s = max(1.0, 0.5) = 1.0
    inv_early, _ = compute_client_inv_rates([(200.0, 0, 4.0)], {0}, now=500.0, beta=1.0, eps=1.0)
    assert math.isclose(inv_early[0], 0.25, rel_tol=1e-12)


def test_beta1_ra_depth_scoring_parity_and_no_hold_back():
    st = BetaFairRAState(
        client_ids=[0, 1],
        theta=2.15,
        gmax=4,
        budget=100,
        bmax=32,
        client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)},
        beta=1.0,
        eps=1.0,
        scale=1000.0,
        alpha_age=1.0,
    )
    info = st.startup_info()
    assert info["controller_mode"] == "beta1_ra"
    assert info["beta_fair_ra"] is True
    assert info["lag_rule"] is False
    assert (info["beta"], info["eps"], info["scale"], info["alpha_age"]) == (1.0, 1.0, 1000.0, 1.0)
    assert info["K0"] == 20
    assert info["m_guard_cw"] == C_W

    # Populate batch EMAs and n_i so a LagRuleState hold-back gate WOULD have evaluated
    st.on_batch_end(0, k=10, positions=40, start_ms=0.0, end_ms=100.0)
    st.on_receipt(0, n_tok=100.0, rec_t=15000.0, arrival_ms=14990.0, uplink_ms=5.0)
    st.on_receipt(1, n_tok=10.0, rec_t=15000.0, arrival_ms=14990.0, uplink_ms=5.0)

    # At now=15000ms (win_s=10s): r0=10 -> inv0=0.1; r1=1 -> inv1=1.0; mean=0.55
    profile = [0.95, 0.95, 0.95, 0.95]
    fill = 0.5
    q_s = 10.0
    g0, terms0 = st.choose_depth(0, now=15000.0, profile_up=profile, fill=fill, q_s=q_s)
    expected_z0 = 1000.0 * damp_of(fill) * (0.1 - 0.55)
    expected_g0, _ = score_depth(profile, 4, expected_z0, q_s, 2.15, 2)
    assert math.isclose(terms0["lag_z"], expected_z0, rel_tol=1e-12)
    assert g0 == expected_g0
    # No hold-back gate even though z < 0
    assert terms0["lag_hold_evaluated"] is False
    assert terms0["lag_hold_applied"] is False
    assert st.hold_yes == 0 and st.hold_no == 0

    g1, terms1 = st.choose_depth(1, now=15000.0, profile_up=profile, fill=fill, q_s=q_s)
    expected_z1 = 1000.0 * damp_of(fill) * (1.0 - 0.55)
    expected_g1, _ = score_depth(profile, 4, expected_z1, q_s, 2.15, 2)
    assert math.isclose(terms1["lag_z"], expected_z1, rel_tol=1e-12)
    assert g1 == expected_g1


def test_beta1_ra_batch_scoring_and_overdue_guard():
    st = BetaFairRAState(
        client_ids=[0, 1, 2],
        theta=2.15,
        gmax=4,
        budget=5,   # fits only 1 request of cost 5 (g=4)
        bmax=32,
        client_draft_profiles={0: (5.0, 20.0), 1: (5.0, 20.0), 2: (5.0, 20.0)},
        beta=1.0,
        eps=1.0,
        scale=1000.0,
        alpha_age=1.0,
    )
    # Client 0 is fast (r=10, inv=0.1), client 1 is slow (r=1, inv=1.0), client 2 is medium (r=2, inv=0.5)
    st.on_receipt(0, n_tok=100.0, rec_t=15000.0, arrival_ms=14990.0, uplink_ms=5.0)
    st.on_receipt(1, n_tok=10.0, rec_t=15000.0, arrival_ms=14990.0, uplink_ms=5.0)
    st.on_receipt(2, n_tok=20.0, rec_t=15000.0, arrival_ms=14990.0, uplink_ms=5.0)

    r0 = _req(0, arrival=15000.0, gamma=4, phi=4.0)
    r1 = _req(1, arrival=15000.0, gamma=4, phi=2.0)
    r2 = _req(2, arrival=13000.0, gamma=4, phi=2.0)  # waited 2s -> A2 = 0.5 * (1 + 2) = 1.5 > A1 = 1.0

    # Verify exact batch score chooses r2 over r1 and r0:
    # A0 = 0.1, A1 = 1.0, A2 = 1.5 -> A_min = 0.1
    # v0 = 50 * 4 = 200; v1 = (50 + 900) * 2 = 1900; v2 = (50 + 1400) * 2 = 2900
    assert (V_S_CONST + 1000.0 * (1.5 - 0.1)) * 2.0 == 2900.0
    selected, diag = st.select_batch([r0, r1, r2], now=15000.0, budget=5, bmax=32, knapsack_fn=_knapsack_fn())
    assert [r.client_id for r in selected] == [2]
    assert diag["guard_fired"] is False

    # Now force overdue guard on client 0: K0 = 1, batch_limit = 3 * ceil(3/1) = 9
    st.skipped[id(r0)] = 9
    selected2, diag2 = st.select_batch([r0, r1], now=15100.0, budget=5, bmax=32, knapsack_fn=_knapsack_fn())
    assert [r.client_id for r in selected2] == [0]
    assert diag2["guard_fired"] is True
    assert diag2["overdue_placed"] == 1
    assert st.guard_batches == 1
    assert st.guard_overdue_placed == 1


def test_beta1_ra_default_off_controller_unchanged():
    c = ClientProfile(
        client_id=0, prompt_queue=None, draft_model_id="d", draft_device_class="default",
        draft_tokens_per_second=50.0, draft_fixed_latency_ms=5.0, rtt_ms=20.0,
        uplink_mbps=50.0, downlink_mbps=50.0, uplink_base_snr_db=15.0, downlink_base_snr_db=15.0,
        uplink_snr_jitter_db=0.0, downlink_snr_jitter_db=0.0, snr_period_ms=1000.0,
        snr_phase_rad=0.0, wireless_weight=1.0, packet_loss=0.0,
    )
    ctrl_a = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    ctrl_b = OnlineController([0, 1, 2, 3, 4], V=1100.0, min_tps=5.0, server_price_scale=0.02, policy="capacity_dpp")
    assert ctrl_a.lag_rule is None and ctrl_b.lag_rule is None
    assert ctrl_a.choose_gamma(c, 1) == ctrl_b.choose_gamma(c, 1)


def test_beta1_ra_configurable_window_scale_alpha_age_and_r014():
    st_60s = BetaFairRAState(
        client_ids=[0, 1],
        theta=2.15,
        gmax=4,
        budget=100,
        bmax=32,
        client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)},
        beta=1.0,
        eps=1.0,
        scale=600000.0,
        alpha_age=0.1,
        rate_window_ms=60000.0,
    )
    info = st_60s.startup_info()
    assert info["scale"] == 600000.0
    assert info["rate_window_ms"] == 60000.0
    assert info["alpha_age"] == 0.1
    summ = st_60s.summary()
    assert (summ["scale"], summ["rate_window_ms"], summ["alpha_age"]) == (600000.0, 60000.0, 0.1)

    st_10s = BetaFairRAState(
        client_ids=[0, 1],
        theta=2.15,
        gmax=4,
        budget=100,
        bmax=32,
        client_draft_profiles={0: (50.0, 1.0), 1: (50.0, 1.0)},
        beta=1.0,
        eps=1.0,
        scale=100000.0,
        alpha_age=1.0,
        rate_window_ms=10000.0,
    )
    # Receipt at t=30s (30000ms) is retained at now=60000ms under 60s window, evicted under 10s window
    for st in (st_60s, st_10s):
        st.on_receipt(0, n_tok=600.0, rec_t=30000.0, arrival_ms=29990.0, uplink_ms=5.0)
        st.on_receipt(1, n_tok=60.0, rec_t=55000.0, arrival_ms=54990.0, uplink_ms=5.0)
        st.in_flight[0] = True
        st.in_flight[1] = True

    _, t60 = st_60s.choose_depth(0, now=60000.0, profile_up=[0.9, 0.9, 0.9, 0.9], fill=0.5, q_s=0.0)
    _, t10 = st_10s.choose_depth(0, now=60000.0, profile_up=[0.9, 0.9, 0.9, 0.9], fill=0.5, q_s=0.0)
    # Under 60s: r0 = 600/60 = 10 -> inv0 = 0.1; r1 = 60/60 = 1 -> inv1 = 1.0 -> inv_diff(0) = -0.45
    assert math.isclose(t60["lag_L_i"], -0.45, rel_tol=1e-12)
    # Under 10s: c0's 30s receipt evicted -> r0 = 0 -> eps=1 -> inv0 = 1.0; r1 = 60/10 = 6 -> inv1 = 1/6 -> inv_diff(0) > 0
    assert t10["lag_L_i"] > 0.0

    # Verify R014 returning-client fix in BetaFairRAState as well
    st_60s.in_flight[0] = False
    st_60s.idle_since[0] = 60000.0
    st_60s.expire_idle(63000.0)
    assert 0 not in st_60s.active and 0 not in st_60s.present
    r0 = _req(0, arrival=63050.0, gamma=4, phi=3.0)
    plan = st_60s.plan_batch([r0], now=63050.0, budget=100, bmax=32, knapsack_fn=_knapsack_fn())
    assert len(plan.admitted_ids) == 1 and plan.admitted_ids[0][0] == 0
    st_60s.commit_batch(plan, [r0], plan.selected)
    assert 0 in st_60s.active and 0 in st_60s.present


def test_beta1_ra_join_warmup_uses_active_mean_then_own_rate():
    # Established clients 0 and 1 have rates 10 tok/s and 6 tok/s over 60 s -> mean = 8 tok/s.
    # Joiner 2 joins at t=150000 ms with join_warmup_ms=3000.0.
    st = BetaFairRAState(
        client_ids=[0, 1, 2],
        theta=2.15,
        gmax=4,
        budget=100,
        bmax=32,
        client_draft_profiles={0: (5.0, 20.0), 1: (5.0, 20.0), 2: (5.0, 20.0)},
        beta=1.0,
        eps=1.0,
        scale=600000.0,
        alpha_age=0.1,
        rate_window_ms=60000.0,
        join_warmup_ms=3000.0,
        join_at={2: 150000.0},
    )
    assert st.startup_info()["join_warmup_ms"] == 3000.0
    assert st.summary()["join_warmup_ms"] == 3000.0

    # Feed established receipts inside (90000, 150000]
    st.on_receipt(0, n_tok=600.0, rec_t=140000.0, arrival_ms=139990.0, uplink_ms=5.0)
    st.on_receipt(1, n_tok=360.0, rec_t=140000.0, arrival_ms=139990.0, uplink_ms=5.0)
    st.in_flight[0] = True
    st.in_flight[1] = True

    # Admit joiner 2 at t=150000 via plan_batch + commit_batch
    r2 = _req(2, arrival=150000.0, gamma=4, phi=3.0)
    plan = st.plan_batch([r2], now=150000.0, budget=100, bmax=32, knapsack_fn=_knapsack_fn())
    assert [cid for cid, _ in plan.admitted_ids] == [2]
    st.commit_batch(plan, [r2], plan.selected)
    assert st.join_time[2] == 150000.0

    # At t=151000 ms (1s < 3s warmup), joiner 2 has 0 tokens -> gets mean_r = (10+6)/2 = 8 -> inv2 = 1/8 = 0.125
    # inv0 = 0.1, inv1 = 1/6, inv2 = 0.125; mean_inv = (0.1 + 1/6 + 0.125) / 3
    inv_warm, _ = compute_client_inv_rates(
        st.recent, st.active, now=151000.0, beta=1.0, eps=1.0,
        rate_window_ms=60000.0, join_times=st.join_time, join_warmup_ms=3000.0,
    )
    assert math.isclose(inv_warm[0], 1.0 / 10.0, rel_tol=1e-12)
    assert math.isclose(inv_warm[1], 1.0 / 6.0, rel_tol=1e-12)
    assert math.isclose(inv_warm[2], 1.0 / 8.0, rel_tol=1e-12)
    # Without warmup (default 0.0), joiner 2 would have inv=1/eps=1.0
    inv_nowarm, _ = compute_client_inv_rates(
        st.recent, st.active, now=151000.0, beta=1.0, eps=1.0,
        rate_window_ms=60000.0, join_times=st.join_time, join_warmup_ms=0.0,
    )
    assert math.isclose(inv_nowarm[2], 1.0, rel_tol=1e-12)

    # Give joiner 2 15 tokens at t=152000; at t=153000 (3s >= warmup), own rate = 15 / 3 = 5 -> inv2 = 0.2
    st.on_receipt(2, n_tok=15.0, rec_t=152000.0, arrival_ms=151990.0, uplink_ms=5.0)
    st.in_flight[2] = True
    inv_post, _ = compute_client_inv_rates(
        st.recent, st.active, now=153000.0, beta=1.0, eps=1.0,
        rate_window_ms=60000.0, join_times=st.join_time, join_warmup_ms=3000.0,
    )
    assert math.isclose(inv_post[2], 1.0 / 5.0, rel_tol=1e-12)

    # Expiry clears join_time so a returning client gets a fresh join timestamp
    st.in_flight[2] = False
    st.idle_since[2] = 153000.0
    st.expire_idle(156000.0)
    assert 2 not in st.join_time
