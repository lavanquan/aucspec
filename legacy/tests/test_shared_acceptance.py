"""controller.lag_rule_shared_acceptance: until the first drafted token of a client that joined has been judged, its depth is
chosen with the acceptance of all clients together in place of the starting value 0.5.

By position, the counts of all clients are summed and the bound of the learner is computed from the sums. A position that
nobody has reached keeps 0.5. Clients of the start, the value of a request in a batch and every later round are as before.
All expected values are typed by hand.
"""

from __future__ import annotations

import json
import math

import pytest
import test_stall_event as program  # the whole program with fixed models; it also puts stand-ins for missing packages

from edge_specsim.controller import OnlineController
from edge_specsim.lag_rule import LagRuleState
from edge_specsim.lag_rule import lag_rule_shared_acceptance_setting as _setting
from edge_specsim.models import ClientProfile

COLUMNS = ("lag_shared_up", "lag_shared_accepted", "lag_shared_rejected")
JOINER, START = 32, 5   # START: a client of the start without a judged token


def _client(number, accepted=(), rejected=()):
    client = ClientProfile(
        client_id=number, prompt_queue=None, draft_model_id="d", draft_device_class="default", draft_tokens_per_second=40.0,
        draft_fixed_latency_ms=5.0, rtt_ms=20.0, uplink_mbps=50.0, downlink_mbps=50.0, uplink_base_snr_db=15.0,
        downlink_base_snr_db=15.0, uplink_snr_jitter_db=0.0, downlink_snr_jitter_db=0.0, snr_period_ms=1000.0,
        snr_phase_rad=0.0, wireless_weight=1.0, packet_loss=0.0, alpha_ucb_scale=1.5)
    client.alpha_position_successes = {k: float(v) for k, v in enumerate(accepted, 1) if v}
    client.alpha_position_failures = {k: float(v) for k, v in enumerate(rejected, 1) if v}
    client.alpha_observed_tokens = int(sum(accepted) + sum(rejected))
    client.refresh_learning_stats(0)
    return client


def _server(on=True):
    """32 clients of the start and client 32, which joins. Clients 0 and 1 have counts at positions 1 and 2, and client 1 has
    left. Position 1: 400 + 200 accepted, 200 + 200 rejected. Position 2: 250 + 50 accepted, 150 + 150 rejected."""
    clients = [_client(c) for c in range(33)]
    clients[0], clients[1] = _client(0, (400, 250), (200, 150)), _client(1, (200, 50), (200, 150))
    state = LagRuleState(range(33), theta=2.15, gmax=4, budget=100, bmax=32, shared_acceptance=on,
                         client_draft_profiles={c: (5.0, 25.0) for c in range(33)}, join_at={JOINER: 50.0})
    state.active.discard(1)
    controller = OnlineController(gamma_choices=[0, 1, 2, 3, 4], V=1100.0, min_tps=12.0, server_price_scale=0.02, policy="capacity_dpp")
    controller.lag_rule = state
    if on:
        controller.shared_acceptance_bounds = lambda client, gamma: client.shared_acceptance_bounds(clients, gamma, 0)
    return controller, clients, state


def _numbers(text):
    return [float(x) for x in text.split(",")] if text else []


# ln(3 / 0.05) = 4.0943446.
# Position 1: mean 0.6, 1000 counts: 0.6 + 1.5 (sqrt(2 x 0.24 x 4.0943446 / 1000) + 3 x 4.0943446 / 1000)
#   = 0.6 + 1.5 (0.0443315 + 0.0122830) = 0.6849219
# Position 2: mean 0.5, 600 counts: 0.5 + 1.5 (sqrt(2 x 0.25 x 4.0943446 / 600) + 3 x 4.0943446 / 600)
#   = 0.5 + 1.5 (0.0584119 + 0.0204717) = 0.6183255
UP = [0.6849219, 0.6183255, 0.5, 0.5]


def test_the_bounds_come_from_the_sums_of_the_counts():
    _, clients, _ = _server()
    up, accepted, rejected = clients[JOINER].shared_acceptance_bounds(clients, 4, 0)
    assert accepted == [600.0, 300.0, 0.0, 0.0] and rejected == [400.0, 300.0, 0.0, 0.0]
    assert up == pytest.approx(UP, abs=1e-6)
    # without any count it is the starting value
    assert clients[JOINER].shared_acceptance_bounds(clients[5:], 4, 0) == ([0.5] * 4, [0.0] * 4, [0.0] * 4)


def test_a_joiner_without_a_judged_token_reads_all_clients():
    """31 active clients, 2.15 ms per position, no backlog: position g + 1 costs 31 x 2.15^2 / 2 = 71.65 times 3, 5, 7, 9, which
    is 215, 358, 502, 645. It is worth 1100 x the product of the bounds. All clients: 753, 466, 233, so depth 2. With 0.5: 550,
    275, so depth 1."""
    controller, clients, state = _server()
    assert controller.choose_gamma(clients[JOINER], 1) == 2
    terms = controller.last_decision_terms
    assert _numbers(terms["lag_shared_up"]) == pytest.approx(UP, abs=1e-6)
    assert _numbers(terms["lag_shared_accepted"]) == [600.0, 300.0, 0.0, 0.0]
    assert _numbers(terms["lag_shared_rejected"]) == [400.0, 300.0, 0.0, 0.0]
    assert terms["lag_Pi_i"] == pytest.approx(0.6849219 * 0.6183255 * 0.25, abs=1e-6)
    assert state.summary()["shared_acceptance_decisions"] == 1
    # the value of its request in a batch keeps its own estimate
    assert [controller.decision_acceptance_profile(clients[JOINER], 4, use_ucb=b) for b in (True, False)] == [[0.5] * 4] * 2
    off, clients, state = _server(on=False)
    assert off.choose_gamma(clients[JOINER], 1) == 1
    assert not set(COLUMNS) & set(off.last_decision_terms)
    assert not [key for key in {**state.startup_info(), **state.summary()} if "shared" in key]


def test_a_client_of_the_start_keeps_the_starting_value():
    controller, clients, state = _server()
    assert controller.choose_gamma(clients[START], 1) == 1
    assert [controller.last_decision_terms[c] for c in COLUMNS] == ["", "", ""]
    assert state.summary()["shared_acceptance_decisions"] == 0


@pytest.mark.parametrize("accepted, own", [(0, [1.0, 0.5, 0.5, 0.5]), (1, [1.0, 0.5, 0.5, 0.5])])
def test_the_first_judged_token_ends_it(accepted, own):
    """One count gives a bound above 1, which is cut to 1 - 1e-6. A round without a draft judges nothing."""
    controller, clients, _ = _server()
    joiner = clients[JOINER]
    joiner.observe_acceptance_feedback(0, 0, 0)
    controller.choose_gamma(joiner, 1)
    assert controller.last_decision_terms["lag_shared_up"]
    joiner.observe_acceptance_feedback(1, accepted, 1)
    joiner.refresh_learning_stats(2)
    controller.choose_gamma(joiner, 2)
    assert [controller.last_decision_terms[c] for c in COLUMNS] == ["", "", ""]
    assert controller.last_decision_terms["lag_Pi_i"] == pytest.approx(math.prod(own), abs=1e-5)


# --- the setting ---------------------------------------------------------------------------------------------------------

def test_setting():
    name = "lag_rule_shared_acceptance"

    def lag_rule_shared_acceptance_setting(cfg, enabled, mode="v1_native"):
        return _setting(cfg, enabled, mode)
    assert [lag_rule_shared_acceptance_setting(c, True) for c in ({}, None, {name: False}, {name: True})] == [False, False, False, True]
    assert lag_rule_shared_acceptance_setting({name: False}, False) is False
    assert lag_rule_shared_acceptance_setting({name: True, "learning": {"profile_mode": "position"}}, True) is True
    for value in ("true", 1, 0, None, [True]):
        with pytest.raises(ValueError, match="must be true or false"):
            lag_rule_shared_acceptance_setting({name: value}, True)
    with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
        lag_rule_shared_acceptance_setting({name: True}, False)
    with pytest.raises(ValueError, match="profile_mode: position"):
        lag_rule_shared_acceptance_setting({name: True, "learning": {"profile_mode": "prefix"}}, True)


@pytest.mark.parametrize("mode", ["prefix_fanout", "prompt_logprobs", "v1_native"])
@pytest.mark.parametrize("first", [None, False, "order_only", True])
def test_where_drafted_positions_cost_time_the_first_request_must_have_no_draft(monkeypatch, tmp_path, mode, first):
    def change(cfg):
        cfg["models"]["target_verify_mode"] = mode
        cfg["controller"]["lag_rule_shared_acceptance"] = True
        if first is not None:
            cfg["controller"]["lag_rule_first_requests"] = first
    program._Target.made = 0
    if first is True or mode == "v1_native":
        assert program._simulator(monkeypatch, tmp_path, "lag_rule", change=change)._lag_rule.shared_acceptance is True
        return
    with pytest.raises(ValueError, match=f"target_verify_mode: {mode} requires controller.lag_rule_first_requests: true"):
        program._simulator(monkeypatch, tmp_path, "lag_rule", change=change)
    assert program._Target.made == 0


@pytest.mark.parametrize("method", ["windowed_fairness", "deficit", "wisp"])
def test_another_method_stops_the_run_before_the_models_load(monkeypatch, tmp_path, method):
    program._Target.made = 0
    with pytest.raises(ValueError, match="lag_rule_shared_acceptance"):
        program._simulator(monkeypatch, tmp_path, method, change=lambda cfg: cfg["controller"].update(lag_rule_shared_acceptance=True))
    assert program._Target.made == 0


@pytest.mark.parametrize("settings, more", [
    ({"lag_rule_shared_acceptance": True}, " shared_acceptance=True"), ({"lag_rule_shared_acceptance": False}, ""),
    ({"lag_rule_shared_acceptance": True, "lag_rule_first_requests": True}, " first_requests=True shared_acceptance=True"),
    ({"lag_rule_shared_acceptance": True, "lag_rule_first_requests": "order_only"}, " first_requests=order_only shared_acceptance=True")])
def test_the_start_line_names_the_option(monkeypatch, tmp_path, capsys, settings, more):
    def change(cfg):
        cfg["models"]["target_verify_mode"] = "v1_native"
        cfg["controller"].update(settings)
    program._simulator(monkeypatch, tmp_path, "lag_rule", change=change)
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("lag_rule enabled=true")]
    assert len(lines) == 1 and lines[0].partition(" n_i_timing_mode=")[2] == "virtual_clock_r4" + more


def test_the_counts_of_a_client_that_left_stay_in_the_sums(monkeypatch, tmp_path):
    """The worked sums above, read for client 20. Client 0 has left and client 1 is still there."""
    def change(cfg):
        cfg["simulation"].update(membership_event="fanout_dyn_smoke", num_clients=64, population_n_max=64)
        cfg["dataset"]["num_questions"] = 64 * 40
        cfg["controller"].update(lag_rule_shared_acceptance=True, lag_rule_first_requests=True)
    sim = program._simulator(monkeypatch, tmp_path, "lag_rule", change=change)
    for c, accepted, rejected in ((0, (400, 250), (200, 150)), (1, (200, 50), (200, 150))):
        sim.clients[c].alpha_position_successes = {k: float(v) for k, v in enumerate(accepted, 1)}
        sim.clients[c].alpha_position_failures = {k: float(v) for k, v in enumerate(rejected, 1)}
        sim.clients[c].current_sample = program.PromptSample("q", "gsm8k", "q", 96)
    sim._done_clients = {0}
    assert [c.client_id for c in sim._active_clients()] == [1]
    up, accepted, rejected = sim.controller.shared_acceptance_bounds(sim.clients[20], 4)
    assert accepted == [600.0, 300.0, 0.0, 0.0] and rejected == [400.0, 300.0, 0.0, 0.0]
    assert up == pytest.approx(UP, abs=1e-6)


# --- the whole program: 16 clients, 32 join at 30 s and 16 at 45 s ---------------------------------------------------------

def _run(monkeypatch, folder, on, first=False, joiners=True):
    """Also returns, for each decision, the client and the number of rounds judged before it, and the acceptance sent with it."""
    def change(cfg):
        cfg["controller"].update({"lag_rule_shared_acceptance": True} if on else {})
        cfg["controller"].update({"lag_rule_first_requests": first} if first else {})
        if first is not True:
            cfg["models"]["target_verify_mode"] = "v1_native"   # with fan-out the option needs a first request without a draft
        cfg["verification_batching"]["theta_f_fixed_ms"] = 4.0
        if joiners:
            cfg["simulation"].update(membership_event="fanout_dyn_smoke", num_clients=64, population_n_max=64)
            cfg["dataset"]["num_questions"] = 64 * 40
            cfg["experiment"]["measurement_seconds"] = 65.0
            cfg["verification_batching"].update(max_batch_size=32, verify_token_budget=100, theta_f_fixed_ms=2.15)
    sim = program._simulator(monkeypatch, folder, "lag_rule", change=change)
    judged, decisions, sent = [], [], []
    observe, choose, submit = ClientProfile.refresh_learning_stats, sim.controller.choose_gamma, sim.verifier.submit

    def refresh(client, total_rounds):
        observe(client, total_rounds)
        judged.append(client.client_id)

    def chosen(client, total_rounds):
        before = len(judged)
        gamma = choose(client, total_rounds)
        del judged[before:]   # the choice computes the bounds anew, without a new round
        decisions.append((client.client_id, before))
        return gamma

    async def submitted(**kwargs):
        sent.append((kwargs["client_id"], kwargs["expected_acceptance_profile"]))
        return await submit(**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(ClientProfile, "refresh_learning_stats", refresh)
        sim.controller.choose_gamma, sim.verifier.submit = chosen, submitted
        program._run(sim)
    return sim, judged, decisions, sent


def _bound(good, bad):
    n = good + bad
    if n == 0:
        return 0.5
    mean, log = min(max(good / n, 1e-6), 1 - 1e-6), math.log(60.0)
    return min(mean + 1.5 * (math.sqrt(2 * mean * (1 - mean) * log / n) + 3 * log / n), 1 - 1e-6)


@pytest.mark.parametrize("first", [False, True, "order_only"])
def test_every_decision_of_a_run_reads_the_rounds_judged_before_it(monkeypatch, tmp_path, first):
    """The counts are added up again from the rounds, in the order in which they were judged."""
    sim, judged, decisions, sent = _run(monkeypatch, tmp_path, True, first)
    rounds = {}
    for r in sorted(sim.records, key=lambda r: r["draft_start_ms"]):
        rounds.setdefault(r["client_id"], []).append(r)
    of, seen, order = {c: iter(rs) for c, rs in rounds.items()}, dict.fromkeys(rounds, 0), []
    for c in judged:   # the round that this judgment ended; the last ones may lie after the end of the measurement
        order.append(next(of[c], None) if c in of else None)
    good, bad, done, own, used, changed = [0] * 6, [0] * 6, 0, dict.fromkeys(rounds, 0), {}, 0
    for c, before in decisions:
        for r in order[done:before]:
            if r is not None and r["gamma"] > 0:
                for k in range(1, r["accepted_length"] + 1):
                    good[k] += 1
                bad[r["accepted_length"] + 1] += r["accepted_length"] < r["gamma"]
                own[r["client_id"]] += 1
        done = before
        if c not in rounds or seen[c] == len(rounds[c]):
            continue
        row = rounds[c][seen[c]]
        seen[c] += 1
        if c >= 16 and own[c] == 0:
            assert _numbers(row["lag_shared_accepted"]) == good[1:5] and _numbers(row["lag_shared_rejected"]) == bad[1:5]
            up = [_bound(good[k], bad[k]) for k in range(1, 5)]
            assert _numbers(row["lag_shared_up"]) == pytest.approx(up, abs=1e-12)
            assert row["lag_Pi_i"] == pytest.approx(math.prod(up), abs=1e-12)
            used.setdefault(c, []).append(row)
            changed += up != [0.5] * 4
        else:
            assert [row[name] for name in COLUMNS] == ["", "", ""]
    assert sorted(used) == list(range(16, 64)) and changed >= 48
    # with first requests first, the first round has no draft, and the second one reads all clients again
    assert all((rows[0]["gamma"] == 0 and len(rows) >= 2) if first is True else rows[0]["gamma"] > 0 for rows in used.values())
    before_any = {c: [a for x, a in sent if x == c][:len(rows)] for c, rows in used.items()}
    assert all(a == [0.5] * len(a) for rows in before_any.values() for a in rows)
    saved = [json.loads((tmp_path / "run_artifacts" / name).read_text()) for name in ("run_config.json", "summary.json")]
    assert saved[0]["lag_rule_startup"]["shared_acceptance"] is True and saved[1]["lag_rule"]["shared_acceptance"] is True
    assert saved[1]["lag_rule"]["shared_acceptance_decisions"] >= sum(len(rows) for rows in used.values())


def test_the_option_changes_joiners_only_and_nothing_without_them(monkeypatch, tmp_path):
    off, on = (program._content(_run(monkeypatch, tmp_path / str(x), x, joiners=False)[0]) for x in (False, True))
    assert len(on[0]) > 500 and [[r.pop(c) for c in COLUMNS] for r in on[0]] == [["", "", ""]] * len(on[0])
    assert on[1].pop("shared_acceptance") is True and on[1].pop("shared_acceptance_decisions") == 0
    assert on == off
    off, on = (_run(monkeypatch, tmp_path / ("join" + str(x)), x)[0].records for x in (False, True))
    first = [{r["client_id"]: r["gamma"] for r in sorted(rows, key=lambda r: -r["draft_start_ms"])} for rows in (off, on)]
    assert first[0] != first[1]   # the depth of the first round of each client
    assert not set(COLUMNS) & {key for r in off for key in r}
