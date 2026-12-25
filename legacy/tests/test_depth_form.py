"""controller.lag_rule_depth_form: the term of the depth rule, weight of the tokens = max(0, V + w_z x term).

term = k (L + y/2), with L the shortfall of the client (negative: it leads) and y its running mean of tokens per round.
The setting has two independent fields. reaction gives k: "damped" is d = max(0.2, 1 - 0.8 fill), a number is that
number, "round" is V / (w_z c_w y). half_round adds y/2, or leaves it out. V = 1100, w_z = 500, c_w = 3.

All expected values are typed by hand. The worked state is L = -4, y = 4, d = 0.8:
  damped, false   0.8 x (-4)              = -3.2      z = -1600    weight 0
  damped, true    0.8 x (-4 + 2)          = -1.6      z =  -800    weight 300
  0.3, true       0.3 x (-4 + 2)          = -0.6      z =  -300    weight 800
  round, true     1100/6000 x (-4 + 2)    = -0.3667   z =  -183.3  weight 916.7
"""

from __future__ import annotations

import json
import sys

import pytest
import test_stall_event as program  # the whole program with fixed models; it also puts stand-ins for missing packages

from edge_specsim.lag_rule import BetaFairRAState, DepthForm, LagRuleState, lag_rule_depth_form_setting

PRESENT, D2 = DepthForm("damped", False), DepthForm("damped", True)
D3, ROUND = DepthForm(0.3, True), DepthForm("round", True)
FILL = 0.25          # d = 1 - 0.8 x 0.25 = 0.8
HALF = [0.5] * 4     # acceptance of every position: tokens per round 1, 1.5, 1.75, 1.875, 1.9375 at depth 0 to 4


def _state(form, lead, y, cls=LagRuleState, **kwargs):
    """Two clients. Client 0 leads the mean by `lead` tokens and has a first counted round of y tokens."""
    state = cls([0, 1], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (10.0, 25.0), 1: (10.0, 25.0)},
                depth_form=form, **kwargs)
    if y is not None:
        state.on_receipt(0, y, 1000.0, 900.0, 10.0)
    state.S = {0: 100.0 + lead, 1: 100.0 - lead}
    return state


def _choose(state, q_s=0.0):
    return state.choose_depth(0, 1000.0, HALF, FILL, q_s)


# --- the checks. Each takes a class, so that a wrong rule can be put through the same check ----------------------------

def check_worked_example(cls):
    for form, term, z in ((PRESENT, -3.2, -1600.0), (D2, -1.6, -800.0), (D3, -0.6, -300.0), (ROUND, -11 / 30, -550 / 3)):
        _, terms = _choose(_state(form, lead=4.0, y=4, cls=cls))
        assert terms["lag_L_i"] == -4.0 and terms["lag_y"] == 4.0 and terms["lag_d"] == pytest.approx(0.8, abs=1e-12)
        assert terms["lag_term"] == pytest.approx(term, abs=1e-12)
        assert terms["lag_z"] == pytest.approx(z, abs=1e-9)


def check_depths_of_the_worked_example(cls):
    """Two clients, price 2.15 ms, queue price 5, the verifier-time test off. One more draft token at depth g is worth
    weight x 0.5^g and costs 5 x 2.15 + 0.5 x 2 x 2.15^2 x (2g + 1) = 24.6, 33.9, 43.1, 52.4 for g = 1 to 4.
      weight 0:      nothing pays                                         depth 0
      weight 300:    150, 75, 37.5 < 43.1                                 depth 2
      weight 800:    400, 200, 100, 50 < 52.4                             depth 3
      weight 916.7:  458, 229, 115, 57.3 > 52.4                           depth 4"""
    got = [_choose(_state(form, lead=4.0, y=4, cls=cls, hold_back_mode="always"), q_s=5.0)[0] for form in (PRESENT, D2, D3, ROUND)]
    assert got == [0, 2, 3, 4]


def check_the_term_decides_who_leads(cls):
    """L = -1 and y = 4: with half a round added the client is behind by one token, term 0.3 x (-1 + 2) = 0.3. It keeps at
    least the full weight, and the verifier-time test, which is for clients ahead, is not entered."""
    depth, terms = _choose(_state(D3, lead=1.0, y=4, cls=cls))
    assert terms["lag_L_i"] == -1.0 and terms["lag_term"] == pytest.approx(0.3, abs=1e-12)
    assert terms["lag_z"] == pytest.approx(150.0, abs=1e-9)
    assert terms["lag_g0"] is None and terms["lag_hold_evaluated"] is False and depth == 4
    # the present rule reads the same client as ahead
    _, terms = _choose(_state(PRESENT, lead=1.0, y=4, cls=cls))
    assert terms["lag_z"] == pytest.approx(-400.0, abs=1e-9) and terms["lag_g0"] is not None


def check_y_is_a_running_mean(cls):
    """Weight 0.05: 4, then 0.95 x 4 + 0.05 x 2 = 3.9, then 0.95 x 3.9 + 0.05 x 5 = 3.955."""
    state = _state(D3, lead=4.0, y=4, cls=cls)
    assert state.y == {0: 4.0}
    state.on_receipt(0, 2, 2000.0, 1900.0, 10.0)
    assert state.y == {0: pytest.approx(3.9, abs=1e-12)}
    state.on_receipt(0, 5, 3000.0, 2900.0, 10.0)
    assert state.y == {0: pytest.approx(3.955, abs=1e-12)}


def check_a_client_that_leaves_loses_y(cls):
    """Client 0 has y = 4 and no request at the server. It leaves in three ways: idle, seen at a depth choice; idle, seen at
    a batch start; and by the stall repair. Then it joins again with one waiting request, and has no y until its next receipt."""
    def idle(state):
        state.in_flight[0], state.idle_since[0] = False, 1000.0
        return state

    def at_a_depth_choice():
        state = idle(_state(D3, 4.0, 4, cls=cls))
        state.choose_depth(1, 3000.0, HALF, FILL, 0.0)
        return state

    def at_a_batch_start(repair):
        state = _state(D3, 4.0, 4, cls=cls, stall_repair=repair)
        if not repair:
            idle(state)
        state.last_receipt_time[1] = 2900.0
        state.commit_batch(state.plan_batch([], 3000.0, 100, 32, None), [], [])
        return state

    for state in (at_a_depth_choice(), at_a_batch_start(False), at_a_batch_start(True)):
        assert state.active == {1} and state.y == {}
        request = program_request(0, 5000.0)
        state.last_receipt_time[1] = 5000.0
        state.commit_batch(state.plan_batch([request], 5000.0, 100, 32, _knapsack()), [request], [request])
        assert state.active == {0, 1} and state.y == {}
        _, terms = state.choose_depth(0, 5100.0, HALF, FILL, 0.0)
        assert terms["lag_y"] is None
        state.on_receipt(0, 3, 5200.0, 5000.0, 10.0)
        assert state.y == {0: 3.0}


def program_request(client, arrival, gamma=0):
    from edge_specsim.models import DraftResult
    from edge_specsim.verification_queue import VerificationRequest
    return VerificationRequest(
        client_id=client, arrival_time=float(arrival), gamma=gamma, candidate_token_ids=[7] * gamma, weight=1.0,
        deadline=None, expected_acceptance_rate=0.5, expected_acceptance_profile=[0.5] * gamma, context_token_ids=[1],
        draft=DraftResult(client, [7] * gamma, [], "", 0.0, 0), remaining_tokens=50, future=None)


def _knapsack():
    from edge_specsim.verification_queue import VerificationQueue
    return VerificationQueue()._select_knapsack


CHECKS = (check_worked_example, check_depths_of_the_worked_example, check_the_term_decides_who_leads,
          check_y_is_a_running_mean, check_a_client_that_leaves_loses_y)


@pytest.mark.parametrize("check", CHECKS)
def test_rule(check):
    check(LagRuleState)


def test_y_is_cleared_at_the_admission_too():
    """A value that was left over for a client outside the active set is gone when it joins, in both ways to admit it."""
    for way in ("admit_joiners", "commit_batch"):
        state = _state(D3, 4.0, None, join_at={1: 60000.0})
        state.S, state.y = {0: 104.0}, {0: 4.0, 1: 4.0}
        request = program_request(1, 60010.0)
        if way == "admit_joiners":
            state.admit_joiners([request], 60020.0)
        else:
            state.commit_batch(state.plan_batch([request], 60020.0, 100, 32, _knapsack()), [request], [request])
        assert state.active == {0, 1} and state.y == {0: 4.0}, way


def test_y_moves_neither_the_counters_nor_the_batches():
    """y/2 goes only into the term: with y = 5 for one client and none for the other, counters, cap and batch stay."""
    plans, counters = [], []
    for y in ({}, {0: 5.0}):
        state = _state(D3, 15.0, None, surplus_cap=10.0)   # the mean is 100, so the cap cuts client 0 from 115 to 110
        state.y = y
        state.choose_depth(0, 1000.0, HALF, FILL, 0.0)
        plans.append([r.client_id for r in state.plan_batch(
            [program_request(0, 900.0), program_request(1, 900.0)], 1100.0, 100, 1, _knapsack()).selected])
        counters.append(dict(state.S))
    assert plans == [[1], [1]] and counters == [{0: 110.0, 1: 85.0}] * 2


def test_before_the_first_counted_round_there_is_no_half_round():
    """L = -4 and no y: 0.8 x (-4) = -3.2, 0.3 x (-4) = -1.2, and 0 for the round form, whose reaction is not known yet."""
    for form, term in ((PRESENT, -3.2), (D2, -3.2), (D3, -1.2), (ROUND, 0.0), (DepthForm("round", False), 0.0)):
        _, terms = _choose(_state(form, lead=4.0, y=None))
        assert terms["lag_y"] is None and terms["lag_term"] == pytest.approx(term, abs=1e-12)
        assert terms["lag_z"] == pytest.approx(500.0 * term, abs=1e-9)


def test_the_two_fields_are_independent():
    """The other two combinations at L = -4, y = 4, d = 0.8: 0.3 x (-4) = -1.2 and 1100/6000 x (-4) = -0.7333."""
    for form, term in ((DepthForm(0.3, False), -1.2), (DepthForm("round", False), -22 / 30)):
        assert _choose(_state(form, lead=4.0, y=4))[1]["lag_term"] == pytest.approx(term, abs=1e-12)


def test_the_constant_does_not_depend_on_the_load():
    """fill 0, 0.5 and 1 give d = 1, 0.6 and 0.2. The damped term follows d: -2, -1.2, -0.4. The others stay."""
    for form, want in ((D2, (-2.0, -1.2, -0.4)), (D3, (-0.6,) * 3), (ROUND, (-11 / 30,) * 3)):
        got = [_state(form, 4.0, 4).choose_depth(0, 1000.0, HALF, fill, 0.0)[1]["lag_term"] for fill in (0.0, 0.5, 1.0)]
        assert got == [pytest.approx(x, abs=1e-12) for x in want]


def test_the_round_form_reaches_weight_zero_at_three_rounds():
    """Without the half round a lead of 3 y = 12 tokens gives 1100 x (1 - 12/12) = 0; with it, a lead of 3.5 y = 14 tokens."""
    for form, lead in ((DepthForm("round", False), 12.0), (ROUND, 14.0)):
        assert _choose(_state(form, lead=lead, y=4))[1]["lag_z"] == pytest.approx(-1100.0, abs=1e-9)


def test_a_mean_of_zero_tokens_per_round_does_not_divide_by_zero():
    """A round can commit no token if the verifier returns none. The size of a round is then unknown, as before the first one."""
    assert _choose(_state(ROUND, lead=4.0, y=0))[1]["lag_term"] == 0.0


def test_a_client_outside_the_active_set_has_the_term_zero():
    state = _state(D3, lead=4.0, y=4, join_at={1: 60000.0})
    state.S = {0: 104.0}
    _, terms = state.choose_depth(1, 1000.0, HALF, FILL, 0.0)
    assert terms["lag_L_i"] == 0.0 and terms["lag_y"] is None and terms["lag_term"] == 0.0 and terms["lag_z"] == 0.0


# --- the report --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("form", [PRESENT, D2, D3, ROUND])
def test_the_form_is_reported_as_it_was_set(form):
    state = _state(form, 4.0, 4)
    want = {"reaction": form.reaction, "half_round": form.half_round}
    assert state.startup_info()["depth_form"] == want and state.summary()["depth_form"] == want
    _, terms = _choose(state)
    assert terms["lag_form_reaction"] == str(form.reaction) and terms["lag_form_half_round"] is form.half_round


def test_without_the_option_nothing_new_is_reported_and_the_values_are_those_of_the_present_form():
    old, new = _state(None, 4.0, 4), _state(PRESENT, 4.0, 4)
    assert "depth_form" not in old.startup_info() and "depth_form" not in old.summary()
    (depth, terms), (depth_new, terms_new) = _choose(old), _choose(new)
    assert not {"lag_y", "lag_term", "lag_form_reaction", "lag_form_half_round"} & set(terms)
    assert depth == depth_new and terms == {k: terms_new[k] for k in terms}


def test_windowed_fairness_has_its_own_depth_rule():
    with pytest.raises(TypeError):
        BetaFairRAState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (10.0, 25.0)}, depth_form=D3)


# --- values that stop the run at the start -------------------------------------------------------------------------------

def test_setting():
    assert lag_rule_depth_form_setting({}, True) is None and lag_rule_depth_form_setting({}, False) is None
    for reaction in ("damped", "round", 0.3, 1):
        for half in (True, False):
            raw = {"lag_rule_depth_form": {"reaction": reaction, "half_round": half}}
            assert lag_rule_depth_form_setting(raw, True) == DepthForm(reaction, half)
            with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
                lag_rule_depth_form_setting(raw, False)


@pytest.mark.parametrize("raw", [
    None, True, 0.3, "D3", "damped", [], {}, {"reaction": 0.3}, {"half_round": True},
    {"reaction": 0.3, "half_round": True, "k": 0.3},
    {"reaction": "constant", "half_round": True}, {"reaction": "Damped", "half_round": True}, {"reaction": "0.3", "half_round": True},
    {"reaction": None, "half_round": True}, {"reaction": True, "half_round": True}, {"reaction": [0.3], "half_round": True},
    {"reaction": 0, "half_round": True}, {"reaction": 0.0, "half_round": True}, {"reaction": -0.3, "half_round": True},
    {"reaction": float("nan"), "half_round": True}, {"reaction": float("inf"), "half_round": True},
    {"reaction": 0.3, "half_round": "true"}, {"reaction": 0.3, "half_round": 1}, {"reaction": 0.3, "half_round": None},
])
def test_a_wrong_value_is_refused(raw):
    with pytest.raises(ValueError, match="lag_rule_depth_form"):
        lag_rule_depth_form_setting({"lag_rule_depth_form": raw}, True)


@pytest.mark.parametrize("method, raw", [
    ("lag_rule", {"reaction": 0.0, "half_round": True}), ("lag_rule", {"reaction": "constant", "half_round": True}),
    ("windowed_fairness", {"reaction": 0.3, "half_round": True}), ("deficit", {"reaction": 0.3, "half_round": True}),
    ("wisp", {"reaction": 0.3, "half_round": True}),
])
def test_a_wrong_setting_stops_the_run_before_the_models_load(monkeypatch, tmp_path, method, raw):
    program._Target.made = 0
    with pytest.raises(ValueError, match="lag_rule_depth_form"):
        program._simulator(monkeypatch, tmp_path, method, change=lambda cfg: cfg["controller"].update(lag_rule_depth_form=raw))
    assert program._Target.made == 0


# --- the whole program -------------------------------------------------------------------------------------------------

def _whole_run(monkeypatch, folder, form):
    def change(cfg):
        cfg["verification_batching"]["theta_f_fixed_ms"] = 4.0   # a price at which the depth is not at its limit
        if form is not None:
            cfg["controller"]["lag_rule_depth_form"] = {"reaction": form.reaction, "half_round": form.half_round}
    return program._run(program._simulator(monkeypatch, folder, "lag_rule", change=change))


@pytest.mark.parametrize("form", [D2, D3, ROUND])
def test_every_round_of_a_run_follows_the_form(monkeypatch, tmp_path, form):
    """y, the term and z are worked out again from the tokens, L and d in the log, client by client."""
    sim = _whole_run(monkeypatch, tmp_path, form)
    y, ahead = {}, 0
    for row in sorted(sim.records, key=lambda r: r["draft_start_ms"]):
        c = row["client_id"]
        assert row["lag_y"] == (None if c not in y else pytest.approx(y[c], abs=1e-9))
        k = {"damped": row["lag_d"], "round": 1100.0 / (1500.0 * y[c]) if c in y else 0.0}.get(form.reaction, form.reaction)
        term = k * (row["lag_L_i"] + 0.5 * y.get(c, 0.0))
        assert row["lag_term"] == pytest.approx(term, abs=1e-9) and row["lag_z"] == pytest.approx(500.0 * term, abs=1e-6)
        assert (row["lag_g0"] is None) == (row["lag_z"] >= 0.0)
        assert row["lag_form_reaction"] == str(form.reaction) and row["lag_form_half_round"] is True
        ahead += row["lag_z"] < 0.0
        y[c] = row["useful_tokens"] if c not in y else 0.95 * y[c] + 0.05 * row["useful_tokens"]
    assert 50 < ahead < len(sim.records)
    want = {"reaction": form.reaction, "half_round": True}
    for name, key in (("summary.json", "lag_rule"), ("run_config.json", "lag_rule_startup")):
        assert json.loads((tmp_path / "run_artifacts" / name).read_text())[key]["depth_form"] == want


def test_the_present_form_set_by_hand_gives_the_rounds_of_the_run_without_the_option(monkeypatch, tmp_path):
    old, new = _whole_run(monkeypatch, tmp_path / "old", None), _whole_run(monkeypatch, tmp_path / "new", PRESENT)
    (rows, _), (rows_new, _) = program._content(old), program._content(new)
    assert rows == [{k: v for k, v in r.items() if k in rows[0]} for r in rows_new]
    assert [r["gamma"] for r in rows] != [r["gamma"] for r in program._content(_whole_run(monkeypatch, tmp_path / "d3", D3))[0]]


# --- wrong rules must fail the checks above ------------------------------------------------------------------------------

class _Subtracts(LagRuleState):
    """y/2 is subtracted: the same as a mean of -y tokens."""
    def choose_depth(self, *args, **kwargs):
        kept, self.y = self.y, {c: -v for c, v in self.y.items()}
        try:
            return super().choose_depth(*args, **kwargs)
        finally:
            self.y = kept


class _DampsTheConstant(LagRuleState):
    def choose_depth(self, client_id, now, profile_up, fill, q_s, gamma_choices=None):
        kept = self.depth_form
        if not isinstance(kept.reaction, str):
            self.depth_form = DepthForm(kept.reaction * max(0.2, 1.0 - 0.8 * fill), kept.half_round)
        try:
            return super().choose_depth(client_id, now, profile_up, fill, q_s, gamma_choices)
        finally:
            self.depth_form = kept


class _KeepsY(LagRuleState):
    """y survives a removal."""
    def expire_idle(self, now):
        kept = dict(self.y)
        expired = super().expire_idle(now)
        self.y = kept
        return expired

    def commit_batch(self, plan, eligible, actual_selected):
        kept = dict(self.y)
        diag = super().commit_batch(plan, eligible, actual_selected)
        self.y = kept
        return diag


@pytest.mark.parametrize("wrong, check", [
    (_Subtracts, check_worked_example), (_Subtracts, check_the_term_decides_who_leads),
    (_DampsTheConstant, check_worked_example), (_KeepsY, check_a_client_that_leaves_loses_y),
])
def test_a_wrong_rule_fails(wrong, check):
    with pytest.raises(AssertionError):
        check(wrong)
