"""controller.lag_rule_first_requests: the first request of a client that joins goes before the knapsack, without a draft.

Order in a batch: overdue requests, then the requests of clients that joined and have no receipt since, in order of
arrival, then the knapsack. A client outside the active set drafts nothing, and that round does not enter y, the running
mean of its tokens per round. With the value order_only the order is the same, and the joiner keeps its usual draft, so its
first round enters y. All expected values are typed by hand.
"""

from __future__ import annotations

import copy
import json

import pytest
import test_stall_event as program  # the whole program with fixed models; it also puts stand-ins for missing packages

from edge_specsim.lag_rule import DepthForm, LagRuleState, lag_rule_first_requests_setting
from edge_specsim.models import DraftResult
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest

D3 = DepthForm(0.3, True)
OVERDUE, LATER, EARLIER = 0, 4, 5   # the clients of the worked queue; 1, 2 and 3 wait as usual


def _request(client, arrival, gamma=0):
    return VerificationRequest(
        client_id=client, arrival_time=float(arrival), gamma=gamma, candidate_token_ids=[7] * gamma, weight=1.0,
        deadline=None, expected_acceptance_rate=0.5, expected_acceptance_profile=[0.5] * gamma, context_token_ids=[1],
        draft=DraftResult(client, [7] * gamma, [], "", 0.0, 0), remaining_tokens=50, future=None)


def _state(cls=LagRuleState, on=True, clients=6, join=(LATER, EARLIER), **kwargs):
    return cls(list(range(clients)), theta=2.15, gmax=4, budget=100, bmax=32,
               client_draft_profiles={c: (10.0, 25.0) for c in range(clients)}, join_at={c: 50.0 for c in join},
               first_requests=on, **kwargs)


def _plan(state, requests, now, places=32, budget=100):
    return state.plan_batch(requests, now, budget, places, VerificationQueue()._select_knapsack)


def _start(state, requests, now, places=32, budget=100):
    plan = _plan(state, requests, now, places, budget)
    state.commit_batch(plan, requests, plan.selected)
    return plan


def _worked_queue(cls, on=True):
    """Six requests at 110 ms. That of client 0 has been passed over 100 times, more than any limit here. Clients 4 and 5
    join: their first requests arrived at 100 ms and 90 ms. Clients 1 and 2 have 9 tokens and client 3 has 0, so client 3
    is the furthest behind and the knapsack takes it first. A joiner starts at the mean of the four, 18 / 4 = 4.5, and is
    worth less to the knapsack than client 3."""
    state = _state(cls, on)
    state.S = {0: 0.0, 1: 9.0, 2: 9.0, 3: 0.0}
    requests = [_request(0, 60), _request(1, 95), _request(2, 95), _request(3, 95), _request(LATER, 100), _request(EARLIER, 90)]
    state.skipped = {id(requests[0]): 100}
    return state, requests


# --- the checks. Each takes a class, so that a wrong rule can be put through the same check ----------------------------

def check_worked_order(cls):
    """Each additional place in the batch admits the next request of the order: overdue, 90 ms, 100 ms, client 3."""
    batches = []
    for places in (1, 2, 3, 4):
        state, requests = _worked_queue(cls)
        batches.append({r.client_id for r in _plan(state, requests, 110.0, places).selected})
    assert batches == [{OVERDUE}, {OVERDUE, EARLIER}, {OVERDUE, EARLIER, LATER}, {OVERDUE, EARLIER, LATER, 3}]


def check_planning_changes_nothing(cls):
    state, requests = _worked_queue(cls)
    before = copy.deepcopy({k: v for k, v in vars(state).items()})
    first, second = _plan(state, requests, 110.0, 3), _plan(state, requests, 110.0, 3)
    assert first == second and {r.client_id for r in first.selected} == {OVERDUE, EARLIER, LATER}
    assert first.first_ids == (EARLIER, LATER) and first.overdue_placed == 1
    assert vars(state) == before


def check_a_joiner_has_no_draft_and_the_round_does_not_enter_y(cls):
    """Client 4 joins. Its first round has depth 0 and one token, which counts in S and not in y. The next one, of 4 tokens,
    starts y at 4; with the first round in it y would be 0.95 x 1 + 0.05 x 4 = 1.15."""
    state = _state(cls, clients=5, join=(LATER,), depth_form=D3)
    depth, terms = state.choose_depth(LATER, 50.0, [0.9] * 4, 0.0, 0.0)
    assert depth == 0 and terms["lag_pre_trunc_depth"] == 0
    assert state.choose_depth(0, 50.0, [0.9] * 4, 0.0, 0.0)[0] == 4   # an active client in the same state of the server drafts
    request = _request(LATER, 60)
    assert _start(state, [request], 70.0).first_ids == (LATER,)
    state.on_receipt(LATER, 1, 80.0, 60.0, 5.0)
    assert state.S[LATER] == 1.0 and state.y == {}
    depth, terms = state.choose_depth(LATER, 80.0, [0.9] * 4, 0.0, 0.0)
    assert depth > 0 and terms["lag_y"] is None
    request = _request(LATER, 200, gamma=depth)
    assert _start(state, [request], 210.0).first_ids == ()          # it has a receipt now
    state.on_receipt(LATER, 4, 220.0, 200.0, 5.0)
    assert state.S[LATER] == 5.0 and state.y == {LATER: 4.0}


CHECKS = (check_worked_order, check_planning_changes_nothing, check_a_joiner_has_no_draft_and_the_round_does_not_enter_y)


@pytest.mark.parametrize("check", CHECKS)
def test_rule(check):
    check(LagRuleState)


def test_off_a_joiner_waits_for_the_knapsack_and_drafts():
    batches = []
    for places in (1, 2):
        state, requests = _worked_queue(LagRuleState, on=False)
        plan = _start(state, requests, 110.0, places)
        batches.append({r.client_id for r in plan.selected})
        assert plan.first_ids == ()
        assert not [key for key in {**state.startup_info(), **state.summary()} if "first_request" in key]
    assert batches == [{OVERDUE}, {OVERDUE, 3}]
    assert _state(on=False).choose_depth(LATER, 50.0, [0.9] * 4, 0.0, 0.0)[0] == 4


def check_order_only(cls):
    """The order of the worked queue, and the depth of the joiner without the option, 4. Its first round has a draft and gives
    3 tokens, so y starts at 3. The next one, of 5 tokens, gives 0.95 x 3 + 0.05 x 5 = 3.1."""
    batches = []
    for places in (1, 2, 3, 4):
        state, requests = _worked_queue(cls, on="order_only")
        batches.append({r.client_id for r in _plan(state, requests, 110.0, places).selected})
    assert batches == [{OVERDUE}, {OVERDUE, EARLIER}, {OVERDUE, EARLIER, LATER}, {OVERDUE, EARLIER, LATER, 3}]
    state = _state(cls, on="order_only", clients=5, join=(LATER,), depth_form=D3)
    depth, terms = state.choose_depth(LATER, 50.0, [0.9] * 4, 0.0, 0.0)
    assert depth == 4 and terms["lag_pre_trunc_depth"] == 4 and terms["lag_y"] is None
    assert _start(state, [_request(LATER, 60, gamma=4)], 70.0).first_ids == (LATER,)
    state.on_receipt(LATER, 3, 80.0, 60.0, 5.0)
    assert state.S[LATER] == 3.0 and state.y == {LATER: 3.0}
    assert state.choose_depth(LATER, 80.0, [0.9] * 4, 0.0, 0.0)[1]["lag_y"] == 3.0
    assert _start(state, [_request(LATER, 200, gamma=4)], 210.0).first_ids == ()          # it has a receipt now
    state.on_receipt(LATER, 5, 220.0, 200.0, 5.0)
    assert state.y[LATER] == pytest.approx(3.1, abs=1e-12)
    assert state.startup_info()["first_requests"] == "order_only"
    assert state.summary()["first_request_events"] == [[LATER, 70.0]]


def test_order_only():
    check_order_only(LagRuleState)


def test_order_only_a_first_request_uses_up_the_token_budget_with_its_draft():
    """8 positions in all. The first requests need 5 (90 ms) and 3 (100 ms), so both fit, and none is left for client 1."""
    state = _state(on="order_only")
    requests = [_request(EARLIER, 90, gamma=4), _request(LATER, 100, gamma=2), _request(1, 95)]
    for budget, placed in ((4, ()), (5, (EARLIER,)), (7, (EARLIER,)), (8, (EARLIER, LATER))):
        assert _plan(state, requests, 110.0, budget=budget).first_ids == placed
    assert [r.client_id for r in _plan(state, requests, 110.0, budget=8).selected] == [EARLIER, LATER]


def test_a_first_request_that_is_not_served_stays_one_until_its_receipt():
    """Two places: the overdue request and the arrival at 90 ms. The other first request goes before the knapsack in the next
    batch too, although its client is active by then."""
    state, requests = _worked_queue(LagRuleState)
    assert _start(state, requests, 110.0, places=2).first_ids == (EARLIER,)
    assert state.new_clients == {LATER, EARLIER} and state.active == set(range(6))
    state.on_receipt(OVERDUE, 1, 120.0, 60.0, 5.0)
    state.on_receipt(EARLIER, 1, 120.0, 90.0, 5.0)
    assert state.new_clients == {LATER}
    plan = _start(state, requests[1:5], 130.0, places=1)
    assert plan.first_ids == (LATER,) and [r.client_id for r in plan.selected] == [LATER]
    assert state.summary()["first_request_events"] == [[EARLIER, 110.0], [LATER, 130.0]]
    assert state.startup_info()["first_requests"] is True


def test_equal_arrivals_go_by_client_number_and_the_group_stops_at_the_first_that_does_not_fit():
    state = _state()
    requests = [_request(EARLIER, 90), _request(LATER, 90)]
    assert _plan(state, requests, 110.0, places=1).first_ids == (LATER,)
    # 4 positions in all: the first of the two needs 5, so neither is placed as a first request
    requests = [_request(EARLIER, 95), _request(LATER, 90, gamma=4)]
    assert _plan(state, requests, 110.0, budget=4).first_ids == ()


def test_first_requests_use_up_the_token_budget():
    """3 positions in all, for first requests of 1 position (90 ms) and 3 positions (100 ms). The first leaves 2, so the second
    waits: neither its group nor the knapsack may place it, or the batch would hold 4."""
    state = _state()
    requests = [_request(EARLIER, 90), _request(LATER, 100, gamma=2)]
    plan = _plan(state, requests, 110.0, budget=3)
    assert plan.first_ids == (EARLIER,) and [r.client_id for r in plan.selected] == [EARLIER]


def test_an_overdue_first_request_counts_as_overdue():
    state, requests = _worked_queue(LagRuleState)
    state.skipped = {id(requests[4]): 100}   # client 4, the later arrival
    plan = _plan(state, requests, 110.0, places=1)
    assert [r.client_id for r in plan.selected] == [LATER] and plan.overdue_placed == 1 and plan.first_ids == ()


def test_a_client_that_returns_after_a_stall_is_a_first_request_with_its_draft():
    """Client 3 drafted 2 tokens while it was active, and its request comes 20 s late. The repair removes it at 62,000 ms.
    At 81,000 ms it joins again at the mean of the others and its request, with the draft, is placed as a first request. This
    round has a draft, so it starts the new y at 3 tokens; the next, of 5 tokens, gives 0.95 x 3 + 0.05 x 5 = 3.1."""
    state = _state(clients=4, join=(), stall_repair=True, depth_form=D3)
    state.S = {0: 100.0, 1: 110.0, 2: 120.0, 3: 50.0}
    state.y = {c: 2.0 for c in range(4)}
    state.last_receipt_time = {0: 61500.0, 1: 61500.0, 2: 61500.0, 3: 60000.0}
    assert state.choose_depth(3, 60000.0, [0.5] * 4, 0.5, 0.0)[0] > 0
    others = [_request(c, 61600) for c in (0, 1, 2)]
    assert _start(state, others, 62000.0).stalled_ids == (3,)
    assert state.y == {0: 2.0, 1: 2.0, 2: 2.0} and state.new_clients == set()
    for c in (0, 1, 2):
        state.last_receipt_time[c] = 80900.0
    late = _request(3, 80500, gamma=2)
    others = [_request(c, 80950) for c in (0, 1, 2)]
    plan = _start(state, [late, *others], 81000.0, places=1)
    assert plan.admitted_ids == ((3, 110.0),) and plan.first_ids == (3,) and plan.selected == (late,)
    state.on_receipt(3, 3, 81100.0, 80500.0, 10.0)
    assert state.y[3] == 3.0 and state.new_clients == set() and state.S[3] == 113.0
    assert state.choose_depth(3, 81100.0, [0.5] * 4, 0.5, 0.0)[1]["lag_y"] == 3.0
    state.on_receipt(3, 5, 81500.0, 81200.0, 10.0)
    assert state.y[3] == pytest.approx(3.1, abs=1e-12)


def test_setting():
    for cfg in ({}, {"lag_rule_first_requests": False}):
        assert lag_rule_first_requests_setting(cfg, True) is False and lag_rule_first_requests_setting(cfg, False) is False
    assert lag_rule_first_requests_setting({"lag_rule_first_requests": True}, True) is True
    assert lag_rule_first_requests_setting({"lag_rule_first_requests": "order_only"}, True) == "order_only"
    for value in (True, "order_only"):
        with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
            lag_rule_first_requests_setting({"lag_rule_first_requests": value}, False)
    for value in ("true", 1, 0, None, [], "order", "Order_only", ["order_only"]):
        with pytest.raises(ValueError, match="must be true or false"):
            lag_rule_first_requests_setting({"lag_rule_first_requests": value}, True)


@pytest.mark.parametrize("value", [True, "order_only"])
@pytest.mark.parametrize("method", ["windowed_fairness", "deficit", "wisp"])
def test_another_method_stops_the_run_before_the_models_load(monkeypatch, tmp_path, method, value):
    program._Target.made = 0
    with pytest.raises(ValueError, match="lag_rule_first_requests"):
        program._simulator(monkeypatch, tmp_path, method, change=lambda cfg: cfg["controller"].update(lag_rule_first_requests=value))
    assert program._Target.made == 0


# --- the whole program -------------------------------------------------------------------------------------------------

def _run(monkeypatch, folder, on, form=None, join=False, event=None):
    def change(cfg):
        cfg["verification_batching"]["theta_f_fixed_ms"] = 4.0   # a price at which the depth is not at its limit
        if on:
            cfg["controller"]["lag_rule_first_requests"] = on
        if form is not None:
            cfg["controller"]["lag_rule_depth_form"] = {"reaction": form.reaction, "half_round": form.half_round}
        if join:   # client 0 is absent until 60 s
            cfg["simulation"]["membership_event"] = "join_0"
            cfg["experiment"]["measurement_seconds"] = 65.0
    return program._run(program._simulator(monkeypatch, folder, "lag_rule", event=event, repair=event is not None, change=change))


def _of(sim, client):
    return sorted((r for r in sim.records if r["client_id"] == client), key=lambda r: r["draft_start_ms"])


def test_without_a_joiner_every_batch_and_depth_is_that_of_the_run_without_the_option(monkeypatch, tmp_path):
    off, on = (_run(monkeypatch, tmp_path / str(x), x) for x in (False, True))
    (rows, report), (rows_on, report_on) = program._content(off), program._content(on)
    assert len(rows) > 500 and rows == rows_on
    assert report_on.pop("first_requests") is True and report_on.pop("first_request_events") == []
    assert report == report_on


def test_a_joiner_of_a_run(monkeypatch, tmp_path):
    off, on = (_run(monkeypatch, tmp_path / str(x), x, form=D3, join=True) for x in (False, True))
    first, second, third = _of(on, 0)[:3]
    assert first["draft_start_ms"] == 60000.0
    assert first["gamma"] == 0 and first["useful_tokens"] == 1 and _of(off, 0)[0]["gamma"] > 0
    assert first["lag_y"] is None and second["lag_y"] is None and third["lag_y"] == second["useful_tokens"]
    # served in the first batch that starts after its arrival
    starts = sorted({r["batch_start_ms"] for r in on.records})
    assert first["batch_start_ms"] == next(t for t in starts if t >= first["server_arrival_ms"])
    summary = json.loads((tmp_path / "True" / "run_artifacts" / "summary.json").read_text())["lag_rule"]
    assert summary["first_requests"] is True and summary["first_request_events"] == [[0, first["batch_start_ms"]]]
    before = [[r for r in program._content(sim)[0] if r["client_receive_ms"] < 60000.0] for sim in (off, on)]
    assert len(before[0]) > 500 and before[0] == before[1]


def test_a_joiner_of_a_run_with_order_only(monkeypatch, tmp_path):
    """It decides at 60 s in the same state as without the option, so it drafts as many tokens; then it is served first."""
    off, on = (_run(monkeypatch, tmp_path / str(x), x, form=D3, join=True) for x in (False, "order_only"))
    first, second = _of(on, 0)[:2]
    assert first["draft_start_ms"] == 60000.0 and first["gamma"] == _of(off, 0)[0]["gamma"] > 0
    assert first["lag_y"] is None and second["lag_y"] == first["useful_tokens"]
    starts = sorted({r["batch_start_ms"] for r in on.records})
    assert first["batch_start_ms"] == next(t for t in starts if t >= first["server_arrival_ms"])
    files = [json.loads((tmp_path / "order_only" / "run_artifacts" / name).read_text()) for name in ("run_config.json", "summary.json")]
    assert files[0]["lag_rule_startup"]["first_requests"] == files[1]["lag_rule"]["first_requests"] == "order_only"
    assert files[1]["lag_rule"]["first_request_events"] == [[0, first["batch_start_ms"]]]
    before = [[r for r in program._content(sim)[0] if r["client_receive_ms"] < 60000.0] for sim in (off, on)]
    assert len(before[0]) > 500 and before[0] == before[1]


def test_a_request_of_a_run_that_is_20_s_late_is_a_first_request(monkeypatch, tmp_path):
    sim = _run(monkeypatch, tmp_path, True, form=D3, event=program.LATE)
    late = program._delayed(sim)[0]
    assert [e[0] for e in sim._lag_rule.stall_removed_events] == [3]
    assert late["gamma"] > 0 and sim._lag_rule.first_request_events == [[3, late["batch_start_ms"]]]
    after = [r for r in _of(sim, 3) if r["draft_start_ms"] > late["draft_start_ms"]]
    assert after[0]["lag_y"] == late["useful_tokens"]
    assert after[1]["lag_y"] == pytest.approx(0.95 * late["useful_tokens"] + 0.05 * after[0]["useful_tokens"], abs=1e-12)


# --- wrong rules must fail the checks above ------------------------------------------------------------------------------

class _FirstBeforeOverdue(LagRuleState):
    def plan_batch(self, eligible, *args):
        plan = super().plan_batch(eligible, *args)
        if not plan.first_ids and not plan.admitted_ids:
            return plan
        kept, self.skipped = self.skipped, {}   # nothing is overdue before the first requests are placed
        try:
            return super().plan_batch(eligible, *args)
        finally:
            self.skipped = kept


class _JoinerDrafts(LagRuleState):
    def choose_depth(self, *args, **kwargs):
        kept, self.first_requests = self.first_requests, False
        try:
            return super().choose_depth(*args, **kwargs)
        finally:
            self.first_requests = kept


class _FirstRoundInY(LagRuleState):
    def on_receipt(self, *args, **kwargs):
        self._round_without_draft.clear()
        return super().on_receipt(*args, **kwargs)


class _NeverADraft(LagRuleState):
    """order_only read as true."""
    def __init__(self, *args, first_requests=False, **kwargs):
        super().__init__(*args, first_requests=bool(first_requests), **kwargs)


class _FirstRoundNeverInY(LagRuleState):
    def choose_depth(self, client_id, *args, **kwargs):
        if client_id not in self.active:
            self._round_without_draft.add(client_id)
        return super().choose_depth(client_id, *args, **kwargs)


class _NoOrder(LagRuleState):
    def __init__(self, *args, first_requests=False, **kwargs):
        super().__init__(*args, first_requests=first_requests is True, **kwargs)


class _PlanningServesTheJoiner(LagRuleState):
    """Planning takes the placed clients out of the set of new clients and admits them."""
    def plan_batch(self, *args):
        plan = super().plan_batch(*args)
        for c, lifted in plan.admitted_ids:
            self.S[c] = lifted
            self.active.add(c)
            self.present.add(c)
        return plan


@pytest.mark.parametrize("wrong, check", [
    (_FirstBeforeOverdue, check_worked_order),
    (_JoinerDrafts, check_a_joiner_has_no_draft_and_the_round_does_not_enter_y),
    (_FirstRoundInY, check_a_joiner_has_no_draft_and_the_round_does_not_enter_y),
    (_PlanningServesTheJoiner, check_planning_changes_nothing),
    (_NeverADraft, check_order_only),
    (_FirstRoundNeverInY, check_order_only),
    (_NoOrder, check_order_only),
])
def test_a_wrong_rule_fails(wrong, check):
    with pytest.raises(AssertionError):
        check(wrong)
