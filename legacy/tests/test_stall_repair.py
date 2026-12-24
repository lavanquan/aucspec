"""controller.stall_repair: a client whose request does not reach the server for 2 s leaves the active set.

At a batch start a client leaves if the server holds no request of it that has arrived and 2,000 ms have passed since
its last receipt. It joins again when its next request arrives. All expected values are typed by hand.

Four clients with the received tokens S = 100, 110, 120, 50. Their mean is 95, so client 3 is short of 95 - 50 = 45.
Without client 3 the mean of the others is 110. The shortfall of each other client therefore grows by 15 = 45 / (4 - 1).
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import types

import pytest

if importlib.util.find_spec("torch") is None and "edge_specsim.target_client" not in sys.modules:
    _stub = types.ModuleType("edge_specsim.target_client")
    _stub.VLLMCandidateVerifier = object
    sys.modules["edge_specsim.target_client"] = _stub

from edge_specsim.lag_rule import (  # noqa: E402
    BetaFairRAState,
    LagRuleState,
    stall_repair_setting,
)
from edge_specsim.models import DraftResult  # noqa: E402
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest  # noqa: E402

TOKENS = {0: 100.0, 1: 110.0, 2: 120.0, 3: 50.0}
STATES = (LagRuleState, BetaFairRAState)


def _state(cls=LagRuleState, repair=True, join_at=None, **kwargs):
    """Every client had its last receipt at 60,000 ms, and clients 0 to 2 again at 61,500 ms. All draft now."""
    if repair is not None:
        kwargs["stall_repair"] = repair
    state = cls(client_ids=[0, 1, 2, 3], theta=2.15, gmax=4, budget=100, bmax=32,
                client_draft_profiles={c: (10.0, 25.0) for c in range(4)}, join_at=join_at, **kwargs)
    state.S = {c: s for c, s in TOKENS.items() if c in state.active}
    for c in state.active:
        state.last_receipt_time[c] = 60000.0 if c == 3 else 61500.0
    return state


def _request(client, arrival, gamma=2):
    return VerificationRequest(
        client_id=client, arrival_time=float(arrival), gamma=gamma, candidate_token_ids=[7] * gamma, weight=1.0,
        deadline=None, expected_acceptance_rate=0.5, expected_acceptance_profile=[0.5] * gamma,
        context_token_ids=[1], draft=DraftResult(client, [7] * gamma, [], "", 0.0, 0), remaining_tokens=50, future=None)


def _knapsack():
    return VerificationQueue()._select_knapsack


def _start(state, now, requests, budget=100):
    """One batch start with the requests that have arrived: plan and commit."""
    plan = state.plan_batch(requests, now, budget, 32, _knapsack())
    state.commit_batch(plan, requests, plan.selected)
    return plan


def _shortfalls(state):
    mean = state.mean_S()
    return {c: mean - state.S[c] for c in sorted(state.active)}


# --- the checks. Each takes a class, so that a wrong rule can be put through the same check ---------------------------

def check_leaves_at_two_seconds(cls):
    others = [_request(c, 61600) for c in (0, 1, 2)]
    early = _state(cls)
    assert _shortfalls(early) == {0: -5.0, 1: -15.0, 2: -25.0, 3: 45.0}
    assert _start(early, 61999.9, others).expired_ids == ()
    assert early.active == {0, 1, 2, 3} and _shortfalls(early) == {0: -5.0, 1: -15.0, 2: -25.0, 3: 45.0}

    state = _state(cls)
    assert _start(state, 62000.0, others).expired_ids == (3,)
    assert state.active == {0, 1, 2} and state.present == {0, 1, 2} and 3 not in state.S
    assert _shortfalls(state) == {0: 10.0, 1: 0.0, 2: -10.0}   # each 15 more
    assert state.expired_events == [[3, 62000.0]]
    assert state.stall_removed_events == [[3, 62000.0, 60000.0]]


def check_stays_while_its_request_waits(cls):
    state = _state(cls)
    requests = [_request(3, 60100)]
    for c in (0, 1, 2):
        state.last_receipt_time[c] = 69500.0
    assert _start(state, 70000.0, requests).expired_ids == ()
    assert state.active == {0, 1, 2, 3} and state.S[3] == 50.0
    assert state.stall_removed_events == []


def check_a_request_that_arrives_later_does_not_count(cls):
    """The queue object holds the request of client 3 from the start, with an arrival at 80,000 ms."""
    state = _state(cls)
    queue = VerificationQueue()
    queue.lag_rule = state
    state.whole_queue = queue

    def start(now):
        queue.wisp_server_free_ms = now
        window = max(0.0, now - queue.waiting[0].arrival_time)
        chosen = queue.pop_batch("capacity_knapsack", 32, window, 100, 0.0)
        (plan, eligible), queue._lag_rule_last_plan = queue._lag_rule_last_plan, None
        assert plan.now == now
        state.commit_batch(plan, eligible, chosen)
        return sorted(r.client_id for r in chosen)

    queue.push(_request(3, 80000))
    for c in (0, 1, 2):
        queue.push(_request(c, 61600))
    assert start(62000.0) == [0, 1, 2]
    assert state.active == {0, 1, 2} and state.stall_removed_events == [[3, 62000.0, 60000.0]]
    for c in (0, 1, 2):
        state.on_receipt(c, 0, 79900.0, 61600.0, 10.0)
        queue.push(_request(c, 79950))

    # the first batch start at or after 80,000 ms: it joins at the mean of the others, (100 + 110 + 120) / 3
    assert start(80000.0) == [0, 1, 2, 3]
    assert state.active == {0, 1, 2, 3} and state.S[3] == 110.0
    for c in (0, 1, 2, 3):
        state.on_receipt(c, 0, 80400.0, 80000.0, 10.0)
        queue.push(_request(c, 80450 if c != 3 else 80900))
    # the following batch start: 100 ms after its receipt, its next request is still on the way
    assert start(80500.0) == [0, 1, 2]
    assert state.active == {0, 1, 2, 3} and state.S[3] == 110.0
    assert len(state.stall_removed_events) == 1


def check_planning_changes_nothing(cls):
    state = _state(cls)
    others = [_request(c, 61600) for c in (0, 1, 2)]
    before = copy.deepcopy(vars(state))
    first = state.plan_batch(others, 62000.0, 100, 32, _knapsack())
    second = state.plan_batch(others, 62000.0, 100, 32, _knapsack())
    assert first.expired_ids == second.expired_ids == (3,)
    assert first.stalled_ids == second.stalled_ids == (3,)
    assert first.selected == second.selected and first.admitted_ids == second.admitted_ids == ()
    assert vars(state) == before
    assert state.active == {0, 1, 2, 3} and state.S == TOKENS


CHECKS = (check_leaves_at_two_seconds, check_stays_while_its_request_waits,
          check_a_request_that_arrives_later_does_not_count, check_planning_changes_nothing)


@pytest.mark.parametrize("cls", STATES)
@pytest.mark.parametrize("check", CHECKS)
def test_rule(check, cls):
    check(cls)


@pytest.mark.parametrize("cls", STATES)
def test_a_rejoined_client_whose_request_still_waits_stays(cls):
    state = _state(cls)
    _start(state, 62000.0, [_request(c, 61600) for c in (0, 1, 2)])
    for c in (0, 1, 2):
        state.last_receipt_time[c] = 79900.0
    late = _request(3, 80000, gamma=4)
    small = [_request(c, 79950, gamma=0) for c in (0, 1, 2)]
    first = _start(state, 80000.0, [late, *small], budget=3)   # no room for its five positions
    assert first.admitted_ids == ((3, 110.0),) and late not in first.selected
    second = _start(state, 80500.0, [late], budget=3)
    assert second.expired_ids == () and state.active == {0, 1, 2, 3} and state.S[3] == 110.0


@pytest.mark.parametrize("cls", STATES)
def test_a_joiner_without_a_receipt_stays_while_its_first_request_waits(cls):
    state = _state(cls, join_at={3: 150000.0})
    for c in (0, 1, 2):
        state.last_receipt_time[c] = 153900.0
    first_request = _request(3, 150100, gamma=4)
    small = [_request(c, 150050, gamma=0) for c in (0, 1, 2)]
    first = _start(state, 150200.0, [first_request, *small], budget=3)
    assert first.admitted_ids == ((3, 110.0),) and first_request not in first.selected
    second = _start(state, 152300.0, [first_request], budget=3)
    third = _start(state, 154400.0, [first_request], budget=3)
    assert first.expired_ids == second.expired_ids == third.expired_ids == ()
    assert state.active == {0, 1, 2, 3} and state.last_receipt_time[3] == 0.0


def test_windowed_fairness_no_longer_counts_the_rate_of_the_stalled_client():
    """Clients 0 to 2 have 200 tokens in the window of 10 s: 20 tokens/s, inverse 0.05. Client 3 has none and counts with
    the lowest rate of 1, inverse 1. The mean falls from (3 x 0.05 + 1) / 4 = 0.2875 to 0.05."""
    differences = []
    for now in (61999.9, 62000.0):
        state = _state(BetaFairRAState)
        state.recent = [(61000.0, c, 200.0) for c in (0, 1, 2)]
        _start(state, now, [_request(c, 61600) for c in (0, 1, 2)])
        differences.append(state.choose_depth(0, 62100.0, [0.5] * 4, 0.5, 0.0)[1]["lag_L_i"])
    assert differences == [pytest.approx(0.05 - 0.2875, abs=1e-12), pytest.approx(0.0, abs=1e-12)]


def test_the_surplus_cap_acts_once_after_the_client_has_left():
    """With client 3 the mean is 95 and a cap of 20 would cut client 2 from 120 to 115. Without it the mean is 110 and
    no client is above 130."""
    state = _state(LagRuleState, surplus_cap=20.0)
    _start(state, 62000.0, [_request(c, 61600) for c in (0, 1, 2)])
    assert state.S == {0: 100.0, 1: 110.0, 2: 120.0}
    assert state.surplus_cap_clamp_count == 0


@pytest.mark.parametrize("cls", STATES)
def test_an_idle_client_leaves_once_and_is_not_counted_as_stalled(cls):
    state = _state(cls)
    state.in_flight[3], state.idle_since[3] = False, 60000.0
    plan = _start(state, 62000.0, [_request(c, 61600) for c in (0, 1, 2)])
    assert plan.expired_ids == (3,) and plan.stalled_ids == ()
    assert state.expired_events == [[3, 62000.0]] and state.stall_removed_events == []


@pytest.mark.parametrize("cls", STATES)
def test_the_choice_of_a_depth_removes_no_stalled_client(cls):
    state = _state(cls)
    state.choose_depth(0, 90000.0, [0.5] * 4, 0.5, 0.0)
    assert state.active == {0, 1, 2, 3}


# --- off by default ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls", STATES)
@pytest.mark.parametrize("repair", [None, False])
def test_off_a_stalled_client_stays_and_nothing_new_is_reported(cls, repair):
    state = _state(cls, repair=repair)
    assert _start(state, 90000.0, [_request(c, 61600) for c in (0, 1, 2)]).expired_ids == ()
    assert state.active == {0, 1, 2, 3} and state.S == TOKENS
    assert not [key for key in {**state.startup_info(), **state.summary()} if "stall" in key]


@pytest.mark.parametrize("cls", STATES)
def test_on_the_run_reports_the_option_and_every_removal(cls):
    state = _state(cls)
    _start(state, 62000.0, [_request(c, 61600) for c in (0, 1, 2)])
    assert state.startup_info()["stall_repair"] is True
    assert state.summary()["stall_removed_events"] == [[3, 62000.0, 60000.0]]


def test_setting():
    waits = {"wait_for_all_drafts": True}
    assert stall_repair_setting({}, {}) is False
    assert stall_repair_setting({"stall_repair": False}, {}) is False
    for rule in ({"lag_rule": True}, {"beta_fair_ra": True, "beta_fair_join_warmup_ms": 3000.0}):
        assert stall_repair_setting({"stall_repair": True, **rule}, waits) is True
        with pytest.raises(ValueError, match="wait_for_all_drafts"):
            stall_repair_setting({"stall_repair": True, **rule}, {})
    for joining in ({}, {"beta_fair_join_warmup_ms": 0}, {"beta_fair_join_warmup_ms": 0.0}):
        with pytest.raises(ValueError, match="beta_fair_join_warmup_ms"):
            stall_repair_setting({"stall_repair": True, "beta_fair_ra": True, **joining}, waits)
        # without the repair, and for the lag rule, the joining rule does not matter
        assert stall_repair_setting({"stall_repair": False, "beta_fair_ra": True, **joining}, waits) is False
        assert stall_repair_setting({"stall_repair": True, "lag_rule": True, **joining}, waits) is True
    with pytest.raises(ValueError, match="lag_rule or"):
        stall_repair_setting({"stall_repair": True}, waits)
    for value in ("true", 1, 2000.0, None, "away"):
        with pytest.raises(ValueError, match="must be true or false"):
            stall_repair_setting({"stall_repair": value, "lag_rule": True}, waits)


# --- wrong rules must fail the checks above ---------------------------------------------------------------------------

def _counts_time_while_the_request_waits(base):
    class Wrong(base):
        def _find_stalled(self, eligible, now, expired):
            return super()._find_stalled((), now, expired)
    return Wrong


def _looks_at_the_whole_queue(base):
    class Wrong(base):
        def _find_stalled(self, eligible, now, expired):
            queue = getattr(self, "whole_queue", None)
            return super()._find_stalled(eligible if queue is None else queue.waiting, now, expired)
    return Wrong


def _planning_removes_the_client(base):
    class Wrong(base):
        def plan_batch(self, eligible, now, budget, bmax, knapsack_fn):
            plan = super().plan_batch(eligible, now, budget, bmax, knapsack_fn)
            for c in plan.expired_ids:
                self.active.discard(c)
            return plan
    return Wrong


@pytest.mark.parametrize("cls", STATES)
@pytest.mark.parametrize("wrong, check", [
    (_counts_time_while_the_request_waits, check_stays_while_its_request_waits),
    (_looks_at_the_whole_queue, check_a_request_that_arrives_later_does_not_count),
    (_planning_removes_the_client, check_planning_changes_nothing),
])
def test_a_wrong_rule_fails(wrong, check, cls):
    with pytest.raises(AssertionError):
        check(wrong(cls))
