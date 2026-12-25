"""controller.lag_rule_shorten_to_fit: some drafts lose their last token, so that all waiting requests fit into the batch.

The rule acts on the finished batch. Of the waiting requests, the 32 with the largest weights are kept. As many drafts as
there are positions too many lose their last token, those with the smallest weight x (acceptance of all drafted tokens)
first. That batch is used if it gives at least as many expected tokens per ms of the price profile as the finished one.
It never acts if all requests fit, if one is overdue, or if more than 32 wait and one of them is a first request.
All expected batches are typed by hand.
"""

from __future__ import annotations

import copy
import json
import math
import random

import pytest
import test_stall_event as program  # the whole program with fixed models; it also puts stand-ins for missing packages

from edge_specsim.lag_rule import BetaFairRAState, LagRuleState, PriceProfile, lag_rule_shorten_to_fit_setting, shorten_to_fit
from edge_specsim.models import DraftResult, VerificationResult
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest

FANOUT, NATIVE = PriceProfile(45.45, 0.0, 1.786), PriceProfile(20.5, 3.86, 0.028)


def _request(client, acceptances, arrival=0.0):
    depth = len(acceptances)
    return VerificationRequest(
        client_id=client, arrival_time=float(arrival), gamma=depth, candidate_token_ids=[7] * depth, weight=1.0, deadline=None,
        expected_acceptance_rate=0.5, expected_acceptance_profile=list(acceptances), context_token_ids=[1],
        draft=DraftResult(client, [7] * depth, [], "", 0.0, 0, "delta_proposal"), remaining_tokens=50, future=None)


def _batch(waiting, present, budget, profile, most=32, overdue=False, first=False):
    """waiting: (client, weight, acceptances) in the order of the queue; present: the clients of the finished batch. Returns client ->
    draft tokens to verify, None if the finished batch stays."""
    requests = [_request(client, acceptances) for client, _, acceptances in waiting]
    before = copy.deepcopy(requests)
    got = shorten_to_fit(requests, [weight for _, weight, _ in waiting], [r for r in requests if r.client_id in present],
                         budget, most, profile, overdue=overdue, first=first)
    assert requests == before   # it only plans
    if got is None:
        return None
    assert [r.client_id for r, _ in got] == [r.client_id for r in requests if r.client_id in {q.client_id for q, _ in got}]   # queue order
    return {r.client_id: tokens for r, tokens in got}


# --- batches computed by hand --------------------------------------------------------------------------------------------

THREE = [(0, 3000.0, [0.95] * 4), (1, 2000.0, [0.95] * 4), (2, 1100.0, [0.5])]


def test_three_requests_of_which_two_fit():
    """12 positions wait and 11 fit. The values of the last tokens are 3000 x 0.8145 = 2444, 1629 and 550, so request 2 loses its
    token. Tokens: 1 + 0.95 + 0.9025 + 0.8574 + 0.8145 = 4.5244 each for 0 and 1, and 1 for request 2.
      fan-out: 9.0488 / (45.45 + 17.86) = 0.1429 before and 10.0488 / (45.45 + 19.646) = 0.1544 after: shortened
      native:  9.0488 / (20.5 + 7.72 + 0.28) = 0.3175 before and 10.0488 / (20.5 + 11.58 + 0.308) = 0.3103 after: not"""
    assert _batch(THREE, {0, 1}, 11, FANOUT) == {0: 4, 1: 4, 2: 0}
    assert _batch(THREE, {0, 1}, 11, NATIVE) is None
    assert _batch(THREE, {0, 1}, 11, FANOUT, overdue=True) is None


def test_all_requests_fit():
    assert _batch(THREE, {0, 1, 2}, 12, FANOUT) is None
    assert _batch(THREE, {0, 1, 2}, 100, FANOUT) is None


@pytest.mark.parametrize("profile", [FANOUT, NATIVE])
def test_equal_values_go_by_client_number(profile):
    """Clients 8 and 3 have the same value and one position is too many: 3 loses its token, whatever the order of the queue. Tokens
    3.439 at depth 3 and 2.71 at depth 2.
      fan-out: 3.439 / 52.594 = 0.0654 before, 6.149 / 57.952 = 0.1061 after
      native:  3.439 / 24.472 = 0.1405 before, 6.149 / 28.416 = 0.2164 after"""
    for order in ((8, 3), (3, 8)):
        assert _batch([(c, 500.0, [0.9] * 3) for c in order], {3}, 7, profile) == {3: 2, 8: 3}


def test_the_value_is_the_weight_times_the_acceptance_of_the_whole_draft():
    """1000 x 0.5^4 = 62.5 is less than 100 x 0.95^4 = 81.5, so the request with the larger weight loses its token.
    1.9375 / 54.38 = 0.0356 before, (1.875 + 4.5244) / 61.524 = 0.1040 after."""
    assert _batch([(0, 1000.0, [0.5] * 4), (1, 100.0, [0.95] * 4)], {0}, 9, FANOUT) == {0: 3, 1: 4}
    # each position has its own acceptance: 100 x 0.9 x 0.1 = 9 is less than 20 x 0.8 x 0.8 = 12.8
    assert _batch([(0, 100.0, [0.9, 0.1]), (1, 20.0, [0.8, 0.8])], {0}, 5, FANOUT) == {0: 1, 1: 2}


def test_a_draft_of_length_zero_has_no_token_to_lose():
    """Requests 1 and 2 have no draft and the smaller weights; only request 0 can lose a token, 1312 = 2000 x 0.6561.
      fan-out: 5.0951 / 56.166 = 0.0907 before, (3.439 + 2) / 56.166 = 0.0968 after: shortened
      native:  5.0951 / 28.388 = 0.1795 before, 5.439 / 32.248 = 0.1687 after: not"""
    waiting = [(0, 2000.0, [0.9] * 4), (1, 1100.0, []), (2, 50.0, [])]
    assert _batch(waiting, {0, 1}, 6, FANOUT) == {0: 3, 1: 0, 2: 0}
    assert _batch(waiting, {0, 1}, 6, NATIVE) is None
    assert _batch([(c, 50.0, []) for c in range(4)], {0, 1, 2}, 3, FANOUT) is None   # four requests, three positions


def test_they_do_not_fit_even_when_every_draft_loses_a_token():
    """Two drafts of 3: 6 positions without their last tokens. 5.42 / 56.166 = 0.0965 is more than 3.439 / 52.594 = 0.0654."""
    waiting = [(0, 60.0, [0.9] * 3), (1, 50.0, [0.9] * 3)]
    assert _batch(waiting, {0}, 5, FANOUT) is None
    assert _batch(waiting, {0}, 6, FANOUT) == {0: 2, 1: 2}


def test_more_than_32_requests():
    """34 requests of 4 positions; 32 of them have 128, so 28 lose a token: 28 x 3 + 4 x 4 = 100. The finished batch has 25 requests.
      fan-out: 85.975 / 224.05 = 0.3837 before, (28 x 2.71 + 4 x 3.439) / 224.05 = 89.636 / 224.05 = 0.4001 after: shortened
      native:  85.975 / 119.8 = 0.7177 before, 89.636 / 146.82 = 0.6105 after: not
    With equal weights the smaller client numbers are kept, and they lose their tokens first."""
    same = [(c, 500.0, [0.9] * 3) for c in reversed(range(34))]
    assert _batch(same, set(range(25)), 100, FANOUT) == {**dict.fromkeys(range(28), 2), **dict.fromkeys(range(28, 32), 3)}
    assert _batch(same, set(range(25)), 100, NATIVE) is None
    # the two last clients have the larger weight: they are kept with their whole drafts, and 30 and 31 stay behind
    larger = [(c, 1000.0 if c > 31 else 500.0, [0.9] * 3) for c in range(34)]
    assert _batch(larger, set(range(25)), 100, FANOUT) == {**dict.fromkeys(range(28), 2), 28: 3, 29: 3, 32: 3, 33: 3}
    # 33 requests: the 32 kept have 96 positions and fit whole, so there is nothing to shorten
    assert _batch([(c, 500.0, [0.9] * 2) for c in range(32)] + [(32, 50.0, [0.9] * 4)], set(range(32)), 100, FANOUT) is None


def test_a_first_request_with_more_than_32_waiting():
    waiting = [(c, 500.0, [0.9] * 3) for c in range(34)]
    assert _batch(waiting, set(range(25)), 100, FANOUT, first=True) is None
    # with 32 or fewer all of them are in the batch, the first request too
    assert _batch(THREE, {0, 1}, 11, FANOUT, first=True) == {0: 4, 1: 4, 2: 0}
    assert _batch(THREE, {0, 1}, 11, FANOUT, most=2, first=True) is None


def test_an_equal_number_of_tokens_per_ms_is_enough():
    """1 ms per position and every token accepted: 5 / 5 before and 6 / 6 after. With 0.001 ms per request, 5 / 5.001 is more than 6 / 6.002."""
    waiting = [(0, 2000.0, [1.0] * 4), (1, 50.0, [1.0])]
    assert _batch(waiting, {0}, 6, PriceProfile(0.0, 0.0, 1.0)) == {0: 4, 1: 0}
    assert _batch(waiting, {0}, 6, PriceProfile(0.0, 0.001, 1.0)) is None


def test_a_request_without_an_acceptance_for_each_token_is_an_error():
    request = _request(4, [0.9] * 3)
    request.expected_acceptance_profile = [0.9]
    with pytest.raises(ValueError, match="client 4 has 3 drafted tokens and 1 acceptances"):
        shorten_to_fit([request, _request(5, [0.9] * 3)], [50.0, 50.0], [request], 7, 32, FANOUT, overdue=False, first=False)


# --- the same through the batch rule of the program ----------------------------------------------------------------------

def _state(clients, S, profile=FANOUT, on=True, budget=11, bmax=32, join=(), **kwargs):
    state = LagRuleState(list(range(clients)), theta=2.15, gmax=4, budget=budget, bmax=bmax,
                         client_draft_profiles={c: (10.0, 25.0) for c in range(clients)}, join_at={c: 50.0 for c in join},
                         price_profile=profile, shorten_to_fit=on, **kwargs)
    state.S = {c: float(s) for c, s in S.items()}
    return state


def _plan(state, requests, now=100.0):
    return state.plan_batch(requests, now, state.budget, state.bmax, VerificationQueue()._select_knapsack)


def _drafts(arrival=100.0):
    return [_request(client, acceptances, arrival) for client, _, acceptances in THREE]


def _tokens(plan):
    return {r.client_id: r.gamma for r in plan.selected} if plan.verified_tokens is None else {
        r.client_id: tokens for r, tokens in zip(plan.selected, plan.verified_tokens, strict=True)}


def test_the_weights_are_those_of_the_batch_value():
    """Clients with 0, 2 and 6 tokens so far have the weights 50 + 500 x (6, 4, 0) = 3050, 2050 and 50. The finished batch is 0 and 1,
    and request 2 has the smallest value, 25. The tokens per ms are those of the three requests above."""
    S = {0: 0, 1: 2, 2: 6}
    plan = _plan(_state(3, S), _drafts())
    assert _tokens(plan) == {0: 4, 1: 4, 2: 0} and plan.verified_tokens == (4, 4, 0)
    for state in (_state(3, S, NATIVE), _state(3, S, on=False), _state(3, S, None, on=False)):
        plan = _plan(state, _drafts())
        assert _tokens(plan) == {0: 4, 1: 4} and plan.verified_tokens is None


def test_one_more_token_of_wait_changes_the_weights():
    """Clients 0 and 1 have 0 tokens, client 2 has 5. The mean rate is 5 tokens/s: 150 tokens of three clients in 10 s. Request 0
    waited 200 ms, which counts 1 token: weights 50 + 500 x (6, 5, 0) = 3050, 2550, 50. With drafts of 4 at 0.9 and G = 14
    client 2 loses its token. With G = 13 client 1 does too, and not client 0, as it would with equal weights."""
    for budget, want in ((14, {0: 4, 1: 4, 2: 3}), (13, {0: 4, 1: 3, 2: 3})):
        state = _state(3, {0: 0, 1: 0, 2: 5}, budget=budget)
        state.recent = [(15000.0, 0, 150.0)]
        requests = [_request(0, [0.9] * 4, 19800), _request(1, [0.9] * 4, 20000), _request(2, [0.9] * 4, 20000)]
        plan = _plan(state, requests, 20000.0)
        assert plan.mhat == 5.0 and _tokens(plan) == want


def test_an_overdue_request_keeps_the_finished_batch():
    """Three batches times ceil(3 clients / 2 full requests in 11 positions) = 6 is the limit of the program."""
    for skipped, want in ((5, {0: 4, 1: 4, 2: 0}), (6, {0: 4, 1: 4})):
        state, requests = _state(3, {0: 0, 1: 2, 2: 6}), _drafts()
        state.skipped = {id(requests[0]): skipped}
        plan = _plan(state, requests)
        assert plan.had_overdue is (skipped == 6) and _tokens(plan) == want


def test_a_client_that_joins():
    """Clients 0 and 1 have 0 and 2 tokens; client 2 joins at their mean, 1. The weights are 1050, 50 and 550. The first request goes
    into the finished batch, then client 0. Client 1 has the smallest value, 50 x 0.8145 = 41, against 275 and 855.
    6.0244 / 57.952 = 0.1040 before, (4.5244 + 3.7099 + 1.5) / 65.096 = 0.1495 after."""
    for first in (True, "order_only"):
        state = _state(3, {0: 0, 1: 2}, join=(2,), first_requests=first)
        plan = _plan(state, _drafts())
        assert plan.first_ids == (2,) and [c for c, _ in plan.admitted_ids] == [2]
        assert _tokens(plan) == {0: 4, 1: 3, 2: 1}
        # room for two requests and 6 positions: three wait, one of them a first request. It takes 2 positions, and no other fits
        plan = _plan(_state(3, {0: 0, 1: 2}, join=(2,), first_requests=first, bmax=2, budget=6), _drafts())
        assert _tokens(plan) == {2: 1} and plan.verified_tokens is None
    # without the order of first requests there is none to protect: 0 and 2 have the largest weights, and 2 loses its token
    assert _tokens(_plan(_state(3, {0: 0, 1: 2}, join=(2,), bmax=2, budget=6), _drafts())) == {0: 4, 2: 0}


def test_planning_twice_changes_nothing_and_the_commit_counts_once():
    state, requests = _state(3, {0: 0, 1: 2, 2: 6}), _drafts()
    before, drafts = copy.deepcopy(vars(state)), copy.deepcopy(requests)
    first, second = _plan(state, requests), _plan(state, requests)
    assert first == second and vars(state) == before and requests == drafts
    done = state.commit_batch(second, requests, second.selected)
    assert done["dropped"] == {0: 0, 1: 0, 2: 1} and state.skipped == {}
    assert (state.shortened_batches, state.dropped_tokens) == (1, 1)
    assert {k: state.summary()[k] for k in ("shorten_to_fit", "shortened_batches", "dropped_tokens")} == {
        "shorten_to_fit": True, "shortened_batches": 1, "dropped_tokens": 1}
    off = _state(3, {0: 0, 1: 2, 2: 6}, on=False)
    done = off.commit_batch(_plan(off, requests), requests, requests[:2])
    assert done["dropped"] is None and not {"shorten_to_fit", "shortened_batches", "dropped_tokens"} & set(off.summary())
    assert off.skipped == {id(requests[2]): 1}


def test_the_state_needs_a_profile_and_only_the_lag_rule_has_it():
    with pytest.raises(ValueError, match="shorten_to_fit needs a price_profile"):
        _state(3, {0: 0}, None)
    with pytest.raises(TypeError):
        BetaFairRAState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (1.0, 1.0)}, shorten_to_fit=True)


# --- the shortened request -----------------------------------------------------------------------------------------------

def test_a_shortened_request_is_an_ordinary_shorter_one():
    request = _request(3, [0.9, 0.8, 0.7])
    request.candidate_token_ids = [11, 12, 13]
    own = request.draft = DraftResult(3, [11, 12, 13], ["a", "b", "c"], "text", 5.0, 1, "full_vocab_logprobs")
    request.verify_only(2)
    assert (request.gamma, request.verifier_token_cost, request.candidate_token_ids) == (2, 3, [11, 12])
    assert request.expected_acceptance_profile == [0.9, 0.8] and request.expected_useful_tokens == pytest.approx(2.62, abs=1e-12)
    assert (request.draft.token_ids, request.draft.draft_logprobs) == ([11, 12], ["a", "b"])
    assert own.token_ids == [11, 12, 13]   # what the client drafted stays as it was
    request.verify_only(2)
    assert request.gamma == 2
    for wrong in (3, -1):
        with pytest.raises(ValueError, match="cannot verify"):
            request.verify_only(wrong)


# --- the setting ---------------------------------------------------------------------------------------------------------

PROFILE = {"fixed_ms": 40.0, "per_request_ms": 0.0, "per_position_ms": 2.0}


def test_setting():
    on = {"lag_rule_shorten_to_fit": True}
    assert lag_rule_shorten_to_fit_setting({}, False, None, "point") is False
    assert lag_rule_shorten_to_fit_setting({"lag_rule_shorten_to_fit": False}, False, None, "ucb") is False
    assert lag_rule_shorten_to_fit_setting(on, True, FANOUT, "point") is True
    for value in ("true", 1, None, [True]):
        with pytest.raises(ValueError, match="lag_rule_shorten_to_fit must be true or false"):
            lag_rule_shorten_to_fit_setting({"lag_rule_shorten_to_fit": value}, True, FANOUT, "point")
    for given, message in (((False, FANOUT, "point"), "requires controller.lag_rule: true"),
                           ((True, None, "point"), "requires controller.lag_rule_price_profile"),
                           ((True, FANOUT, "ucb"), "requires verification_batching.value_acceptance: point")):
        with pytest.raises(ValueError, match=message):
            lag_rule_shorten_to_fit_setting(on, *given)


@pytest.mark.parametrize("method", ["windowed_fairness", "deficit", "wisp"])
def test_another_method_stops_the_run_before_the_models_load(monkeypatch, tmp_path, method):
    made = program._Target.made
    with pytest.raises(ValueError, match="lag_rule_shorten_to_fit: true requires controller.lag_rule: true"):
        program._simulator(monkeypatch, tmp_path, method, change=lambda cfg: cfg["controller"].update(lag_rule_shorten_to_fit=True))
    assert program._Target.made == made


# --- whole runs ----------------------------------------------------------------------------------------------------------

COLUMNS = {"lag_shorten_acted", "lag_shorten_dropped", "lag_shorten_own_dropped"}


def _tight(cfg):
    """Room for two drafts of four tokens, so that the budget is often full."""
    cfg["verification_batching"].update(max_batch_size=8, verify_token_budget=12)


def _run(monkeypatch, folder, on, change=_tight):
    def settings(cfg):
        cfg["controller"].update(lag_rule_price_profile=dict(PROFILE), **({} if on is None else {"lag_rule_shorten_to_fit": on}))
        change(cfg)
    return program._run(program._simulator(monkeypatch, folder, "lag_rule", change=settings))


def _batches(sim):
    found = {}
    for row in sim.records:
        found.setdefault(row["verification_batch_id"], []).append(row)
    return {number: rows for number, rows in found.items() if len(rows) == rows[0]["verification_batch_size"]}


def test_a_run_with_the_rule(monkeypatch, tmp_path, capsys):
    sim = _run(monkeypatch, tmp_path, True)
    assert " shorten_to_fit=True" in capsys.readouterr().out
    acted = 0
    for rows in _batches(sim).values():
        row = rows[0]
        assert len({(r["lag_shorten_acted"], r["lag_shorten_dropped"]) for r in rows}) == 1
        assert row["lag_shorten_dropped"] == sum(r["lag_shorten_own_dropped"] for r in rows)
        assert row["lag_shorten_acted"] is (row["lag_shorten_dropped"] > 0)
        assert row["verification_batch_token_cost"] == sum(r["gamma"] - r["lag_shorten_own_dropped"] + 1 for r in rows) <= 12
        assert row["verification_batch_service_ms"] == pytest.approx(40.0 + 2.0 * row["verification_batch_token_cost"], abs=1e-9)
        if row["lag_shorten_acted"]:   # the shortened batch leaves nobody behind
            assert len(rows) == row["verification_batch_eligible"] and row["lag_guard_fired"] is False
            acted += 1
    assert acted > 30
    report = json.loads((tmp_path / "run_artifacts" / "summary.json").read_text())["lag_rule"]
    assert report["shortened_batches"] >= acted and report["dropped_tokens"] >= report["shortened_batches"]
    startup = json.loads((tmp_path / "run_artifacts" / "run_config.json").read_text())["lag_rule_startup"]
    assert startup["shorten_to_fit"] is True

    # the acceptance counts of a client hold the verified tokens only, and what it drafted and sent stays the whole draft
    for client in range(program.CLIENTS):
        judged = ends = failed = drafted = 0
        for r in sorted((r for r in sim.records if r["client_id"] == client), key=lambda r: r["draft_start_ms"]):
            verified = r["gamma"] - r["lag_shorten_own_dropped"]
            judged += min(verified, r["accepted_length"] + 1)
            ends += 0 < verified <= r["accepted_length"] + 1   # the program counts a round whose last token was judged
            failed += r["accepted_length"] < verified
            drafted += r["gamma"]
            assert r["accepted_length"] <= verified and r["lag_shorten_own_dropped"] in (0, 1)
            assert r["acceptance_right_censored"] is (verified > 0 and r["accepted_length"] == verified)
            assert (r["alpha_observed_tokens"], r["alpha_censored_rounds"], r["alpha_failure_events"]) == (judged, ends, failed)
        assert sim._clients_by_id[client].drafted_tokens == drafted


def test_without_the_setting_no_round_and_no_file_names_it(monkeypatch, tmp_path):
    absent, off = _run(monkeypatch, tmp_path / "absent", None), _run(monkeypatch, tmp_path / "off", False)
    assert program._content(absent) == program._content(off)
    assert not COLUMNS & set(absent.records[0])
    for name in ("run_config.json", "summary.json"):
        assert "shorten" not in (tmp_path / "absent" / "run_artifacts" / name).read_text()


def test_with_a_budget_that_is_never_full_the_run_is_the_same(monkeypatch, tmp_path):
    def wide(cfg):
        cfg["verification_batching"]["verify_token_budget"] = 100
    on, off = (_run(monkeypatch, tmp_path / str(value), value, wide) for value in (True, None))
    rows = [{k: v for k, v in row.items() if k not in COLUMNS} for row in program._content(on)[0]]
    assert rows == program._content(off)[0] and {r["lag_shorten_dropped"] for r in on.records} == {0}


class _Greedy(program._Target):
    """The next token is a function of the text so far. A draft is accepted up to its first token that is another one."""

    @staticmethod
    def next_token(text):
        return random.Random(repr(text)).randrange(100, 200)

    @classmethod
    def verify_batch_sync(cls, payload):
        batch_ms = 40.0 + 2.0 * sum(len(draft.token_ids) + 1 for _, draft, _ in payload)
        results = []
        for context, draft, _remaining in payload:
            text, judged = list(context), []
            for token in draft.token_ids:
                judged.append(float(token == cls.next_token(text)))
                if not judged[-1]:
                    break
                text.append(token)
            accepted = int(sum(judged))
            results.append(VerificationResult(
                accepted_length=accepted, committed_token_ids=[*draft.token_ids[:accepted], cls.next_token(text)], committed_text="",
                target_latency_ms=batch_ms / len(payload), acceptance_probabilities=judged))
        return results


class _Drafter(program._Worker):
    """Right in three of four tokens."""

    @staticmethod
    def cache_stats():
        return {"cached_clients": 0, "cached_tokens": 0}

    async def generate(self, request):
        text = list(request.context_token_ids)
        for _ in range(request.gamma):
            token = _Greedy.next_token(text)
            text.append(token if token % 4 else 0)
        return DraftResult(request.client_id, text[len(request.context_token_ids):], [], "", 0.0, self.worker_id, "delta_proposal")


def test_the_output_is_that_of_the_target_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(program, "_Target", _Greedy)
    sim = program._simulator(monkeypatch, tmp_path, "lag_rule", worker=_Drafter, change=lambda cfg: (_tight(cfg), cfg["controller"].update(
        lag_rule_price_profile=dict(PROFILE), lag_rule_shorten_to_fit=True)))
    sim.detailed_log = True
    program._run(sim)
    assert sum(r["lag_shorten_own_dropped"] for r in sim.records) > 30
    checked = 0
    for row in sim.records:
        text = list(row["context_token_ids"])
        for token in row["committed_token_ids"]:
            assert token == _Greedy.next_token(text)
            text.append(token)
            checked += 1
        assert len(row["proposed_token_ids"]) == row["gamma"]   # the log keeps the whole draft
    assert checked > 1000


# --- against a second, plain form of the rule ----------------------------------------------------------------------------

def _plain(waiting, present, budget, most, profile):
    """The rule read off its description, slowly: no request is moved, every shorter batch is a list of (weight, client, depth)."""
    if sum(1 + len(a) for _, _, a in waiting) <= budget:
        return None
    ranked = sorted(waiting, key=lambda w: w[0])
    ranked.sort(key=lambda w: w[1], reverse=True)   # stable: equal weights stay in the order of the clients
    kept = {client: list(a) for client, _, a in ranked[:most]}
    weight = {client: w for client, w, _ in waiting}
    whole = {client: a for client, _, a in waiting}
    lost = set()
    while sum(1 + len(a) for a in kept.values()) > budget:
        able = [(weight[c] * math.prod(a), c) for c, a in kept.items() if a and c not in lost]
        if not able:
            return None
        lost.add(min(able)[1])
        kept[min(able)[1]].pop()
    if not lost:
        return None

    def rate(batch):
        tokens = math.fsum(math.prod(a[:d]) for a in batch for d in range(len(a) + 1))
        return tokens / (profile.fixed_ms + profile.per_request_ms * len(batch) + profile.per_position_ms * sum(1 + len(a) for a in batch))
    if rate(list(kept.values())) < rate([whole[c] for c in present]):
        return None
    return {c: len(a) for c, a in kept.items()}


@pytest.mark.parametrize("profile", [FANOUT, NATIVE])
def test_random_queues(profile):
    draw, acted, left = random.Random(5), 0, 0
    for _ in range(4000):
        most = draw.choice((3, 6, 32))
        waiting = [(c, draw.choice((50.0, 550.0, draw.uniform(50.0, 5000.0))), [draw.choice((0.5, 0.9, draw.random())) for _ in range(draw.randrange(5))])
                   for c in draw.sample(range(200), draw.randint(1, most + 4))]
        budget = draw.randint(5, 100 if most == 32 else 24)
        present, room = set(), budget
        for client, _, a in waiting:
            if len(present) < most and len(a) < room:
                present.add(client)
                room -= 1 + len(a)
        want = _plain(waiting, present, budget, most, profile)
        assert _batch(waiting, present, budget, profile, most) == want
        acted += want is not None
        left += want is not None and len(waiting) > most
    assert acted > 300 and left > 10
