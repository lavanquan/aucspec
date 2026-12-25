"""controller.lag_rule_price_profile: the cost of depth is multiplied by how much slower the verifier is than its profile.

    ratio    = max(0, mean batch time - fixed) / mean(per_request x requests + per_position x positions)
    score(g) = weight x (tokens expected at depth g) - ratio x (Q theta (g+1) + N (theta (g+1))^2 / 2)

Both means are over all batches so far in which no question starts; the ratio is 1 before the first such batch. Q stays priced
at the told theta = 2.15 ms. The verifier-time test reads ratio x theta as its price. All expected values are typed by hand.
"""

from __future__ import annotations

import json
import math

import pytest
import test_stall_event as program  # the whole program with fixed models; it also puts stand-ins for missing packages

from edge_specsim import lag_rule
from edge_specsim.lag_rule import BetaFairRAState, DepthForm, LagRuleState, PriceProfile, lag_rule_price_profile_setting, score_depth

FANOUT, NATIVE = PriceProfile(45.72, 0.0, 1.701), PriceProfile(20.5, 3.86, 0.028)
D3 = DepthForm(0.3, True)
UP = [0.8] * 4     # tokens per round 1, 1.8, 2.44, 2.952, 3.3616 at depth 0 to 4
HALF = [0.5] * 4   # tokens per round 1, 1.5, 1.75, 1.875, 1.9375
RATIOS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)


def _state(clients=20, profile=FANOUT, cls=LagRuleState, **kwargs):
    return cls(range(clients), theta=2.15, gmax=4, budget=100, bmax=32,
               client_draft_profiles={c: (10.0, 25.0) for c in range(clients)}, price_profile=profile, **kwargs)


def _batch(state, number, k, positions, ms, new=0, start=1000.0):
    state.on_batch_end(number, k, positions, start, start + ms, new_questions=new)
    return state.price_ratio


# --- the checks. Each takes a class, so that a wrong rule can be put through the same check ----------------------------

def check_depths_at_a_given_ratio(cls):
    """Weight 1100. One more draft token is worth 880, 704, 563.2, 450.6 for g = 1 to 4. At ratio 1 it costs
      q_s = 43, 20 clients:     92.45 + 46.225 (2g+1)  = 231.1, 323.6, 416.0, 508.5
      q_s = 68.8, 48 clients:  147.92 + 110.94 (2g+1)  = 480.7, 702.6, 924.5, 1146.4
    and at ratio r, r times that. For example 1.5 x 416.0 = 624 > 563.2 gives depth 2, and 2 x 480.7 = 961 > 880 depth 0."""
    for clients, q_s, want in ((20, 43.0, [4, 3, 2, 2, 1, 1]), (48, 68.8, [4, 2, 1, 0, 0, 0])):
        got = []
        for ratio in RATIOS:
            state = _state(clients, cls=cls)
            state.price_ratio = ratio
            depth, terms = state.choose_depth(0, 1000.0, UP, 0.25, q_s)
            assert terms["lag_z"] == 0.0 and terms["lag_price_ratio"] == ratio
            got.append(depth)
            state.S[0] = 100.0   # a client that leads: the depth of a level client is its second candidate
            terms = state.choose_depth(0, 1000.0, UP, 0.25, q_s)[1]
            assert terms["lag_z"] < 0.0 and terms["lag_g0"] == depth
        assert got == want


def check_ratio_of_four_batches(cls):
    """(180 - 45.72) / (1.701 x 32) = 134.28 / 54.432 = 2.466931. The second quiet batch makes the means 240 ms and 48
    positions: (240 - 45.72) / (1.701 x 48) = 194.28 / 81.648 = 2.379483. A batch with question starts changes nothing, and
    neither does the end of a batch that was counted."""
    state = _state(cls=cls)
    assert (state.price_ratio, state.quiet_batches) == (1.0, 0)
    assert _batch(state, 1, 32, 32, 180.0) == pytest.approx(2.466931, abs=5e-7)
    assert _batch(state, 2, 32, 64, 500.0, new=2) == pytest.approx(2.466931, abs=5e-7) and state.quiet_batches == 1
    assert _batch(state, 3, 32, 64, 300.0) == pytest.approx(2.379483, abs=5e-7) and state.quiet_batches == 2
    assert _batch(state, 3, 32, 64, 300.0) == pytest.approx(2.379483, abs=5e-7) and state.quiet_batches == 2
    # the same number with other values: a second count would show in the ratio also where the means stay
    assert _batch(state, 1, 32, 32, 900.0) == pytest.approx(2.379483, abs=5e-7)
    assert (state.quiet_ms, state.quiet_work) == (480.0, pytest.approx(163.296, abs=1e-9))


def check_a_question_start_before_the_first_quiet_batch(cls):
    """The ratio stays 1, and the running means of the verifier-time test take the batch as before."""
    state = _state(cls=cls)
    assert _batch(state, 1, 32, 64, 900.0, new=1) == 1.0
    assert (state.quiet_batches, state.quiet_ms, state.quiet_work) == (0, 0.0, 0.0)
    assert (state.tbar, state.pbar, state.kbar) == (900.0, 64.0, 32.0)


def check_the_share_of_a_request(cls):
    """10 requests with 40 positions in 100 ms: (100 - 20.5) / (3.86 x 10 + 0.028 x 40) = 79.5 / 39.72 = 2.001511."""
    assert _batch(_state(profile=NATIVE, cls=cls), 1, 10, 40, 100.0) == pytest.approx(2.001511, abs=5e-7)


def check_a_batch_below_the_fixed_part(cls):
    """40 ms is less than 45.72 ms: the ratio is 0 and not negative, depth costs nothing and is at its limit."""
    state = _state(cls=cls)
    assert _batch(state, 1, 32, 32, 40.0) == 0.0
    assert state.choose_depth(0, 1100.0, UP, 0.25, 43.0)[0] == 4


def check_the_price_of_the_verifier_time_test(cls):
    """One batch of 10 requests and 40 positions in 100 ms, a profile of 1.25 ms per position: ratio 100 / 50 = 2. Client 0
    leads two clients by 4 tokens, so its weight is 0 and g1 = 0. At z = 0 a token more is worth 550, 275, 137.5, 68.75 and
    costs 4.6225 (2g+1) = 13.9, 23.1, 32.4, 41.6 at ratio 1 and twice that, 27.7, 46.2, 64.7, 83.2, at ratio 2. So g0 is 4
    without a profile and 3 with it. The test takes the depth up to g0 with the least time per token of
    u(0) = (e + p) / 50 and u(g) = (e + p (g+1)) / (60 + 25 g), with e = max(0, 100 - 40 p) / 10:
      told p = 2.15, e = 1.4:   0.0710, 0.0671, 0.0714, 0.0741, 0.0759    gives depth 1
      now  p = 4.30, e = 0:     0.0860, 0.1012, 0.1173, 0.1274    gives depth 0
    With 2.5 / 0.9 = 2.778 ms per position the ratio is 0.9 and g0 is 4. This case tells the ratio from its square:
      0.9 x 2.15 = 1.935, e = 2.26:         0.0839, 0.0721, 0.0733, 0.0741, 0.0746    gives depth 1
      0.9 x 0.9 x 2.15 = 1.7415, e = 3.034: 0.0955, 0.0767, 0.0751, 0.0741, 0.0734    would give depth 4"""
    for profile, ratio, g0, want in ((None, None, 4, 1), (PriceProfile(0.0, 0.0, 1.25), 2.0, 3, 0),
                                     (PriceProfile(0.0, 0.0, 2.5 / 0.9), 0.9, 4, 1)):
        state = _state(2, profile=profile, cls=cls)
        _batch(state, 1, 10, 40, 100.0)
        state.S, state.n_i[0] = {0: 104.0, 1: 96.0}, 50.0
        depth, terms = state.choose_depth(0, 1100.0, HALF, 0.25, 0.0)
        assert (terms["lag_g1"], terms["lag_g0"], terms["lag_hold_evaluated"]) == (0, g0, True)
        assert depth == want and terms.get("lag_price_ratio") == (ratio and pytest.approx(ratio, abs=1e-12))


def check_with_the_depth_form(cls):
    """Client 0 leads by 4 tokens, y = 4, d = 0.8. The forms give the weights 0, 300, 800 and 916.7, as without a profile. A
    token more costs 10.75 + 4.6225 (2g+1) = 24.62, 33.86, 43.11, 52.35 at ratio 1 and 73.9, 101.6, 129.3, 157.1 at 3, and is
    worth weight x 0.5^g. Depths at ratio 1: 0, 2, 3, 4. At ratio 3: 300 pays 150 but not 75; 800 pays 400, 200, not 100;
    916.7 pays 458, 229, not 114.6."""
    forms = (DepthForm("damped", False), DepthForm("damped", True), D3, DepthForm("round", True))
    for ratio, want in ((1.0, [0, 2, 3, 4]), (3.0, [0, 1, 2, 2])):
        got = []
        for form, z in zip(forms, (-1600.0, -800.0, -300.0, -550 / 3)):
            state = _state(2, cls=cls, depth_form=form, hold_back_mode="always")
            state.on_receipt(0, 4, 1000.0, 900.0, 10.0)
            state.S, state.price_ratio = {0: 104.0, 1: 96.0}, ratio
            depth, terms = state.choose_depth(0, 1000.0, HALF, 0.25, 5.0)
            assert terms["lag_z"] == pytest.approx(z, abs=1e-9)
            got.append(depth)
        assert got == want


def check_a_second_case_of_the_verifier_time_test(cls):
    """One batch of 32 requests and 32 positions in 180 ms: ratio 2.466931. Client 0 leads, g1 = 0. Only a first draft token can
    be accepted, so g0 = 1. The next request comes after n = 150 ms, a draft takes 20 ms and 60 ms per token.
      told p = 2.15, e = (180 - 68.8) / 32 = 3.475:      u = 5.625 / 150 = 0.0375 and 7.775 / 230 = 0.0338     gives depth 1
      now p = 5.3039, e = (180 - 169.725) / 32 = 0.3211: u = 5.625 / 150 = 0.0375 and 10.929 / 230 = 0.0475    gives depth 0"""
    for profile, want in ((None, 1), (FANOUT, 0)):
        state = _state(2, profile=profile, cls=cls)
        _batch(state, 1, 32, 32, 180.0)
        state.S, state.n_i[0], state.client_draft_profiles[0] = {0: 104.0, 1: 96.0}, 150.0, (20.0, 60.0)
        depth, terms = state.choose_depth(0, 1100.0, [0.8, 0.0, 0.0, 0.0], 0.25, 0.0)
        assert (terms["lag_g1"], terms["lag_g0"], terms["lag_hold_evaluated"], depth) == (0, 1, True, want)


CHECKS = (check_depths_at_a_given_ratio, check_ratio_of_four_batches, check_a_question_start_before_the_first_quiet_batch,
          check_the_share_of_a_request, check_a_batch_below_the_fixed_part, check_the_price_of_the_verifier_time_test,
          check_a_second_case_of_the_verifier_time_test, check_with_the_depth_form)


@pytest.mark.parametrize("check", CHECKS)
def test_rule(check):
    check(LagRuleState)


def test_the_score_at_a_ratio():
    """Weight 1100, q_s = 43, 20 clients, ratio 2. Depth 1: 1100 x 1.8 - 2 (43 x 4.3 + 10 x 4.3^2) = 1980 - 739.6 = 1240.4,
    and depth 2: 1100 x 2.44 - 2 (43 x 6.45 + 10 x 6.45^2) = 2684 - 1386.75 = 1297.25, the best. An empty list of depths and
    a list with depth 0 only: 1100 - 2 (43 x 2.15 + 10 x 2.15^2) = 1100 - 277.35 = 822.65."""
    assert score_depth(UP, 4, 0.0, 43.0, 2.15, 20, cost_ratio=2.0) == (2, pytest.approx(1297.25, abs=1e-9))
    assert score_depth(UP, 4, 0.0, 43.0, 2.15, 20, gamma_choices=[1], cost_ratio=2.0) == (1, pytest.approx(1240.4, abs=1e-9))
    for choices in ([], [0]):
        assert score_depth(UP, 4, 0.0, 43.0, 2.15, 20, gamma_choices=choices, cost_ratio=2.0) == (0, pytest.approx(822.65, abs=1e-9))


def test_first_requests_have_no_draft_and_their_batch_is_not_counted():
    """Client 1 joins. Its first round has depth 0 also at a ratio at which every other client is at its limit. Its request
    starts a question, so the batch that takes it leaves the ratio at 0. After the receipt it drafts as the others."""
    state = _state(2, join_at={1: 50.0}, depth_form=D3, first_requests=True)
    assert _batch(state, 1, 1, 1, 40.0) == 0.0
    depth, terms = state.choose_depth(1, 1100.0, UP, 0.25, 43.0)
    assert depth == 0 and terms["lag_price_ratio"] == 0.0 and state.choose_depth(0, 1100.0, UP, 0.25, 43.0)[0] == 4
    request = type("Request", (), dict(client_id=1, arrival_time=1150.0, verifier_token_cost=1, expected_useful_tokens=1.0))()
    plan = state.plan_batch([request], 1200.0, 100, 32, None)
    state.commit_batch(plan, [request], plan.selected)
    assert plan.first_ids == (1,) and _batch(state, 2, 1, 1, 700.0, new=1) == 0.0
    state.on_receipt(1, 1, 2000.0, 1150.0, 10.0)
    assert state.choose_depth(1, 2000.0, UP, 0.25, 43.0)[0] == 4


# --- the report --------------------------------------------------------------------------------------------------------

def test_the_profile_the_ratio_and_the_count_are_reported():
    state = _state()
    want = {"fixed_ms": 45.72, "per_request_ms": 0.0, "per_position_ms": 1.701}
    assert (state.startup_info()["price_profile"], state.startup_info()["price_ratio"], state.startup_info()["quiet_batches"]) == (want, 1.0, 0)
    _batch(state, 1, 32, 32, 180.0)
    summary = state.summary()
    assert summary["price_profile"] == want and summary["quiet_batches"] == 1
    assert summary["price_ratio"] == pytest.approx(2.466931, abs=5e-7)
    json.dumps(summary)


def test_without_the_setting_nothing_new_is_reported_or_counted():
    state = _state(profile=None)
    _batch(state, 1, 32, 32, 180.0)
    assert (state.price_ratio, state.quiet_batches, state.quiet_ms, state.quiet_work) == (1.0, 0, 0.0, 0.0)
    assert not {"price_profile", "price_ratio", "quiet_batches"} & set(state.summary())
    assert "lag_price_ratio" not in state.choose_depth(0, 1100.0, UP, 0.25, 43.0)[1]


def test_windowed_fairness_does_not_take_a_profile():
    with pytest.raises(TypeError):
        BetaFairRAState([0], theta=2.15, gmax=4, budget=100, bmax=32, client_draft_profiles={0: (10.0, 25.0)}, price_profile=FANOUT)


# --- values that stop the run at the start -------------------------------------------------------------------------------

def _raw(fixed=45.72, request=0.0, position=1.701):
    return {"fixed_ms": fixed, "per_request_ms": request, "per_position_ms": position}


VALID = {"wait_for_all_drafts": True, "service_time_model": "batch_wall"}


def test_setting():
    for batching in (VALID, {}, None):
        assert lag_rule_price_profile_setting({}, True, batching) is None and lag_rule_price_profile_setting({}, False, batching) is None
    for raw, want in ((_raw(), FANOUT), (_raw(20.5, 3.86, 0.028), NATIVE), (_raw(0, 0, 2), PriceProfile(0.0, 0.0, 2.0))):
        assert lag_rule_price_profile_setting({"lag_rule_price_profile": raw}, True, VALID) == want
    with pytest.raises(ValueError, match="requires controller.lag_rule: true"):
        lag_rule_price_profile_setting({"lag_rule_price_profile": _raw()}, False, VALID)


def test_drafts_beside_a_batch_are_refused(monkeypatch, tmp_path):
    """Their time would be read as a price of positions. The key is false, or absent."""
    for batching in ({**VALID, "wait_for_all_drafts": False}, {"service_time_model": "batch_wall"}, {}, None):
        with pytest.raises(ValueError, match="lag_rule_price_profile requires verification_batching.wait_for_all_drafts: true"):
            lag_rule_price_profile_setting({"lag_rule_price_profile": _raw()}, True, batching)
    _refused_before_the_models_load(monkeypatch, tmp_path, "lag_rule", _raw(), wait_for_all_drafts=False)


def test_a_batch_time_divided_by_the_batch_size_is_refused(monkeypatch, tmp_path):
    """per_request_average is also the model of a run that does not name one."""
    for batching in ({**VALID, "service_time_model": "per_request_average"}, {"wait_for_all_drafts": True}):
        with pytest.raises(ValueError, match="lag_rule_price_profile requires verification_batching.service_time_model: batch_wall"):
            lag_rule_price_profile_setting({"lag_rule_price_profile": _raw()}, True, batching)
    _refused_before_the_models_load(monkeypatch, tmp_path, "lag_rule", _raw(), service_time_model="per_request_average")


@pytest.mark.parametrize("raw", [
    None, True, 1.701, "fanout", [45.72, 0.0, 1.701], {}, {"per_position_ms": 1.701}, {"fixed_ms": 45.72, "per_position_ms": 1.701},
    {**_raw(), "per_new_ms": 15.0}, _raw(position=0), _raw(position=0.0), _raw(position=-1.701), _raw(fixed=-1.0), _raw(request=-0.1),
    *(_raw(**{field: value}) for field in ("fixed", "request", "position")
      for value in (None, True, "1.0", [1.0], float("nan"), float("inf"))),
])
def test_a_wrong_value_is_refused(raw):
    with pytest.raises(ValueError, match="lag_rule_price_profile"):
        lag_rule_price_profile_setting({"lag_rule_price_profile": raw}, True, VALID)


def _refused_before_the_models_load(monkeypatch, folder, method, raw, **batching):
    def change(cfg):
        cfg["controller"].update(lag_rule_price_profile=raw)
        cfg["verification_batching"].update(batching)
    program._Target.made = 0
    with pytest.raises(ValueError, match="lag_rule_price_profile"):
        program._simulator(monkeypatch, folder, method, change=change)
    assert program._Target.made == 0


@pytest.mark.parametrize("method, raw", [
    ("lag_rule", _raw(position=0.0)), ("lag_rule", {**_raw(), "more": 1.0}), ("windowed_fairness", _raw()), ("deficit", _raw()),
    ("wisp", _raw())])
def test_a_wrong_setting_stops_the_run_before_the_models_load(monkeypatch, tmp_path, method, raw):
    _refused_before_the_models_load(monkeypatch, tmp_path, method, raw)


# --- the whole program -------------------------------------------------------------------------------------------------

@pytest.fixture
def slow_starts(monkeypatch):
    """The verifier of the program tests, 40 ms + 2 ms per position, with 500 ms more for each question that starts."""
    plain = program._Target.verify_batch_sync

    def verify(payload):
        results, more = plain(payload), 500.0 * sum(len(context) == 3 for context, _, _ in payload)
        for result in results:
            result.target_latency_ms += more / len(payload)
        return results
    monkeypatch.setattr(program._Target, "verify_batch_sync", staticmethod(verify))


def _whole_run(monkeypatch, folder, raw, form=None, join=False):
    def change(cfg):
        cfg["verification_batching"]["theta_f_fixed_ms"] = 3.0
        if raw is not None:
            cfg["controller"]["lag_rule_price_profile"] = raw
        if form is not None:
            cfg["controller"].update(lag_rule_depth_form={"reaction": form.reaction, "half_round": form.half_round},
                                     lag_rule_first_requests=True)
        if join:   # client 0 is absent until 60 s
            cfg["simulation"]["membership_event"] = "join_0"
            cfg["experiment"]["measurement_seconds"] = 65.0
    return program._run(program._simulator(monkeypatch, folder, "lag_rule", change=change))


def _batches(rows):
    """number: (end, time, requests, positions, question starts), read from the rows of the requests in the batch."""
    out = {}
    for r in rows:
        end, ms, k, positions, new = out.get(r["verification_batch_id"], (r["lag_batch_complete_time_ms"], r["verification_batch_service_ms"], 0, 0, 0))
        out[r["verification_batch_id"]] = (end, ms, k + 1, positions + r["gamma"] + 1, new + (r["round_id"] == 0))
    return out


@pytest.mark.parametrize("form, join", [(None, False), (D3, False), (D3, True)])
def test_every_decision_of_a_run_reads_the_ratio_of_the_batches_up_to_its_own_last_one(monkeypatch, tmp_path, slow_starts, form, join):
    """The ratio is worked out again from the rows. The profile is wrong on purpose (10 ms, 1 ms per request, 1.5 ms per
    position), so that the ratio changes from batch to batch.

    With wait_for_all_drafts, a client chooses its depth before the batch after its own last one is verified. So it reads
    the batches up to its own last one, as the running means of the verifier-time test do, and never one that ends later
    than the choice. A client that joins reads the batches that began before it."""
    sim = _whole_run(monkeypatch, tmp_path, _raw(10.0, 1.0, 1.5), form, join)
    batches, seen, own = _batches(sim.records), set(), {}
    for row in sorted(sim.records, key=lambda r: r["lag_decision_time_ms"]):
        now, last = row["lag_decision_time_ms"], own.get(row["client_id"])
        if last is not None:
            assert batches[last][0] <= now
            quiet = [b for number, b in batches.items() if number <= last and not b[4]]
        else:
            assert now == (60000.0 if join and row["client_id"] == 0 else 0.0)
            quiet = [b for b in batches.values() if b[0] - b[1] < now and not b[4]]
        own[row["client_id"]] = row["verification_batch_id"]
        want = 1.0
        if quiet:
            work = math.fsum(1.0 * b[2] + 1.5 * b[3] for b in quiet) / len(quiet)
            want = (math.fsum(b[1] for b in quiet) / len(quiet) - 10.0) / work
        assert row["lag_price_ratio"] == pytest.approx(want, rel=1e-9)
        seen.add(row["lag_price_ratio"])
    starts = sum(b[4] > 0 for b in batches.values())
    assert len(seen) > 50 and 1.0 in seen and 0 < starts < len(batches) / 2
    for name, key in (("summary.json", "lag_rule"), ("run_config.json", "lag_rule_startup")):
        report = json.loads((tmp_path / "run_artifacts" / name).read_text())[key]
        assert report["price_profile"] == _raw(10.0, 1.0, 1.5) and report["quiet_batches"] == len(batches) - starts
        assert report["price_ratio"] == sim._lag_rule.price_ratio
    if join:
        assert [c for c, _ in sim._lag_rule.first_request_events] == [0]
        first = min((r for r in sim.records if r["client_id"] == 0), key=lambda r: r["draft_start_ms"])
        assert first["gamma"] == 0 and first["round_id"] == 0 and first["lag_price_ratio"] > 1.0


def test_a_verifier_twice_as_slow_as_its_profile_has_the_ratio_two(monkeypatch, tmp_path, slow_starts):
    """40 ms + 2 ms per position against a profile of 40 ms + 1 ms: 2 after the first quiet batch, whatever the batches are.
    The depth falls, since each position costs twice the told price."""
    sim = _whole_run(monkeypatch, tmp_path / "on", _raw(40.0, 0.0, 1.0))
    ratios = [r["lag_price_ratio"] for r in sorted(sim.records, key=lambda r: r["lag_decision_time_ms"])]
    first = next(i for i, x in enumerate(ratios) if x != 1.0)
    assert 0 < first < 100 and ratios[first:] == [pytest.approx(2.0, abs=1e-9)] * (len(ratios) - first)
    off = _whole_run(monkeypatch, tmp_path / "off", None)
    depth, depth_off = (sum(r["gamma"] for r in s.records) / len(s.records) for s in (sim, off))
    assert depth < depth_off - 0.2


def test_a_right_profile_leaves_the_run_as_it_is(monkeypatch, tmp_path, slow_starts):
    """The ratio is 1 to the last digits, so every round is that of the run without the setting."""
    on, off = _whole_run(monkeypatch, tmp_path / "on", _raw(40.0, 0.0, 2.0)), _whole_run(monkeypatch, tmp_path / "off", None)
    (rows, report), (rows_off, report_off) = program._content(on), program._content(off)
    assert all(r.pop("lag_price_ratio") == pytest.approx(1.0, abs=1e-9) for r in rows)
    assert rows == rows_off and {k: report[k] for k in report_off} == report_off
    assert set(report) - set(report_off) == {"price_profile", "price_ratio", "quiet_batches"}


@pytest.mark.parametrize("settings, more", [
    ({}, ""),
    ({"lag_rule_price_profile": _raw()}, " price_profile=45.72,0.0,1.701 price_ratio=1.0 quiet_batches=0"),
    ({"lag_rule_depth_form": {"reaction": 0.3, "half_round": True}}, " depth_form_reaction=0.3 depth_form_half_round=True"),
    ({"lag_rule_first_requests": True}, " first_requests=True"),
    ({"lag_rule_first_requests": "order_only"}, " first_requests=order_only"),
    ({"lag_rule_first_requests": False}, ""),
    ({"lag_rule_depth_form": {"reaction": "round", "half_round": False}, "lag_rule_first_requests": True, "lag_rule_price_profile": _raw()},
     " depth_form_reaction=round depth_form_half_round=False first_requests=True price_profile=45.72,0.0,1.701 price_ratio=1.0 quiet_batches=0"),
])
def test_the_start_line_names_the_options_that_are_on(monkeypatch, tmp_path, capsys, settings, more):
    program._simulator(monkeypatch, tmp_path, "lag_rule", change=lambda cfg: cfg["controller"].update(settings))
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("lag_rule enabled=true")]
    assert len(lines) == 1 and lines[0].partition(" n_i_timing_mode=")[2] == "virtual_clock_r4" + more


@pytest.mark.parametrize("method", program.METHODS)
def test_the_speed_factors_have_a_line_for_every_method(monkeypatch, tmp_path, capsys, method):
    for factors in ([2.0, 0.5], None):
        program._simulator(monkeypatch, tmp_path, method,
                           change=lambda cfg: factors and cfg["clients"].update(draft_speed_factors=factors))
        lines = [x for x in capsys.readouterr().out.splitlines() if "draft_speed_factors" in x]
        assert lines == (["draft_speed_factors=2.0,0.5"] if factors else [])


# --- wrong rules must fail the checks above ------------------------------------------------------------------------------

class _CountsQuestionStarts(LagRuleState):
    def on_batch_end(self, *args, new_questions=0):
        return super().on_batch_end(*args, new_questions=0)


class _LeavesTheFixedPartIn(LagRuleState):
    def __init__(self, *args, price_profile=None, **kwargs):
        if price_profile is not None:
            price_profile = PriceProfile(0.0, price_profile.per_request_ms, price_profile.per_position_ms)
        super().__init__(*args, price_profile=price_profile, **kwargs)


class _CountsABatchTwice(LagRuleState):
    def on_batch_end(self, *args, **kwargs):
        self._seen_batch_ids.clear()
        return super().on_batch_end(*args, **kwargs)


class _WithAnotherScore(LagRuleState):
    """choose_depth with `score` in place of score_depth."""
    score = staticmethod(score_depth)

    def choose_depth(self, *args, **kwargs):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(lag_rule, "score_depth", self.score)
            return super().choose_depth(*args, **kwargs)


class _MultipliesTheWeight(_WithAnotherScore):
    @staticmethod
    def score(up, gmax, z, *args, cost_ratio=1.0, **kwargs):
        return score_depth(up, gmax, cost_ratio * (1100.0 + z) - 1100.0, *args, **kwargs)


class _ScalesTheQueueToo(_WithAnotherScore):
    @staticmethod
    def score(up, gmax, z, q_s, *args, cost_ratio=1.0, **kwargs):
        return score_depth(up, gmax, z, cost_ratio * q_s, *args, cost_ratio=cost_ratio, **kwargs)


class _SquaresThePrice(_WithAnotherScore):
    @staticmethod
    def score(up, gmax, z, q_s, theta, *args, cost_ratio=1.0, **kwargs):
        return score_depth(up, gmax, z, q_s, cost_ratio * theta, *args, **kwargs)


class _TestsWithTheToldPrice(LagRuleState):
    def choose_depth(self, *args, **kwargs):
        plain = lag_rule.hold_switch_choose
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(lag_rule, "hold_switch_choose", lambda *a: plain(*a[:6], self.theta, *a[7:]))
            return super().choose_depth(*args, **kwargs)


@pytest.mark.parametrize("wrong, check", [
    (_CountsQuestionStarts, check_ratio_of_four_batches),
    (_CountsQuestionStarts, check_a_question_start_before_the_first_quiet_batch),
    (_LeavesTheFixedPartIn, check_ratio_of_four_batches), (_LeavesTheFixedPartIn, check_the_share_of_a_request),
    (_CountsABatchTwice, check_ratio_of_four_batches),
    (_MultipliesTheWeight, check_depths_at_a_given_ratio), (_MultipliesTheWeight, check_with_the_depth_form),
    (_ScalesTheQueueToo, check_depths_at_a_given_ratio), (_SquaresThePrice, check_depths_at_a_given_ratio),
    (_TestsWithTheToldPrice, check_the_price_of_the_verifier_time_test),
    (_TestsWithTheToldPrice, check_a_second_case_of_the_verifier_time_test),
])
def test_a_wrong_rule_fails(wrong, check):
    with pytest.raises(AssertionError):
        check(wrong)
