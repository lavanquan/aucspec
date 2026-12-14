"""CPU tests of scheduler="wisp": the deadline of a round, the decision time, the
order, the stop of the batch, the rule for late requests, the settings and the
decision log. The whole simulator runs with a fake draft and a fake verifier;
the GPU stack is stubbed as in test_native_tail_and_full_catalog.py."""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from test_native_tail_and_full_catalog import _simulator_config, isolated_modules, sim  # noqa: F401 (fixtures)

FANOUT = {"wisp_service_ms": 257, "wisp_batch_time_ms": [42.0, 0.0, 2.15], "wisp_stop": True}
NATIVE = {"wisp_service_ms": 148, "wisp_batch_time_ms": [20.0, 3.86, 0.03], "wisp_stop": True}


# --- the rule on one queue -----------------------------------------------------

@pytest.fixture
def vq(sim):  # noqa: F811
    from edge_specsim import verification_queue

    return verification_queue


def _request(vq, client_id, deadline, arrival=0.0, gamma=4, acceptance=0.8):
    return vq.VerificationRequest(
        client_id=client_id, arrival_time=arrival, gamma=gamma, candidate_token_ids=[7] * gamma, weight=1.0,
        deadline=deadline, expected_acceptance_rate=acceptance, expected_acceptance_profile=[],
        context_token_ids=[1], draft=None, remaining_tokens=96, future=None)


def _pop(vq, requests, keys=FANOUT, free_ms=0.0, window_ms=0.0, budget=100, limit=32, **changes):
    """(served client ids in order, decision rows) of one pop of a fresh queue."""
    batching = {"scheduler": "wisp", "dispatch_mode": "continuous", **keys, **changes}
    queue = vq.VerificationQueue(wisp=vq.WispSettings.from_config(batching))
    queue.extend(requests)
    queue.wisp_server_free_ms = free_ms
    batch = queue.pop_batch("wisp", limit, window_ms, budget, 0.0)
    assert [r.client_id for r in batch] == [row["client_id"] for row in queue.wisp_last_selection]
    assert len(batch) + len(queue.waiting) == len(requests)
    return [r.client_id for r in batch], queue.wisp_last_selection


def test_deadline_by_hand(sim):  # noqa: F811
    # 0.8 x 4 = 3.2 tokens at 5 tokens/s are 640 ms; half of the round trip is 20 ms
    assert sim.wisp_round_deadline_ms(1000.0, 0.8 * 4, 5.0, 40.0) == pytest.approx(1620.0, abs=1e-9)
    with pytest.raises(ValueError, match="min_interactivity_tps"):
        sim.wisp_round_deadline_ms(1000.0, 3.2, 0.0, 40.0)


def test_expected_tokens(vq):
    assert vq.wisp_expected_tokens(0.8, 4) == pytest.approx(3.2)
    assert vq.wisp_expected_tokens(1.7, 4) == 4.0 and vq.wisp_expected_tokens(-0.1, 4) == 0.0
    assert vq.wisp_expected_tokens(0.8, 0) == 1.0


def test_decision_time_ignores_requests_still_on_their_way(vq):
    requests = [_request(vq, i, 1000.0, arrival) for i, arrival in enumerate((50.0, 90.0, 400.0))]
    served, rows = _pop(vq, requests, free_ms=100.0, window_ms=50.0)
    assert served == [0, 1]
    assert {row["decision_ms"] for row in rows} == {100.0} and {row["eligible"] for row in rows} == {2}
    served, rows = _pop(vq, requests, free_ms=10.0, window_ms=0.0)  # idle verifier: the first arrival
    assert served == [0] and rows[0]["decision_ms"] == 50.0


def test_urgent_by_deadline_then_the_rest_by_tokens_per_position(vq):
    # fan-out: a request is urgent from 257 ms before its deadline on, the limit included
    requests = [_request(vq, 0, 900.0, acceptance=0.5), _request(vq, 1, 257.0), _request(vq, 2, 200.0),
                _request(vq, 3, 257.1, acceptance=0.9), _request(vq, 4, 950.0, acceptance=0.8)]
    served, rows = _pop(vq, requests, wisp_stop=False)
    assert served == [2, 1, 3, 4, 0]
    assert [row["group"] for row in rows] == ["urgent", "urgent", "rest", "rest", "rest"]


def test_ties_go_to_the_earlier_arrival(vq):
    urgent = [_request(vq, 0, 200.0, 2.0), _request(vq, 1, 200.0, 1.0)]
    rest = [_request(vq, 2, 900.0, 2.0), _request(vq, 3, 950.0, 1.0)]
    assert _pop(vq, urgent + rest, free_ms=5.0, window_ms=4.0, wisp_stop=False)[0] == [1, 0, 3, 2]
    # equal value per position (0.4): the request with more expected tokens (2.0 against 0.8) comes first
    density = [_request(vq, 0, 900.0, 0.0, gamma=1, acceptance=0.8), _request(vq, 1, 900.0, 0.0, gamma=4, acceptance=0.5)]
    assert _pop(vq, density, wisp_stop=False)[0] == [1, 0]


def test_stop_at_the_earliest_deadline_by_hand(vq):
    # five positions each: T(1, 5) = 52.75, T(2, 10) = 63.5, T(3, 15) = 74.25 ms
    requests = [_request(vq, i, deadline) for i, deadline in enumerate((70.0, 200.0, 300.0))]
    served, rows = _pop(vq, requests)
    assert served == [0, 1]
    for row in rows:
        assert row["stop_reason"] == "deadline" and row["late"] is False
        assert row["estimate_ms"] == pytest.approx(63.5) and row["batch_positions"] == 10
    assert _pop(vq, requests, wisp_stop=False)[0] == [0, 1, 2]
    # the new request counts too: alone it would be in time, in the batch of three it would not
    requests = [_request(vq, 0, 500.0, acceptance=0.9), _request(vq, 1, 500.0, acceptance=0.8),
                _request(vq, 2, 260.0, acceptance=0.1)]
    served, rows = _pop(vq, requests, free_ms=0.0, wisp_service_ms=100, wisp_batch_time_ms=[200.0, 25.0, 0.0])
    assert served == [0, 1] and rows[0]["stop_reason"] == "deadline"


def test_a_late_request_is_served_and_does_not_bind_the_batch(vq):
    requests = [_request(vq, i, deadline) for i, deadline in enumerate((40.0, 80.0, 300.0))]
    served, rows = _pop(vq, requests)
    assert served == [0, 1, 2] and [row["late"] for row in rows] == [True, False, False]
    assert rows[0]["stop_reason"] == "none"
    requests[1].deadline = 70.0  # in time alone (52.75) and with the late one (63.5), not with three (74.25)
    served, rows = _pop(vq, requests)
    assert served == [0, 1] and rows[0]["stop_reason"] == "deadline"


def test_only_late_requests_fill_the_budget(vq):
    served, rows = _pop(vq, [_request(vq, i, 10.0) for i in range(25)])
    assert len(served) == 20 and rows[0]["stop_reason"] == "positions" and all(row["late"] for row in rows)
    served, rows = _pop(vq, [_request(vq, i, 10.0) for i in range(25)], limit=8)
    assert len(served) == 8 and rows[0]["stop_reason"] == "requests"


def test_a_request_that_does_not_fit_ends_the_batch_only_with_the_stop(vq):
    requests = [_request(vq, i, 150.0 + i, gamma=gamma) for i, gamma in enumerate((4, 4, 4, 1))]
    served, rows = _pop(vq, requests, budget=12)
    assert served == [0, 1] and rows[0]["stop_reason"] == "positions"
    served, rows = _pop(vq, requests, budget=12, wisp_stop=False)
    assert served == [0, 1, 3] and rows[0]["stop_reason"] == "positions" and rows[0]["batch_positions"] == 12


@pytest.mark.parametrize("keys", [FANOUT, NATIVE], ids=["fanout", "native"])
@pytest.mark.parametrize("stop", [True, False])
def test_random_queues(vq, keys, stop):
    rng = random.Random(5)
    c0, cb, cp = keys["wisp_batch_time_ms"]
    reasons = set()
    for _ in range(1000):
        free = rng.uniform(0.0, 500.0)
        deepest, latest = rng.randint(0, 4), rng.choice((300.0, 900.0, 5000.0))
        requests = [_request(vq, i, free + rng.uniform(-200.0, latest), rng.uniform(0.0, free),
                             rng.randint(0, deepest), rng.random()) for i in range(rng.randint(1, 60))]
        first = min(r.arrival_time for r in requests)
        served, rows = _pop(vq, requests, keys, free_ms=free, window_ms=free - first, wisp_stop=stop)
        positions = sum(requests[i].gamma + 1 for i in served)
        assert 1 <= len(served) <= 32 and positions <= 100
        assert rows[0]["estimate_ms"] == pytest.approx(c0 + cb * len(served) + cp * positions)
        if stop:
            assert all(row["late"] or row["decision_ms"] + row["estimate_ms"] <= row["deadline_ms"] for row in rows)
        reasons.add(rows[0]["stop_reason"])
    assert reasons == ({"none", "deadline", "positions", "requests"} if stop else {"none", "positions", "requests"})


# --- settings ---------------------------------------------------------------------

@pytest.mark.parametrize("changes, named", [
    ({"wisp_service_ms": None}, "wisp_service_ms"),
    ({"wisp_batch_time_ms": None}, "wisp_batch_time_ms"),
    ({"wisp_stop": None}, "wisp_stop"),
    ({"wisp_stop": "yes"}, "wisp_stop"),
    ({"wisp_stop": 1}, "wisp_stop"),
    ({"wisp_service_ms": 0}, "wisp_service_ms"),
    ({"wisp_service_ms": True}, "wisp_service_ms"),
    ({"wisp_batch_time_ms": [42.0, 2.15]}, "wisp_batch_time_ms"),
    ({"wisp_batch_time_ms": [42.0, -1.0, 2.15]}, "wisp_batch_time_ms"),
    ({"wisp_batch_time_ms": 42.0}, "wisp_batch_time_ms"),
    ({"dispatch_mode": "window"}, "dispatch_mode"),
    ({"dispatch_mode": None}, "dispatch_mode"),
    ({"scheduler": "fcfs"}, "wisp_service_ms"),
    ({"scheduler": "capacity_knapsack", "wisp_service_ms": None, "wisp_batch_time_ms": None}, "wisp_stop"),
])
def test_wrong_settings_stop_the_run_before_the_target_loads(sim, monkeypatch, tmp_path, changes, named):  # noqa: F811
    """A value of None here means that the key is absent."""
    def no_target(**_):
        raise AssertionError("the target was loaded")

    monkeypatch.setattr(sim, "VLLMCandidateVerifier", no_target)
    batching = {"scheduler": "wisp", "dispatch_mode": "continuous", **FANOUT, **changes}
    path = _simulator_config(tmp_path, **{f"verification_batching.{k}": v for k, v in batching.items() if v is not None})
    with pytest.raises(ValueError, match=named):
        sim.EdgeSpecSimulator(path)


def test_the_queue_refuses_to_guess(vq):
    queue = vq.VerificationQueue()
    queue.push(_request(vq, 0, 100.0))
    with pytest.raises(ValueError, match="settings"):
        queue.pop_batch("wisp", 32, 0.0, 100, 0.0)
    with pytest.raises(ValueError, match="deadline"):
        _pop(vq, [_request(vq, 0, None)])


# --- the whole simulator ------------------------------------------------------------

def _run(sim, monkeypatch, tmp_path, clients, accepted, batch_ms, keys=FANOUT, max_new_tokens=96, seconds=(0.0, 20.0),  # noqa: F811
         write=False, **sets):
    """Run the simulator with the scheduler wisp. accepted(client, round, depth) gives the accepted
    length and batch_ms(requests, positions) the batch time. Returns it and the submitted deadlines."""
    from edge_specsim.models import DraftResult, PromptSample, VerificationResult

    rounds: dict[int, int] = {}

    class Target:
        vocab_size, verify_mode, enable_prefix_caching = 1000, "prefix_fanout", True
        tokenizer = SimpleNamespace(decode=lambda ids, **_: "")

        def __init__(self, **_):
            self.prefix = {}

        def build_context_token_ids(self, prompt, history):
            return [1] * 20 + list(history)

        def set_confirmed_prefix(self, client_id, ids):
            self.prefix[client_id] = hash(tuple(ids))

        def confirmed_prefix_hash(self, client_id):
            return self.prefix[client_id]

        def verify_batch_sync(self, payload):
            wall = batch_ms(len(payload), sum(len(draft.token_ids) + 1 for _, draft, _ in payload))
            results = []
            for _, draft, remaining in payload:
                depth = len(draft.token_ids)
                index = rounds.get(draft.client_id, 0)
                rounds[draft.client_id] = index + 1
                n = min(depth, accepted(draft.client_id, index, depth))
                results.append(VerificationResult(
                    accepted_length=n, committed_token_ids=[7] * min(n + 1, remaining), committed_text="",
                    target_latency_ms=wall / len(payload),
                    acceptance_probabilities=[1.0] * n + [0.0] * (n < depth)))
            return results

    class Draft:
        device = "cpu"

        def __init__(self, *_, **__):
            pass

        async def reset_client(self, client_id):
            pass

        async def confirmed_length(self, client_id):
            return None

        async def commit(self, client_id, ids):
            pass

        async def generate(self, request):
            return DraftResult(request.client_id, [7] * request.gamma, [], "", 1.0, 0,
                               distribution_payload="delta_proposal")

    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(sim, "VLLMCandidateVerifier", Target)
    monkeypatch.setattr(sim, "DraftWorker", Draft)
    monkeypatch.setattr(sim, "load_samples", lambda ds: [
        PromptSample(f"q{i}", "gsm8k", f"p{i}", max_new_tokens) for i in range(ds["num_questions"])])
    batching = {"scheduler": "wisp", "dispatch_mode": "continuous", "causal_release_bound": True, **keys}
    path = _simulator_config(tmp_path, **{
        "simulation.num_clients": clients, "simulation.population_n_max": clients,
        "simulation.draft_execution_mode": "device_model", "experiment.warmup_seconds": seconds[0],
        "experiment.measurement_seconds": seconds[1], "controller.policy": "fixed_gamma",
        "controller.fixed_gamma": 4, **{f"verification_batching.{k}": v for k, v in batching.items()}, **sets})
    run = sim.EdgeSpecSimulator(path)
    if clients == 1:
        client = run.clients[0]
        client.rtt_ms, client.draft_fixed_latency_ms, client.draft_tokens_per_second = 40.0, 10.0, 50.0
        run._transfer_time_ms = lambda *_: 1.0
    submitted, run.submitted_rates = [], []
    submit = run.verifier.submit

    async def recorded(**kwargs):
        submitted.append(kwargs["deadline"])
        run.submitted_rates.append(kwargs["expected_acceptance_rate"])
        return await submit(**kwargs)

    run.verifier.submit = recorded
    if not write:
        run._write_results = lambda: None
    asyncio.run(run.run())
    return run, submitted


def test_deadlines_of_the_rounds_of_a_question_by_hand(sim, monkeypatch, tmp_path):  # noqa: F811
    """One client, depth 4, x = 5 tokens/s, round trip 40 ms. A round drafts for 10 + 4 x 20 = 90 ms, uploads for
    1 ms, is verified in 100 ms and downloads for 1 ms: 90 + 1 + 20 + 100 + 20 + 1 = 232 ms. Accepted lengths 3, 1, 4,
    0 give 4 + 2 + 5 + 1 = 12 of 16 tokens. Round 5 has depth 3, since the verifier adds one token, and lasts 212 ms.
    It accepts 2, so one token is left, and round 6 has depth 0 and lasts 20 + 100 + 20 + 1 = 141 ms.

    round  start  accepted / drafted before     tokens     deadline = start + 200 x tokens - 20
      1        0  0.5 (no data yet)             2           380
      2      232  3 / 4                         3           812
      3      464  4 / 8                         2           844
      4      696  8 / 12                        2.6667     1209.3333
      5      928  8 / 16, times depth 3         1.5        1208
      6     1140  depth 0                       1          1320
      1 of the next question: 1281, 10 / 19     2.1053     1682.0526
    """
    lengths = [3, 1, 4, 0, 2, 0]
    run, deadlines = _run(sim, monkeypatch, tmp_path, 1, lambda c, k, depth: lengths[k] if k < 6 else 4,
                          lambda requests, positions: 100.0, max_new_tokens=16,
                          **{"controller.min_interactivity_tps": 5.0})
    assert [r["draft_start_ms"] for r in run.records[:7]] == pytest.approx([0, 232, 464, 696, 928, 1140, 1281])
    assert [r["gamma"] for r in run.records[:7]] == [4, 4, 4, 4, 3, 0, 4]
    assert run.records[5]["sample_id"] == "q0" and run.records[6]["sample_id"] == "q1"
    by_hand = [380.0, 812.0, 844.0, 696 + 1600 / 3 - 20, 1208.0, 1320.0, 1281 + 8000 / 19 - 20]
    assert deadlines[:7] == pytest.approx(by_hand, abs=1e-9)
    # counting the tokens of the whole question from the start of the round before gives another deadline in round 3
    assert deadlines[2] < 232 + 1000 * (6 + 1) / 5 - 20 == 1612


def test_tokens_after_a_rejection_count_as_drafted(sim, monkeypatch, tmp_path):  # noqa: F811
    """Round 1 accepts all 4 tokens and round 2 rejects its first. Then 4 of the 8 drafted tokens were accepted, so
    round 3 expects 4 / 8 x 4 = 2 tokens and its deadline is 464 + 400 - 20 = 844. Only 5 of the 8 tokens were
    checked: accepted over checked tokens would give 3.2 tokens and 1084. The order of the batch reads the same rate."""
    lengths = [4, 0]
    sets = {"max_new_tokens": 16, "controller.min_interactivity_tps": 5.0}
    run, deadlines = _run(sim, monkeypatch, tmp_path, 1, lambda c, k, depth: lengths[k] if k < 2 else 4,
                          lambda requests, positions: 100.0, **sets)
    assert [r["draft_start_ms"] for r in run.records[:3]] == pytest.approx([0, 232, 464])
    assert deadlines[:3] == pytest.approx([380.0, 232 + 800 - 20, 844.0], abs=1e-3)  # 1 is cut to 1 - 1e-6
    assert run.submitted_rates[:3] == pytest.approx([0.5, 1.0, 0.5], abs=2e-6)
    assert run.records[1]["alpha_hat"] == pytest.approx(4 / 5)  # the estimate of the other policies is as before
    # another scheduler reads accepted over checked tokens, as before
    other, _ = _run(sim, monkeypatch, tmp_path, 1, lambda c, k, depth: lengths[k] if k < 2 else 4,
                    lambda requests, positions: 100.0, keys={},
                    **{**sets, "verification_batching.scheduler": "capacity_knapsack"})
    assert other.submitted_rates[:3] == pytest.approx([0.5, 1.0, 4 / 5], abs=2e-6)


def _pseudo_random_length(client, index, depth):
    return random.Random(f"{client}/{index}").randint(0, depth)


def _fanout_ms(requests, positions):
    return 37.2 - 1.07 * requests + 2.26 * positions  # not the estimate of the scheduler


ROUND_COLUMNS = ["client_id", "round_id", "verification_batch_id", "gamma", "accepted_length", "batch_start_ms",
                 "verify_finish_ms", "client_receive_ms"]


@pytest.mark.parametrize("stop", [True, False])
def test_decision_log_agrees_with_the_rounds(sim, monkeypatch, tmp_path, stop):  # noqa: F811
    x = 4.0  # some requests are urgent at their first batch and some are not
    run, _ = _run(sim, monkeypatch, tmp_path, 40, _pseudo_random_length, _fanout_ms, {**FANOUT, "wisp_stop": stop},
                  write=True, **{"controller.min_interactivity_tps": x, "controller.policy": "wisp"})
    log = pd.read_csv(tmp_path / "out_artifacts" / "wisp_decisions.csv")
    rounds = pd.read_csv(tmp_path / "out.csv")
    assert len(log) == len(rounds) > 500
    both = rounds.merge(log, left_on=["verification_batch_id", "client_id"], right_on=["batch_id", "client_id"],
                        validate="one_to_one")
    assert len(both) == len(rounds)
    assert (both["decision_ms"] - both["batch_start_ms"]).abs().max() < 1e-6
    assert (both["batch_requests"] == both["verification_batch_size"]).all()
    assert (both["batch_positions"] == both["verification_batch_token_cost"]).all()
    for _, rows in both.sort_values("client_receive_ms").groupby("client_id"):
        accepted = drafted = 0
        for row in rows.itertuples():
            acceptance = min(1 - 1e-6, max(1e-6, accepted / drafted)) if drafted else 0.5
            tokens = acceptance * row.gamma if row.gamma else 1.0
            assert row.expected_tokens == pytest.approx(tokens, abs=1e-9)
            assert row.deadline_ms == pytest.approx(row.draft_start_ms + 1000 * tokens / x - row.rtt_ms / 2, abs=1e-6)
            accepted += row.accepted_length
            drafted += row.gamma
    in_time = both["late"] | (both["decision_ms"] + both["estimate_ms"] <= both["deadline_ms"])
    assert in_time.all() == stop
    assert ("deadline" in set(both["stop_reason"])) == stop
    assert set(both["group"]) == {"urgent", "rest"}


def test_the_environment_does_not_change_the_run(sim, monkeypatch, tmp_path):  # noqa: F811
    frames = []
    for value in (None, "1", "100000"):
        if value is not None:
            monkeypatch.setenv("WISP_SERVICE_MS", value)  # exported by the launchers
            monkeypatch.setenv("WISP_DEBUG_CSV", str(tmp_path / "debug.csv"))
        run, _ = _run(sim, monkeypatch, tmp_path, 40, _pseudo_random_length, _fanout_ms)
        frames.append(pd.DataFrame(run.records)[ROUND_COLUMNS])
    assert len(frames[0]) > 500 and not (tmp_path / "debug.csv").exists()
    for other in frames[1:]:
        pd.testing.assert_frame_equal(frames[0], other, check_exact=True)


def test_no_decision_log_for_another_scheduler(sim, monkeypatch, tmp_path):  # noqa: F811
    run, deadlines = _run(sim, monkeypatch, tmp_path, 4, _pseudo_random_length, _fanout_ms, keys={}, write=True,
                          **{"verification_batching.scheduler": "fcfs"})
    assert set(deadlines) == {None} and run.verifier.wisp_decisions == []
    assert (tmp_path / "out.csv").exists() and not (tmp_path / "out_artifacts" / "wisp_decisions.csv").exists()
    cfg = yaml.safe_load((tmp_path / "run.yaml").read_text(encoding="utf-8"))
    assert cfg["verification_batching"]["scheduler"] == "fcfs"
