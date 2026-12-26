"""simulation.stall_event: the request of one client reaches the server late, on the virtual clock only.

The whole program runs here, with a verifier and a drafting device whose results are fixed by formulas in place of the
two models. Eight clients, 5 s of warmup, a window of 40 s, and four methods: the rate-agnostic lag rule, windowed
fairness, the deficit controller with a target rate, and the deadline scheduler.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
import types

import pytest
import yaml

for _name, _attrs in (
    ("edge_specsim.target_client", {"VLLMCandidateVerifier": object, "NATIVE_TAIL": 8}),
    ("edge_specsim.draft_worker", {"DraftKVState": object, "DraftRequest": object, "DraftWorker": object}),
    ("edge_specsim.dataset", {"load_samples": lambda *a, **k: [], "shard_round_robin": lambda *a, **k: []}),
):
    _needs = "datasets" if _name.endswith("dataset") else "torch"
    if importlib.util.find_spec(_needs) is None and _name not in sys.modules:
        _stub = types.ModuleType(_name)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_name] = _stub

import edge_specsim.simulator as sim_mod  # noqa: E402
from edge_specsim.models import DraftResult, PromptSample, VerificationResult  # noqa: E402

CLIENTS = 8
END_MS = 45000.0
LATE = {"client": 3, "start_ms": 10000, "delay_ms": 20000}
NEVER = {"client": 3, "start_ms": 10000, "delay_ms": "never"}
METHODS = ("lag_rule", "windowed_fairness", "deficit", "wisp")
RATE_AGNOSTIC = METHODS[:2]
# Columns that hold a real time of this machine
REAL_TIME = {"wall_round_latency_ms", "wall_clock_time_ms", "draft_measured_wall_latency_ms",
             "verification_batch_measured_service_ms", "draft_queue_wait_ms",
             "work_depth_ms", "work_depth_cpu_ms", "work_request_ms", "work_request_cpu_ms", "work_receipt_ms", "work_receipt_cpu_ms",
             "work_batch_ms", "work_batch_cpu_ms", "work_batch_update_ms", "work_batch_update_cpu_ms"}


class _Tokenizer:
    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return ""


class _Target:
    """A batch takes 40 ms and 2 ms per position. It accepts (client + tokens so far) mod (depth + 1) drafted tokens."""

    vocab_size, verify_mode, enable_prefix_caching, tokenizer = 1000, "prefix_fanout", True, _Tokenizer()
    made = 0

    def __init__(self, **kwargs):
        type(self).made += 1
        self.prefix = {}

    @staticmethod
    def build_context_token_ids(prompt, history):
        return [1, 2, 3, *history]

    def set_confirmed_prefix(self, client_id, prefix):
        self.prefix[client_id] = list(prefix)

    def confirmed_prefix_hash(self, client_id):
        return hash(tuple(self.prefix[client_id]))

    @staticmethod
    def verify_batch_sync(payload):
        batch_ms = 40.0 + 2.0 * sum(len(draft.token_ids) + 1 for _, draft, _ in payload)
        results = []
        for context, draft, _remaining in payload:
            depth = len(draft.token_ids)
            accepted = (draft.client_id + len(context)) % (depth + 1)
            results.append(VerificationResult(
                accepted_length=accepted, committed_token_ids=[*draft.token_ids[:accepted], 9], committed_text="",
                target_latency_ms=batch_ms / len(payload), acceptance_probabilities=[0.5] * min(depth, accepted + 1)))
        return results


class _Worker:
    def __init__(self, worker_id, model, device, enable_kv_cache=True):
        self.worker_id, self.device = worker_id, device

    async def reset_client(self, client_id):
        await asyncio.sleep(0)

    async def confirmed_length(self, client_id):
        return None

    async def commit(self, client_id, tokens):
        await asyncio.sleep(0)

    async def generate(self, request):
        await asyncio.sleep(0)
        return DraftResult(request.client_id, [7] * request.gamma, [], "", 0.0, self.worker_id, "delta_proposal")


def _config(method, output, event=None, repair=False):
    batching = {
        "age_weights": True, "budget_mode": "fixed", "capacity_scheduler_theta_f": False, "causal_batching": True,
        "causal_release_bound": True, "dispatch_mode": "continuous", "max_batch_size": 6,
        "scheduler": "capacity_knapsack", "server_queue_work": "backlog", "service_time_model": "batch_wall",
        "service_weight_v": 50, "theta_f_fixed_ms": 2.15, "theta_f_signal": "fixed", "verify_token_budget": 24,
        "wait_for_all_drafts": True}
    controller = {
        "V": 1100.0, "policy": "capacity_dpp", "gamma_choices": [0, 1, 2, 3, 4], "min_interactivity_tps": 12.0,
        "device_service_accounting": "spread", "server_price_scale": 0.02, "fixed_gamma": 4,
        "capacity_dpp": {"acceptance_estimate": "ucb", "quadratic_drift_weight": 1.0, "z_load_damping": 0.8,
                         "z_relative": True, "z_weight": 500},
        "learning": {"mode": "bernstein_censored", "discount": 0.98, "window_size": 64, "ucb_coefficient": 1.5}}
    if method == "lag_rule":
        controller.update(lag_rule=True, lag_rule_surplus_cap=20.0)
    elif method == "windowed_fairness":
        controller.update(beta_fair_ra=True, beta_fair_scale=600000.0, beta_fair_rate_window_ms=60000.0,
                          beta_fair_alpha_age=0.1)
    elif method == "wisp":
        controller["policy"] = "wisp"
        batching.update(scheduler="wisp", wisp_service_ms=60, wisp_batch_time_ms=[40.0, 0.0, 2.0], wisp_stop=True)
    simulation = {
        "num_clients": CLIENTS, "seed": 11, "output_csv": str(output), "gamma_max": 4, "controller_v": 50.0,
        "min_interactivity_tps": 12.0, "server_price_scale": 0.02, "draft_execution_mode": "device_model",
        "nested_population": True, "questions_per_client": 40, "population_n_max": CLIENTS}
    if repair:
        controller["stall_repair"] = True
        if method == "windowed_fairness":   # the repair needs its joining rule
            controller["beta_fair_join_warmup_ms"] = 3000.0
    if event is not None:
        simulation["stall_event"] = event
    return {
        "simulation": simulation, "controller": controller, "verification_batching": batching,
        "control": {"slot_ms": 100.0}, "decoding": {"mode": "greedy", "temperature": 0.0},
        "dataset": {"name": "gsm8k", "split": "test", "num_questions": 320},
        "experiment": {"warmup_seconds": 5.0, "measurement_seconds": 40.0, "stop_at_measurement_end": True},
        "models": {"target": "t", "draft": "d", "draft_devices": ["a", "b", "c"],
                   "target_verify_mode": "prefix_fanout", "target_native_tail": 8},
        "clients": {
            "rtt_ms_range": [15.0, 100.0], "uplink_mbps_range": [5.0, 50.0], "downlink_mbps_range": [10.0, 100.0],
            "draft_tokens_per_second_range": [20.0, 60.0], "draft_fixed_latency_ms_range": [5.0, 20.0],
            "shared_wireless": {"uplink_allocator": "square-root", "downlink_allocator": "queue-weighted",
                                "total_uplink_bandwidth_mhz": 40.0, "total_downlink_bandwidth_mhz": 80.0}}}


def _simulator(monkeypatch, folder, method, worker=_Worker, event=None, repair=False, change=None):
    monkeypatch.setattr(sim_mod, "VLLMCandidateVerifier", _Target)
    monkeypatch.setattr(sim_mod, "DraftWorker", worker)
    monkeypatch.setattr(sim_mod, "DraftRequest", types.SimpleNamespace)
    monkeypatch.setattr(sim_mod, "load_samples", lambda cfg: [
        PromptSample(f"gsm8k-test-{i}", "gsm8k", "q", 96) for i in range(int(cfg["num_questions"]))])
    folder.mkdir(parents=True, exist_ok=True)
    cfg = _config(method, folder / "run.csv", event, repair)
    if change is not None:
        change(cfg)
    path = folder / "run.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return sim_mod.EdgeSpecSimulator(str(path))


def _run(sim, seconds=1800.0):
    """The limit only ends a run that hangs. A run takes about a second, but minutes at low priority on a busy machine.
    A run that is stopped can end with an error of the batcher, which says nothing about the time: the limit is named."""
    async def limited():
        run = asyncio.ensure_future(sim.run())
        done, _ = await asyncio.wait({run}, timeout=seconds)
        if not done:
            run.cancel()
            await asyncio.wait({run})
            if not run.cancelled():
                run.exception()   # read, so that it is not printed later
            pytest.fail(f"time limit reached: the run did not end in {seconds} s")
        run.result()

    asyncio.run(limited())
    return sim


def _content(sim):
    """Every column but the real times, and the report of the state."""
    rows = [{k: v for k, v in r.items() if k not in REAL_TIME} for r in sim.records]
    return [rows, sim._lag_rule.summary() if sim._lag_rule is not None else None]


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(value, 6) if isinstance(value, float) else value


def _digest(sim):
    """To 1e-6, so that the last bits of another math library do not count."""
    return hashlib.sha256(json.dumps(_rounded(_content(sim))).encode()).hexdigest()[:16]


def _delayed(sim):
    return [r for r in sim.records if r["stall_delay_ms"] > 0.0]


def _own_arrival(r):
    return r["draft_finish_ms"] + r["rtt_ms"] / 2.0 + r["upload_ms"]


# --- the option absent -------------------------------------------------------------------------------------------------

# Digests of every round (all columns but the real times) and of the state report, recorded with the functions of this
# file from an export of commit 344a082, which has neither option.
BEFORE = {"lag_rule": "5b2a3447a813ef94", "windowed_fairness": "157a113edd6b52ef",
          "deficit": "ba67f7bf27026deb", "wisp": "5bcd1fe71fa92941"}


@pytest.mark.parametrize("method", METHODS)
def test_without_the_options_every_round_is_the_one_of_the_earlier_program(monkeypatch, tmp_path, method):
    sim = _run(_simulator(monkeypatch, tmp_path, method))
    assert _digest(sim) == BEFORE[method]
    assert len(sim.records) > 500
    artifacts = tmp_path / "run_artifacts"
    for name in ("run_config.json", "summary.json"):
        assert "stall" not in (artifacts / name).read_text() and "time_away" not in (artifacts / name).read_text()


# --- a late request ----------------------------------------------------------------------------------------------------

def _check_event(sim, event):
    """Exactly one round is late: the first of the client that starts at or after the start of the event."""
    late = _delayed(sim)
    assert len(late) == 1
    row = late[0]
    assert row["client_id"] == event["client"] and row["draft_start_ms"] >= event["start_ms"]
    earlier = [r for r in sim.records if r["client_id"] == event["client"] and r["draft_start_ms"] < row["draft_start_ms"]]
    assert earlier and all(r["draft_start_ms"] < event["start_ms"] for r in earlier)
    if event["delay_ms"] == "never":
        assert row["server_arrival_ms"] == END_MS
    else:
        assert row["stall_delay_ms"] == pytest.approx(event["delay_ms"], abs=1e-6)
        assert row["server_arrival_ms"] - _own_arrival(row) == pytest.approx(event["delay_ms"], abs=1e-6)
    for r in sim.records:
        if r is not row:
            assert r["stall_delay_ms"] == 0.0 and r["server_arrival_ms"] == _own_arrival(r)
        assert r["batch_start_ms"] >= r["server_arrival_ms"]   # no batch starts before the arrival of a member
    return row


def _heavier(cfg):
    """A higher price per position, at which the depth is not at its limit."""
    cfg["verification_batching"]["theta_f_fixed_ms"] = 4.0


def _check_the_others_go_on(sim, client):
    """Nobody waits for the stalled client: every other client has a receipt at least every 2 s until the end."""
    for other in set(range(CLIENTS)) - {client}:
        times = [0.0, *(r["client_receive_ms"] for r in sim.records if r["client_id"] == other)]
        assert times[-1] >= END_MS
        assert max(b - a for a, b in zip(times, times[1:])) < 2000.0


@pytest.mark.parametrize("method, repair", [(m, False) for m in METHODS] + [(m, True) for m in RATE_AGNOSTIC])
def test_a_request_that_is_20_s_late(monkeypatch, tmp_path, method, repair):
    sim = _run(_simulator(monkeypatch, tmp_path, method, event=LATE, repair=repair))
    row = _check_event(sim, LATE)
    _check_the_others_go_on(sim, 3)
    later = [r for r in sim.records if r["client_id"] == 3 and r["draft_start_ms"] > row["draft_start_ms"]]
    assert len(later) > 10   # it comes back and goes on
    if method in RATE_AGNOSTIC:
        # n_i is the time from the receipt back to the arrival, and the upload: it holds no part of the delay
        assert row["lag_obs_n"] == pytest.approx(
            row["client_receive_ms"] - row["server_arrival_ms"] + row["rtt_ms"] / 2.0 + row["upload_ms"], abs=1e-9)
        assert max(r["lag_obs_n"] for r in sim.records) < 2000.0
        assert max(r["lag_n_i"] for r in later) < 2000.0


@pytest.mark.parametrize("method", METHODS)
def test_a_request_that_never_arrives(monkeypatch, tmp_path, method):
    sim = _run(_simulator(monkeypatch, tmp_path, method, event=NEVER, repair=method in RATE_AGNOSTIC))
    row = _check_event(sim, NEVER)
    _check_the_others_go_on(sim, 3)
    after = [r for r in sim.records if r["client_id"] == 3 and r["client_receive_ms"] > row["draft_start_ms"]]
    assert after == [row] and row["client_receive_ms"] > END_MS and row["in_measurement_window"] is False


@pytest.mark.parametrize("event", [LATE, NEVER])
@pytest.mark.parametrize("method", RATE_AGNOSTIC)
def test_the_repair_removes_the_stalled_client_and_nobody_else(monkeypatch, tmp_path, method, event):
    def heavier(cfg):
        _heavier(cfg)
        if method == "windowed_fairness":   # both runs differ in the repair only
            cfg["controller"]["beta_fair_join_warmup_ms"] = 3000.0

    without = _run(_simulator(monkeypatch, tmp_path / "without", method, event=event, change=heavier))
    assert without._lag_rule.expired_events == []
    sim = _run(_simulator(monkeypatch, tmp_path / "with", method, event=event, repair=True, change=heavier))
    row = _delayed(sim)[0]
    (client, removed, last_receipt), = sim._lag_rule.stall_removed_events
    assert client == 3 and last_receipt == row["draft_start_ms"]
    starts = sorted({r["batch_start_ms"] for r in sim.records})
    assert removed == next(t for t in starts if t - last_receipt >= 2000.0)
    summary = json.loads((tmp_path / "with" / "run_artifacts" / "summary.json").read_text())
    assert summary["lag_rule"]["stall_removed_events"] == [[client, removed, last_receipt]]
    assert summary["max_time_away_ms"] == row["server_arrival_ms"] - row["draft_start_ms"]

    def depth(run):   # of the others while the client is away
        away = [r["gamma"] for r in run.records if r["client_id"] != 3 and removed < r["draft_start_ms"] < 30000.0]
        return sum(away) / len(away)
    assert depth(sim) > depth(without)


def _depth_after_the_return(monkeypatch, folder, method, repair=True, change=_heavier):
    """Mean depth of the seven others in the 5 s after client 3 is back: from its late arrival at the server."""
    late = _run(_simulator(monkeypatch, folder / "late", method, event=LATE, repair=repair, change=change))
    calm = _run(_simulator(monkeypatch, folder / "calm", method, repair=repair, change=change))
    back = _delayed(late)[0]["server_arrival_ms"]

    def depth(sim):
        depths = [r["gamma"] for r in sim.records if r["client_id"] != 3 and back < r["draft_start_ms"] <= back + 5000.0]
        assert len(depths) > 50
        return sum(depths) / len(depths)
    return depth(late), depth(calm)


def _check_the_return_does_no_harm(depths):
    after_the_return, without_a_stall = depths
    assert after_the_return >= 0.9 * without_a_stall


@pytest.mark.parametrize("method", RATE_AGNOSTIC)
def test_the_return_of_the_client_does_not_lower_the_depth_of_the_others(monkeypatch, tmp_path, method):
    _check_the_return_does_no_harm(_depth_after_the_return(monkeypatch, tmp_path, method))


def test_without_its_joining_rule_windowed_fairness_would_lower_the_depth_after_the_return(monkeypatch, tmp_path):
    """Why the program refuses this pair of settings. The rate of the client over the whole window holds its stall, so it
    looks slow and all others look too fast. The check of the settings is switched off here."""
    monkeypatch.setattr(sim_mod, "stall_repair_setting", lambda controller, batching: controller["stall_repair"])

    def no_joining_rule(cfg):
        _heavier(cfg)
        cfg["controller"]["beta_fair_join_warmup_ms"] = 0.0

    depths = _depth_after_the_return(monkeypatch, tmp_path, "windowed_fairness", change=no_joining_rule)
    with pytest.raises(AssertionError):
        _check_the_return_does_no_harm(depths)


def test_a_request_that_would_arrive_after_the_end_anyway_keeps_its_own_time(monkeypatch, tmp_path):
    """The event starts with the last round of a client. Its request arrives after the end of the window by itself, so
    "never" moves nothing: no request may arrive before its own time."""
    plain = _run(_simulator(monkeypatch, tmp_path / "plain", "lag_rule"))
    last = max((r for r in plain.records if _own_arrival(r) > END_MS), key=_own_arrival)
    assert last["draft_start_ms"] < END_MS
    event = {"client": last["client_id"], "start_ms": last["draft_start_ms"], "delay_ms": "never"}
    sim = _run(_simulator(monkeypatch, tmp_path / "event", "lag_rule", event=event))
    assert {r["stall_delay_ms"] for r in sim.records} == {0.0}
    assert [r["server_arrival_ms"] for r in sim.records] == [r["server_arrival_ms"] for r in plain.records]


@pytest.mark.parametrize("method", METHODS)
def test_a_repeat_gives_the_same_rounds(monkeypatch, tmp_path, method):
    runs = [_run(_simulator(monkeypatch, tmp_path / str(i), method, event=LATE)) for i in range(2)]
    assert _content(runs[0]) == _content(runs[1])


def _check_same_event(settings):
    first, *others = settings
    assert first is not None and all(event == first for event in others)


def test_every_method_gets_the_same_event(monkeypatch, tmp_path):
    def written(method, event):
        _run(_simulator(monkeypatch, tmp_path / method, method, event=event))
        return json.loads((tmp_path / method / "run_artifacts" / "run_config.json").read_text())["simulation"].get("stall_event")

    events = {method: written(method, LATE) for method in METHODS}
    _check_same_event(list(events.values()))
    for other in ({**LATE, "delay_ms": 20001}, None):
        events["wisp"] = written("wisp", other)
        with pytest.raises(AssertionError):
            _check_same_event(list(events.values()))


def test_a_client_that_hangs_in_real_time_stops_the_run(monkeypatch, tmp_path):
    """Why the event is a late arrival on the virtual clock: the batcher waits for every client that still drafts."""
    class Hangs(_Worker):
        async def generate(self, request):
            if request.client_id == 3 and len(request.context_token_ids) > 20:
                await asyncio.Event().wait()
            return await super().generate(request)

    sim = _simulator(monkeypatch, tmp_path, "lag_rule", worker=Hangs)
    rounds = []

    async def watch():
        run = asyncio.create_task(sim.run())
        for _ in range(2):
            done, _ = await asyncio.wait({run}, timeout=2.0)
            assert not done
            rounds.append(len(sim.records))

    asyncio.run(watch())
    assert 0 < rounds[0] == rounds[1] < 500   # nobody has had a round in the last 2 s, and the run does not end

    with pytest.raises(pytest.fail.Exception, match="time limit reached"):
        _run(_simulator(monkeypatch, tmp_path / "limit", "lag_rule", worker=Hangs), seconds=1.0)


# --- wrong events must fail the check ----------------------------------------------------------------------------------

def test_a_wrong_event_fails(monkeypatch, tmp_path):
    sim = _run(_simulator(monkeypatch, tmp_path, "lag_rule", event=LATE))
    for wrong in ({**LATE, "client": 4}, {**LATE, "delay_ms": 19999}, {**LATE, "start_ms": 12000},
                  {**LATE, "start_ms": 5000}, NEVER):
        with pytest.raises(AssertionError):
            _check_event(sim, wrong)


# --- values that stop the run at the start -----------------------------------------------------------------------------

@pytest.mark.parametrize("event, message", [
    ({**LATE, "client": 8}, "client"), ({**LATE, "client": -1}, "client"), ({**LATE, "client": True}, "client"),
    ({**LATE, "client": "3"}, "client"),
    ({**LATE, "delay_ms": 0}, "delay_ms"), ({**LATE, "delay_ms": -5.0}, "delay_ms"),
    ({**LATE, "delay_ms": "Never"}, "delay_ms"), ({**LATE, "delay_ms": float("inf")}, "delay_ms"),
    ({**LATE, "delay_ms": True}, "delay_ms"), ({**LATE, "delay_ms": None}, "delay_ms"),
    ({**LATE, "start_ms": -1}, "start_ms"), ({**LATE, "start_ms": 45000}, "start_ms"),
    ({**LATE, "start_ms": 0}, "start_ms"), ({**LATE, "start_ms": 4999.9}, "start_ms"),
    ({**LATE, "start_ms": float("nan")}, "start_ms"),
    ({"client": 3, "start_ms": 10000}, "stall_event"), ({**LATE, "until_ms": 1}, "stall_event"),
    ("client_3", "stall_event"), (True, "stall_event"),
])
def test_a_wrong_value_stops_the_run_before_the_models_load(monkeypatch, tmp_path, event, message):
    _Target.made = 0
    with pytest.raises(ValueError, match=message):
        _simulator(monkeypatch, tmp_path, "lag_rule", event=event)
    assert _Target.made == 0


@pytest.mark.parametrize("start", [5000, 44000, 44999.9])
def test_every_start_within_the_window_is_accepted(monkeypatch, tmp_path, start):
    """The window begins with the end of the warmup at 5,000 ms and ends at 5,000 + 40,000 ms."""
    sim = _simulator(monkeypatch, tmp_path, "lag_rule", event={**LATE, "start_ms": start})
    assert sim._stall_event == sim_mod.StallEvent(3, float(start), 20000.0)


@pytest.mark.parametrize("experiment", [
    {"warmup_seconds": 5.0, "measurement_seconds": 40.0},
    {"warmup_seconds": 5.0, "measurement_seconds": 40.0, "stop_at_measurement_end": False},
    {"warmup_seconds": 5.0, "stop_at_measurement_end": True},
])
def test_the_event_needs_a_run_that_stops_at_the_end_of_the_window(monkeypatch, tmp_path, experiment):
    with pytest.raises(ValueError, match="stop_at_measurement_end"):
        _simulator(monkeypatch, tmp_path, "lag_rule", event=LATE, change=lambda cfg: cfg.update(experiment=experiment))


@pytest.mark.parametrize("event", ["none", None])
def test_none_is_no_event(monkeypatch, tmp_path, event):
    sim = _simulator(monkeypatch, tmp_path, "lag_rule", change=lambda cfg: cfg["simulation"].update(stall_event=event))
    assert sim._stall_event is None


def test_the_repair_stops_the_run_with_a_method_without_an_active_set(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="stall_repair"):
        _simulator(monkeypatch, tmp_path, "deficit", repair=True)


@pytest.mark.parametrize("warmup", [None, 0.0])
def test_the_repair_stops_windowed_fairness_without_its_joining_rule(monkeypatch, tmp_path, warmup):
    def change(cfg):
        cfg["controller"].pop("beta_fair_join_warmup_ms")
        if warmup is not None:
            cfg["controller"]["beta_fair_join_warmup_ms"] = warmup

    _Target.made = 0
    with pytest.raises(ValueError, match="beta_fair_join_warmup_ms"):
        _simulator(monkeypatch, tmp_path, "windowed_fairness", repair=True, change=change)
    assert _Target.made == 0
