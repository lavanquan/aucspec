"""clients.draft_speed_factors: blocks of clients, by number, draft faster or slower. Nothing else about a client changes.

[2.0, 0.5] with 40 clients: clients 0 to 19 draft twice as fast and 20 to 39 half as fast. At a drawn speed of 40 tokens
per second one token takes 25 ms; the fast half then has 80 per second and 12.5 ms, the slow half 20 per second and 50 ms.
"""

from __future__ import annotations

import json
import random

import pytest
import test_stall_event as program  # the whole program with fixed models; it also puts stand-ins for missing packages

import edge_specsim.simulator as sim_mod
from edge_specsim.simulator import draft_speed_factors_setting

MIXED = [2.0, 0.5]


def _build(monkeypatch, folder, factors=None, clients=40, method="lag_rule", speeds=None, more=None):
    def change(cfg):
        cfg["simulation"].update(num_clients=clients, population_n_max=clients, questions_per_client=5)
        cfg["dataset"]["num_questions"] = 5 * clients
        if factors is not None:
            cfg["clients"]["draft_speed_factors"] = factors
        if speeds is not None:
            cfg["clients"]["draft_tokens_per_second_range"] = speeds
        if more is not None:
            more(cfg)
    return program._simulator(monkeypatch, folder, method, change=change)


def _properties(client):
    """Everything about a client but its speed, with the prompts in order."""
    out = {k: v for k, v in vars(client).items() if k not in ("draft_tokens_per_second", "prompt_queue")}
    return {**out, "prompts": [s.sample_id for s in client.prompt_queue]}


# --- the checks. Each takes the function that builds the clients' speeds, so that a wrong one can be put through it -----

def check_speeds(monkeypatch, folder):
    sim = _build(monkeypatch, folder, MIXED, speeds=[40.0, 40.0])
    assert [c.draft_tokens_per_second for c in sim.clients] == [80.0] * 20 + [20.0] * 20


def check_the_controller_is_told_the_speed(monkeypatch, folder):
    sim = _build(monkeypatch, folder, MIXED, speeds=[40.0, 40.0])
    assert [sim._lag_rule.client_draft_profiles[c][1] for c in range(40)] == [12.5] * 20 + [50.0] * 20


def test_speeds(monkeypatch, tmp_path):
    check_speeds(monkeypatch, tmp_path)


def test_the_controller_is_told_the_speed(monkeypatch, tmp_path):
    check_the_controller_is_told_the_speed(monkeypatch, tmp_path)


def test_everything_else_about_the_clients_stays(monkeypatch, tmp_path):
    plain = _build(monkeypatch, tmp_path / "plain")
    drawn = random.getstate()
    mixed = _build(monkeypatch, tmp_path / "mixed", MIXED)
    assert random.getstate() == drawn   # no random number more or less
    assert len({c.rtt_ms for c in plain.clients}) == 40
    assert [_properties(c) for c in mixed.clients] == [_properties(c) for c in plain.clients]
    assert mixed.population_fingerprint == plain.population_fingerprint
    old, new = ([c.draft_tokens_per_second for c in sim.clients] for sim in (plain, mixed))
    assert new == [2.0 * v for v in old[:20]] + [0.5 * v for v in old[20:]]


def test_three_blocks(monkeypatch, tmp_path):
    sim = _build(monkeypatch, tmp_path, [1.0, 0.5, 4], clients=6, speeds=[40.0, 40.0])
    assert [c.draft_tokens_per_second for c in sim.clients] == [40.0, 40.0, 20.0, 20.0, 160.0, 160.0]


def test_the_factors_multiply_the_speed_of_a_client_class(monkeypatch, tmp_path):
    def classes(cfg):
        cfg["clients"]["client_classes"] = {"slow": {"probability": 1.0, "draft_slowdown": 2.0}}
    sim = _build(monkeypatch, tmp_path, MIXED, clients=4, speeds=[40.0, 40.0], more=classes)
    assert [c.draft_tokens_per_second for c in sim.clients] == [40.0, 40.0, 10.0, 10.0]


@pytest.mark.parametrize("method", ["lag_rule", "deficit"])
def test_every_round_of_a_run_drafts_at_the_new_speed(monkeypatch, tmp_path, method):
    sim = program._run(_build(monkeypatch, tmp_path, MIXED, clients=8, method=method, speeds=[40.0, 40.0]))
    drafted = [r for r in sim.records if r["gamma"] > 0]
    assert len(drafted) > 100 and {r["client_id"] for r in drafted} == set(range(8))
    for r in drafted:
        per_token = 12.5 if r["client_id"] < 4 else 50.0
        assert r["draft_finish_ms"] - r["draft_start_ms"] == pytest.approx(r["draft_fixed_latency_ms"] + per_token * r["gamma"], abs=1e-6)
        assert sim.controller._draft_time_ms_per_token(sim._clients_by_id[r["client_id"]]) == per_token
    saved = json.loads((tmp_path / "run_artifacts" / "run_config.json").read_text())
    assert saved["clients"]["draft_speed_factors"] == MIXED


# --- values that stop the run at the start -------------------------------------------------------------------------------

def test_setting():
    assert draft_speed_factors_setting({}, 40, "simulation") is None
    assert draft_speed_factors_setting({"draft_speed_factors": [2, 0.5]}, 40, "device_model") == (2.0, 0.5)
    for raw in (None, 2.0, "2.0", [], {}, [2.0, 0.0], [2.0, -0.5], [2.0, True], [2.0, "0.5"], [2.0, None],
                [2.0, float("inf")], [2.0, float("nan")]):
        with pytest.raises(ValueError, match="clients.draft_speed_factors must be"):
            draft_speed_factors_setting({"draft_speed_factors": raw}, 40, "device_model")
    for mode in ("simulation", "shared_gpu_emulation"):   # there a round takes the time of the shared draft model
        with pytest.raises(ValueError, match="device_model"):
            draft_speed_factors_setting({"draft_speed_factors": MIXED}, 40, mode)


@pytest.mark.parametrize("clients, factors", [(7, MIXED), (40, [1.0, 2.0, 0.5]), (1, MIXED)])
def test_blocks_that_do_not_divide_the_clients_stop_the_run_before_the_models_load(monkeypatch, tmp_path, clients, factors):
    program._Target.made = 0
    with pytest.raises(ValueError, match="do not divide"):
        _build(monkeypatch, tmp_path, factors, clients=clients)
    assert program._Target.made == 0


# --- wrong rules must fail the checks above ------------------------------------------------------------------------------

def test_a_factor_on_the_drafting_time_fails(monkeypatch, tmp_path):
    """The halves are swapped: a time twice as long is half the speed."""
    right = sim_mod.draft_speed_factors_setting
    monkeypatch.setattr(sim_mod, "draft_speed_factors_setting", lambda *a: tuple(1.0 / f for f in right(*a)))
    with pytest.raises(AssertionError):
        check_speeds(monkeypatch, tmp_path)


def test_a_controller_that_is_told_the_old_speed_fails(monkeypatch, tmp_path):
    class ToldTheOldSpeed(sim_mod.LagRuleState):
        def __init__(self, client_draft_profiles, **kwargs):
            told = {c: (fixed, 25.0) for c, (fixed, _) in client_draft_profiles.items()}
            super().__init__(client_draft_profiles=told, **kwargs)
    monkeypatch.setattr(sim_mod, "LagRuleState", ToldTheOldSpeed)
    check_speeds(monkeypatch, tmp_path / "speeds")
    with pytest.raises(AssertionError):
        check_the_controller_is_told_the_speed(monkeypatch, tmp_path / "told")
