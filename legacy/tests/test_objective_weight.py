"""controller.capacity_dpp.objective_weight: deficit (default) | uniform | beta_fair."""
from __future__ import annotations

import importlib.util
import sys
import types
from types import SimpleNamespace

for _name, _attrs in (
    ("edge_specsim.target_client", {"VLLMCandidateVerifier": object}),
    ("edge_specsim.draft_worker", {"DraftRequest": object, "DraftWorker": object}),
):
    if importlib.util.find_spec("torch") is None and _name not in sys.modules:
        _stub = types.ModuleType(_name)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_name] = _stub

from edge_specsim.simulator import EdgeSpecSimulator  # noqa: E402
from tests.test_capacity import _client, _ctrl  # noqa: E402


def _pair():
    ctrl = _ctrl(V=100.0)
    a, b = _client(z_queue=0.0, alpha=0.9), _client(z_queue=50.0, alpha=0.9)
    a.client_id, b.client_id = 0, 1
    ctrl.capacity_dpp_clients = [a, b]
    return ctrl, a, b


def test_default_is_deficit_and_z_matters():
    ctrl, a, b = _pair()
    assert ctrl.capacity_dpp_objective_weight == "deficit"
    prof = a.positional_acceptance_profile(2, use_ucb=True)
    assert ctrl.capacity_dpp_score(b, 2, prof) > ctrl.capacity_dpp_score(a, 2, prof)


def test_uniform_ignores_deficit():
    ctrl, a, b = _pair()
    ctrl.capacity_dpp_objective_weight = "uniform"
    prof = a.positional_acceptance_profile(2, use_ucb=True)
    assert abs(ctrl.capacity_dpp_score(b, 2, prof) - ctrl.capacity_dpp_score(a, 2, prof)) < 1e-9


def test_beta_fair_weights_slow_client_more_and_mean_one():
    ctrl, a, b = _pair()
    ctrl.capacity_dpp_objective_weight = "beta_fair"
    ctrl.capacity_dpp_beta = 0.5
    ctrl.observe_completion(a, 10_000.0, 80)   # 8 tok/s
    ctrl.observe_completion(b, 10_000.0, 20)   # 2 tok/s
    wa, wb = ctrl.capacity_dpp_objective_multiplier(a), ctrl.capacity_dpp_objective_multiplier(b)
    assert wb > wa
    assert abs((wa + wb) / 2 - 1.0) < 1e-9
    assert abs(wb / wa - 2.0) < 1e-9          # (8/2)^0.5


def test_batch_weight_uniform_has_no_aging():
    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    ctrl, a, b = _pair()
    ctrl.capacity_dpp_objective_weight = "uniform"
    sim.controller = ctrl
    sim.service_weight_v = 50.0
    sim._clients_by_id = {0: a, 1: b}
    req = SimpleNamespace(client_id=1, arrival_time=0.0)
    assert sim._aged_service_weight(req, 1_000.0) == sim._aged_service_weight(req, 100_000.0) == 50.0
    ctrl.capacity_dpp_objective_weight = "deficit"
    assert sim._aged_service_weight(req, 100_000.0) > sim._aged_service_weight(req, 1_000.0)
