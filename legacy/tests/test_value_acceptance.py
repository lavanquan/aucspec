"""verification_batching.value_acceptance: point (default) vs ucb profile in the batch value."""
from __future__ import annotations

import importlib.util
import sys
import types

import pytest

for _name, _attrs in (
    ("edge_specsim.target_client", {"VLLMCandidateVerifier": object}),
    ("edge_specsim.draft_worker", {"DraftRequest": object, "DraftWorker": object}),
):
    if importlib.util.find_spec("torch") is None and _name not in sys.modules:
        _stub = types.ModuleType(_name)
        for _k, _v in _attrs.items():
            setattr(_stub, _k, _v)
        sys.modules[_name] = _stub

from edge_specsim.expectations import expected_useful_tokens_from_profile  # noqa: E402
from edge_specsim.simulator import EdgeSpecSimulator  # noqa: E402
from tests.test_capacity import _client, _ctrl  # noqa: E402


def test_parse_default_and_validation():
    assert EdgeSpecSimulator._parse_value_acceptance({}) == "point"
    assert EdgeSpecSimulator._parse_value_acceptance({"value_acceptance": "UCB"}) == "ucb"
    with pytest.raises(ValueError):
        EdgeSpecSimulator._parse_value_acceptance({"value_acceptance": "foo"})


@pytest.mark.parametrize("mode, rescued", [("point", False), ("ucb", True)])
def test_value_profile_for_zero_point_estimate(mode, rescued):
    sim = EdgeSpecSimulator.__new__(EdgeSpecSimulator)
    sim.controller = _ctrl(V=50.0)
    sim.value_acceptance = mode
    cl = _client(alpha=0.9)
    cl.alpha_hat = 1e-6  # first round had no accepted token
    cl.alpha_ucb = 0.999
    useful = expected_useful_tokens_from_profile(sim._value_acceptance_profile(cl, 4))
    assert (useful > 2.0) is rescued
