"""controller.capacity_dpp.exploration: warm-up/epsilon exploration for capacity_dpp."""
from __future__ import annotations

from tests.test_capacity import _client, _ctrl


def _c(flag: bool):
    ctrl = _ctrl(V=50.0)
    ctrl.min_exploration_rounds = 2
    ctrl.exploration_gamma = 1
    ctrl.exploration_epsilon = 0.0
    ctrl.capacity_dpp_exploration = flag
    return ctrl


def test_default_off():
    ctrl = _c(False)
    cl = _client(alpha=0.9)
    cl.speculative_rounds = 0
    assert ctrl.capacity_dpp_exploration is False or ctrl._apply_exploration(cl, 0) == 0
    assert _c(False)._apply_exploration(cl, 0) == 0


def test_on_forces_exploration_gamma():
    ctrl = _c(True)
    cl = _client(alpha=0.9)
    cl.speculative_rounds = 0
    assert ctrl._apply_exploration(cl, 0) == 1
    assert ctrl._apply_exploration(cl, 3) == 3
