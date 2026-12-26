"""Timer columns test: with a clock that only the server's own functions move, each column holds
exactly the functions that it is named for, and elapsed and processor time are not mixed up."""
import types

import pytest
import test_answers_that_end as answers

import edge_specsim.lag_rule as lag_rule
import edge_specsim.work_timer as work_timer
from edge_specsim.controller import OnlineController
from edge_specsim.models import ClientProfile
from edge_specsim.verification_queue import VerificationQueue

# function: (column, seconds that one call takes). The processor time is 1/1024 of it.
PARTS = {(OnlineController, "choose_gamma"): 1.0, (OnlineController, "capacity_dpp_weighted_z"): 0.0, (ClientProfile, "positional_acceptance_profile"): 0.0,
         (ClientProfile, "observe_acceptance_feedback"): 1.0, (OnlineController, "observe_batch_fill"): 2.0, (OnlineController, "observe_server_backlog"): 4.0,
         (OnlineController, "update"): 8.0, (lag_rule.LagRuleState, "on_receipt"): 16.0, (VerificationQueue, "pop_batch"): 1.0,
         (lag_rule.LagRuleState, "commit_batch"): 1.0, (lag_rule.LagRuleState, "on_batch_end"): 2.0}


@pytest.mark.parametrize("name", answers.ALL)
def test_each_part_is_in_its_column(monkeypatch, tmp_path, name):
    now = [0.0]
    monkeypatch.setattr(work_timer, "time", types.SimpleNamespace(perf_counter=lambda: now[0], thread_time=lambda: now[0] / 1024.0))
    for (owner, function), seconds in PARTS.items():
        def slow(*args, _f=getattr(owner, function), _s=seconds, **kwargs):
            now[0] += _s
            return _f(*args, **kwargs)
        monkeypatch.setattr(owner, function, slow)
    sim = answers.run(monkeypatch, tmp_path, name)
    ruled = name in ("lag_rule", "windowed_fairness")
    for row in sim.records:
        assert row["work_depth_ms"] == 1000.0
        assert row["work_receipt_ms"] == 1000.0 * ((row["gamma"] > 0) + 2 + 4 + 8 + 16 * ruled)
        assert row["work_batch_ms"] in (1000.0, 2000.0)
        assert row["work_batch_update_ms"] == 1000.0 * (3 if ruled else 0)
        for part in answers.PARTS:
            assert row[f"work_{part}_cpu_ms"] == row[f"work_{part}_ms"] / 1024.0
