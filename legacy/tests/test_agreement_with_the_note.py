"""The depth form and first requests give the decisions of the simulation study that proposed them.

The study is the script 2026-12-25_depth-rule-without-dominated-loads.py of the auc-spec repository. Nothing of it is copied
here. A process of its own imports the script and lets it simulate a run with its own controller. That controller is
wrapped: every call that it gets (depth choice, batch choice, receipt, batch end, end of a round) also goes to a
LagRuleState of this program. So both see the same run, and at every decision their depths and batches are compared.

It needs a copy of auc-spec with its data, beside this repository or named by AUC_SPEC_DIR, and scipy. Without them the
tests are skipped, and the hand-made tests of test_depth_form.py and test_first_requests.py remain.

    python test_agreement_with_the_note.py CELL ARM [SEED]      one run; prints the counts as JSON
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
NOTES = Path(os.environ.get("AUC_SPEC_DIR", HERE.parents[2] / "auc-spec")) / "docs" / "notes" / "ideas"
SCRIPT = NOTES / "2026-12-25_depth-rule-without-dominated-loads.py"
# the name of a form in the study: reaction, half_round
FORMS = {"D0": ("damped", False), "D2": ("damped", True), "D3@0.3": (0.3, True), "Dround": ("round", True)}
WRONG = {"D3@0.3": {"without the half round": (0.3, False), "0.31 in place of 0.3": (0.31, True)}}
COUNTS = ("other_depth", "other_y", "other_shortfall", "other_batch")


def _this_program():
    """The modules of this program, under a package name of their own: the study loads its own copy of edge_specsim."""
    folder = HERE.parent / "src" / "edge_specsim"
    spec = importlib.util.spec_from_file_location("the_program", folder / "__init__.py", submodule_search_locations=[str(folder)])
    sys.modules["the_program"] = package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    rule, queue = (importlib.import_module("the_program." + name) for name in ("lag_rule", "verification_queue"))
    assert Path(rule.__file__).parent == folder
    return rule.DepthForm, rule.LagRuleState, queue.VerificationQueue


def _wrapped(base, form, reports):
    DepthForm, LagRuleState, VerificationQueue = _this_program()
    settings = {"right": FORMS[form], **WRONG.get(form, {})}

    class Wrapped(base):
        def __init__(self, n, arm, w, clients):
            super().__init__(n, arm, w, clients)
            self.batches, self.waiting = 0, {}
            self.programs = {name: LagRuleState(
                range(n), theta=self.theta, gmax=self.gmax, budget=self.budget, bmax=self.bmax,
                client_draft_profiles={c: (clients[c][0][0], clients[c][1]) for c in range(n)},
                join_at=self.join_at, leave_at=self.leave_at, surplus_cap=self.surplus_cap,
                depth_form=DepthForm(*setting), first_requests=self.first) for name, setting in settings.items()}
            for name in settings:
                reports[name] = dict.fromkeys(("decisions", "batches", "without_y", "outside_the_active_set", "first_requests", *COUNTS), 0)

        def choose(self, c, now, know, fill, q_s):
            g = super().choose(c, now, know, fill, q_s)
            active = c in self.active
            profile = know.up[1:self.gmax + 1]   # the study counts draft positions from 1, the program's list from 0
            for name, state in self.programs.items():
                depth, terms = state.choose_depth(c, now, profile, fill, q_s)
                r = reports[name]
                r["decisions"] += 1
                r["other_depth"] += depth != g
                r["other_y"] += terms["lag_y"] != (self.y[c] if active else None)
                r["other_shortfall"] += terms["lag_L_i"] != (self.mean_S() - self.S[c] if active else 0.0)
                r["without_y"] += terms["lag_y"] is None
                r["outside_the_active_set"] += not active
            return g

        def select_batch(self, queue, now, budget, bmax, knapsack_fn):
            take = super().select_batch(queue, now, budget, bmax, knapsack_fn)
            for q in queue:   # one request object for the life of a request: the program counts skipped batches by object
                if id(q) not in self.waiting:
                    self.waiting[id(q)] = (q, SimpleNamespace(client_id=q[1], arrival_time=q[0], verifier_token_cost=q[2] + 1,
                                                              expected_useful_tokens=q[4]))
            requests = [self.waiting[id(q)][1] for q in queue]
            for name, state in self.programs.items():
                chosen, _ = state.select_batch(requests, now, budget, bmax, VerificationQueue()._select_knapsack)
                reports[name]["batches"] += 1
                reports[name]["other_batch"] += [id(r) for r in chosen] != [id(requests[i]) for i in take]
                reports[name]["first_requests"] = len(state.first_request_events)
            for i in take:
                del self.waiting[id(queue[i])]
            return take

        def on_batch_end(self, k, positions, start, end):
            super().on_batch_end(k, positions, start, end)
            for state in self.programs.values():
                state.on_batch_end(self.batches, k, positions, start, end)
            self.batches += 1

        def on_receipt(self, c, n_tok, rec_t, arrival_ms):
            super().on_receipt(c, n_tok, rec_t, arrival_ms)
            for state in self.programs.values():
                state.on_receipt(c, n_tok, rec_t, arrival_ms, self.clients[c][0][1])

        def stays(self, c, rec_t):
            stays = super().stays(c, rec_t)
            for state in self.programs.values():
                assert state.stays(c, rec_t) == stays
            return stays
    return Wrapped


def _compare(cell, arm, seed):
    spec = importlib.util.spec_from_file_location("the_study", SCRIPT)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    simulator, reports = study.install(), {}
    controller, on_arrival = simulator.controllers["lag"]
    simulator.controllers["lag"] = (_wrapped(controller, arm.partition("+")[0], reports), on_arrival)
    study.simulate(cell, arm, seed)
    return reports


def _run(cell, arm, seed=7801):
    if not SCRIPT.is_file():
        pytest.skip(f"no copy of auc-spec with {SCRIPT.name} (set AUC_SPEC_DIR)")
    if importlib.util.find_spec("scipy") is None:
        pytest.skip("the script of the study needs scipy")
    done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), cell, arm, str(seed)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


# On the fan-out trace, 48 clients join (32 and then 16) and 40 leave. R1: first requests first.
@pytest.mark.parametrize("cell, arm", [
    ("ftrace", "D3@0.3+R1"), ("ftrace", "Dround+R1"), ("ftrace", "D2+R1"), ("ftrace", "D3@0.3"), ("f40", "D0"), ("f40", "D2"),
    ("f40", "Dround")])
def test_every_depth_and_every_batch_is_that_of_the_study(cell, arm):
    reports = _run(cell, arm)
    right = reports.pop("right")
    assert {k: right[k] for k in COUNTS} == dict.fromkeys(COUNTS, 0)
    assert right["decisions"] > 10000 and right["batches"] > 500
    assert right["first_requests"] == (48 if arm.endswith("+R1") else 0)
    assert right["outside_the_active_set"] == (48 if cell == "ftrace" else 0)
    for name, wrong in reports.items():   # the comparison can fail
        assert wrong["other_depth"] > 0 and wrong["other_y"] == wrong["other_shortfall"] == 0, name


if __name__ == "__main__":
    print(json.dumps(_compare(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 7801)))
