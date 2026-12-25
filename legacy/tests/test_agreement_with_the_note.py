"""The depth form, first requests and the price ratio give the decisions of the simulation studies that proposed them.

The studies are the scripts 2026-12-25_depth-rule-without-dominated-loads.py and 2026-12-25_price-of-a-position-repair.py,
which are not in this repository. The second one builds on the first and adds the ratio. Nothing of them is copied here. A process of
its own imports the script and lets it simulate a run with its own controller. That controller is wrapped: every call that it
gets (depth choice, batch choice, receipt, batch end, end of a round) also goes to a LagRuleState of this program. So both see
the same run, and at every decision their depths, batches and ratios are compared.

It needs scipy and the folder with the two scripts, in place with their data: the one named by STUDIES_DIR, or else the only
folder docs/notes/ideas with them in a repository beside this one. Without them the tests are skipped, and the hand-made tests
of test_depth_form.py, test_first_requests.py and test_price_ratio.py remain.

    python test_agreement_with_the_note.py CELL ARM [SEED [LIMIT]]      one run at this depth limit (4); prints the counts as JSON

ARM is FORM, FORM+R1 (first requests first), FORM+lin-A (the ratio) or FORM+lin-A+R1.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
NAMES = ("2026-12-25_depth-rule-without-dominated-loads.py", "2026-12-25_price-of-a-position-repair.py")


def _folder_of_the_studies():
    if "STUDIES_DIR" in os.environ:
        found = [Path(os.environ["STUDIES_DIR"]).resolve()]
    else:
        found = sorted(HERE.parents[2].glob("*/docs/notes/ideas"))
    found = [folder for folder in found if all((folder / name).is_file() for name in NAMES)]
    return found[0] if len(found) == 1 else None


# the name of a form in the study: reaction, half_round
FORMS = {"D0": ("damped", False), "D2": ("damped", True), "D3@0.3": (0.3, True), "Dround": ("round", True)}
WRONG = {"D3@0.3": {"without the half round": (0.3, False), "0.31 in place of 0.3": (0.31, True)}}
# with the ratio: what is given to the program in place of (profile, question starts of the batch)
WRONG_PRICE = {
    "no profile": lambda profile, new: (None, new),
    "question starts counted": lambda profile, new: (profile, 0),
    "fixed part not subtracted": lambda profile, new: (profile and (0.0, *profile[1:]), new),
}
COUNTS = ("other_depth", "other_y", "other_shortfall", "other_batch", "other_ratio")


def _this_program():
    """The modules of this program, under a package name of their own: the study loads its own copy of edge_specsim."""
    folder = HERE.parent / "src" / "edge_specsim"
    spec = importlib.util.spec_from_file_location("the_program", folder / "__init__.py", submodule_search_locations=[str(folder)])
    sys.modules["the_program"] = package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    rule, queue = (importlib.import_module("the_program." + name) for name in ("lag_rule", "verification_queue"))
    assert Path(rule.__file__).parent == folder
    return rule, queue.VerificationQueue


def _wrapped(base, form, reports):
    rule, VerificationQueue = _this_program()

    def same(profile, new):
        return profile, new

    class Wrapped(base):
        def __init__(self, n, arm, w, clients):
            super().__init__(n, arm, w, clients)
            self.batches, self.waiting = 0, {}
            self.priced = arm.get("price") is not None
            if self.priced:
                assert arm["price"] == "lin-A" and self.told == self.theta
                settings = {"right": (FORMS[form], same), **{name: (FORMS[form], change) for name, change in WRONG_PRICE.items()}}
            else:
                settings = {name: (setting, same) for name, setting in {"right": FORMS[form], **WRONG.get(form, {})}.items()}
            self.given = {name: change for name, (_, change) in settings.items()}
            profiles = {name: change(arm["profile"], 0)[0] if self.priced else None for name, change in self.given.items()}
            self.programs = {name: rule.LagRuleState(
                range(n), theta=self.theta, gmax=self.gmax, budget=self.budget, bmax=self.bmax,
                client_draft_profiles={c: (clients[c][0][0], clients[c][1]) for c in range(n)},
                join_at=self.join_at, leave_at=self.leave_at, surplus_cap=self.surplus_cap,
                depth_form=rule.DepthForm(*setting), first_requests=self.first,
                price_profile=None if profiles[name] is None else rule.PriceProfile(*profiles[name])) for name, (setting, _) in settings.items()}
            for name in settings:
                reports[name] = dict.fromkeys(("decisions", "batches", "without_y", "outside_the_active_set", "first_requests",
                                               "question_starts", "deepest", *COUNTS), 0)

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
                if self.priced:   # the study keeps told price x ratio, from running means in place of sums
                    r["other_ratio"] += not math.isclose(terms.get("lag_price_ratio", 1.0), self.theta / self.told, rel_tol=1e-9)
                r["last_ratio"] = state.price_ratio
                r["deepest"] = max(r["deepest"], depth)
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
            new = self.seen["new"] if self.priced else 0
            for name, state in self.programs.items():
                state.on_batch_end(self.batches, k, positions, start, end, new_questions=self.given[name](None, new)[1])
                reports[name]["question_starts"] += new > 0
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


def _compare(cell, arm, seed, limit):
    form, *more = arm.split("+")
    priced, first = "lin-A" in more, "R1" in more
    spec = importlib.util.spec_from_file_location("the_study", _folder_of_the_studies() / NAMES[priced])
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    simulator, reports = study.install(), {}
    controller, on_arrival = simulator.controllers["lag"]
    simulator.controllers["lag"] = (_wrapped(controller, form, reports), on_arrival)
    if limit != 4:   # the world and the arm of the cell at another depth limit, given to the study in place of its own
        first_script, base = study.D if priced else study, cell.partition(":")[0]
        if base[0] == "n":
            first_script.J._W[base] = first_script.J.small._W[base] = first_script.native_world(base, limit)
            if priced:
                study._W[cell] = first_script.J._W[base]
        else:
            first_script.J._W[base] = dict(first_script.J.world(base), gmax=limit)
        own = first_script.make_arm
        first_script.make_arm = lambda c, name: dict(own(c, name), top=limit)
    if priced:   # the script of the ratio has no name for first requests first: the fields of the first script's arm are added
        plain, with_first = (study.D.make_arm(cell.partition(":")[0], name) for name in (form, form + "+R1"))
        study.simulate(cell, form + "+lin-A", seed, **({k: v for k, v in with_first.items() if k not in plain or plain[k] != v} if first else {}))
    else:
        study.simulate(cell, arm, seed)
    return reports


def _run(cell, arm, seed=7801, limit=4):
    if _folder_of_the_studies() is None:
        pytest.skip("the scripts of the studies are not at hand, or in more than one place (set STUDIES_DIR to their folder)")
    if importlib.util.find_spec("scipy") is None:
        pytest.skip("the script of the study needs scipy")
    done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), cell, arm, str(seed), str(limit)],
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


# k: the true time of a position is k x 2.15 ms, told is 2.15. f: fan-out, n: native verification. The ratio is about 1 without k.
@pytest.mark.parametrize("cell, arm, ratios", [
    ("f48:k=2", "D3@0.3+lin-A", (2.0, 3.0)), ("f48:k=2", "D0+lin-A", (2.0, 3.0)), ("f64:k=1.5", "D3@0.3+lin-A+R1", (1.5, 2.2)),
    ("ftrace", "D3@0.3+lin-A+R1", (0.9, 1.1)), ("n64", "D3@0.3+lin-A", (0.9, 1.1))])
def test_every_ratio_and_every_depth_is_that_of_the_study(cell, arm, ratios):
    reports = _run(cell, arm)
    right = reports.pop("right")
    assert {k: right[k] for k in COUNTS} == dict.fromkeys(COUNTS, 0)
    assert right["decisions"] > 10000 and 0 < right["question_starts"] < right["batches"]
    assert right["first_requests"] == (48 if cell == "ftrace" else 0)
    assert ratios[0] < right["last_ratio"] < ratios[1]
    for name, wrong in reports.items():   # the comparison can fail
        assert wrong["other_ratio"] > 0 and wrong["other_batch"] == wrong["other_y"] == wrong["other_shortfall"] == 0, name


# The native runs have the depth limit 8. There a position costs so little that a wrong ratio changes no depth. So the limit is
# also tested under fan-out, where the form and the ratio do change the depths.
@pytest.mark.parametrize("cell, arm", [("n32", "D3@0.3+lin-A"), ("f16:k=2", "D3@0.3+lin-A"), ("f16", "D3@0.3")])
def test_the_decisions_at_depth_limit_eight_are_those_of_the_study(cell, arm):
    reports = _run(cell, arm, limit=8)
    right = reports.pop("right")
    assert {k: right[k] for k in COUNTS} == dict.fromkeys(COUNTS, 0)
    assert right["decisions"] > 5000 and right["deepest"] == 8
    for name, wrong in reports.items():
        assert wrong["other_depth"] > 0 or cell == "n32" and wrong["other_ratio"] > 0, name


if __name__ == "__main__":
    print(json.dumps(_compare(sys.argv[1], sys.argv[2], *(int(x) for x in (*sys.argv[3:], *("7801", "4")[len(sys.argv) - 3:])))))
