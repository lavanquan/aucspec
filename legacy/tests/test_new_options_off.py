"""With the depth form, first requests, speed factors and price profile off, a run is that of commit bbbbd8c, which has none of them.
With them on, and without the shared acceptance and the order alone, it is that of commit c1ed985, which has neither of the two.
With all of these on and the shortened drafts off, it is that of commit e5a4b8d, which cannot shorten a draft.

The program of each commit is taken from the history of this repository (`git archive`) and runs in a process of its own, with
the same fixed models, settings and seed. Nothing is rounded: every round (all columns but the real times), the report of
the state, run_config.json and summary.json are compared as text.

    python test_new_options_off.py FOLDER METHOD SCENE      runs one case with the program on PYTHONPATH, writes FOLDER/content.json
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BASE, BEFORE_SHARED, BEFORE_SHORTEN = "bbbbd8c", "c1ed985", "e5a4b8d"
METHODS = ("lag_rule", "windowed_fairness", "deficit", "wisp", "fcfs")
# steady: all clients from the start. join: client 0 joins at 60 s. trace: 16 clients, 32 join at 30 s and 16 at 45 s, 40
# leave at 60 s. late: the request of client 3 comes 20 s late, with the stall repair. off: the option that can be written
# as "off" is written.
SCENES = [(m, s) for m in METHODS for s in ("steady", "join", "trace")] + [
    ("lag_rule", "late"), ("windowed_fairness", "late"), ("lag_rule", "off")]
# First requests first without a draft (true), alone and with the depth form and the price ratio; the shared acceptance written as off.
PARTS = [("lag_rule", scene, parts) for scene in ("steady", "join", "trace") for parts in ("first", "all")] + [
    ("lag_rule", "late", "all"), ("lag_rule", "trace", "off"), ("lag_rule", "trace", "")]
# The same with the shared acceptance too (most), with that and the shortened drafts written as off, and the other rule of the class.
MORE_PARTS = [("lag_rule", "steady", "most"), ("lag_rule", "trace", "most"), ("lag_rule", "trace", "most-off"), ("windowed_fairness", "trace", "")]
# Names and times of one run. They differ between two runs of the same program.
OF_ONE_RUN = {"run_id", "timestamp", "config_path", "output_csv", "artifacts_dir", "git_commit"}


def _change(method, scene, parts=""):
    def change(cfg):
        if parts in ("first", "all", "most", "most-off"):
            cfg["controller"]["lag_rule_first_requests"] = True
        if parts in ("all", "most", "most-off"):
            cfg["controller"]["lag_rule_depth_form"] = {"reaction": 0.3, "half_round": True}
            cfg["controller"]["lag_rule_price_profile"] = {"fixed_ms": 40.0, "per_request_ms": 0.0, "per_position_ms": 1.5}
        if parts in ("off", "most", "most-off"):
            cfg["controller"]["lag_rule_shared_acceptance"] = parts != "off"
        if parts == "most-off":
            cfg["controller"]["lag_rule_shorten_to_fit"] = False
        cfg["verification_batching"]["theta_f_fixed_ms"] = 4.0   # a price at which the depth is not at its limit
        if method == "fcfs":
            cfg["controller"]["policy"] = "fixed_gamma"
            cfg["verification_batching"]["scheduler"] = "fcfs"
        if scene == "join":
            cfg["simulation"]["membership_event"] = "join_0"
            cfg["experiment"]["measurement_seconds"] = 65.0
        if scene == "trace":
            cfg["simulation"].update(membership_event="fanout_dyn_smoke", num_clients=64, population_n_max=64)
            cfg["dataset"]["num_questions"] = 64 * 40
            cfg["experiment"]["measurement_seconds"] = 65.0
            cfg["verification_batching"].update(max_batch_size=32, verify_token_budget=100, theta_f_fixed_ms=2.15)
        if scene == "off":
            cfg["controller"]["lag_rule_first_requests"] = False
    return change


def _write(folder, method, scene, parts=""):
    import test_stall_event as program

    late = scene == "late"
    patch = pytest.MonkeyPatch()
    sim = program._run(program._simulator(
        patch, folder, "deficit" if method == "fcfs" else method, event=program.LATE if late else None, repair=late,
        change=_change(method, scene, parts)))
    files = {name: json.loads((folder / "run_artifacts" / name).read_text()) for name in ("run_config.json", "summary.json")}
    files = {name: {k: v for k, v in content.items() if k not in OF_ONE_RUN} for name, content in files.items()}
    files["run_config.json"]["simulation"].pop("output_csv")
    program_file = sys.modules["edge_specsim.lag_rule"].__file__
    (folder / "content.json").write_text(json.dumps([program._content(sim), files]))
    (folder / "program.txt").write_text(program_file)


def _program_of(commit, folder):
    git = subprocess.run(["git", "-C", str(HERE.parents[1]), "archive", "--output", str(folder / "base.tar"), f"{commit}:legacy/src"],
                         capture_output=True, text=True)
    if git.returncode != 0:
        pytest.skip(f"commit {commit} is not in this copy of the repository: {git.stderr.strip()}")
    subprocess.run(["tar", "-xf", str(folder / "base.tar"), "-C", str(folder)], check=True)
    return folder


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    folder = _program_of(BASE, tmp_path_factory.mktemp("base"))
    assert "DepthForm" not in (folder / "edge_specsim" / "lag_rule.py").read_text()
    return folder


@pytest.fixture(scope="module")
def before_shared(tmp_path_factory):
    folder = _program_of(BEFORE_SHARED, tmp_path_factory.mktemp("before_shared"))
    text = (folder / "edge_specsim" / "lag_rule.py").read_text()
    assert "PriceProfile" in text and "shared_acceptance" not in text and "order_only" not in text
    return folder


@pytest.fixture(scope="module")
def before_shorten(tmp_path_factory):
    folder = _program_of(BEFORE_SHORTEN, tmp_path_factory.mktemp("before_shorten"))
    text = (folder / "edge_specsim" / "lag_rule.py").read_text()
    assert "shared_acceptance" in text and "shorten" not in text
    return folder


def _case(source, folder, method, scene, parts=""):
    folder.mkdir()
    done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(folder), method, scene, parts],
                          env={**os.environ, "PYTHONPATH": str(source)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert Path((folder / "program.txt").read_text()).parent == Path(source).resolve() / "edge_specsim"
    return (folder / "content.json").read_text()


@pytest.mark.parametrize("method, scene", SCENES)
def test_off_equals_the_base(base, tmp_path, method, scene):
    now = _case(HERE.parent / "src", tmp_path / "now", method, scene)
    before = _case(base, tmp_path / "before", method, scene if scene != "off" else "steady")
    if scene == "off":   # the written option stands in the saved settings, and nowhere else
        now = now.replace('"lag_rule_first_requests": false, ', "", 1).replace(', "lag_rule_first_requests": false', "", 1)
    rows = json.loads(now)[0][0]
    assert len(rows) > 500 and len({r["gamma"] for r in rows}) > (1 if method != "fcfs" else 0)
    assert now == before


@pytest.mark.parametrize("method, scene, parts", PARTS)
def test_the_earlier_options_give_the_run_of_the_commit_before(before_shared, tmp_path, method, scene, parts):
    now = _case(HERE.parent / "src", tmp_path / "now", method, scene, parts)
    before = _case(before_shared, tmp_path / "before", method, scene, parts if parts != "off" else "")
    if parts == "off":   # the written option stands in the saved settings, and nowhere else
        now = now.replace('"lag_rule_shared_acceptance": false, ', "", 1).replace(', "lag_rule_shared_acceptance": false', "", 1)
    rows, report = json.loads(now)[0]
    assert len(rows) > 500 and len({r["gamma"] for r in rows}) > 1
    joiners = {"steady": 0, "join": 1, "trace": 48, "late": 1}[scene]
    assert len(report.get("first_request_events", [])) == (joiners if parts in ("first", "all") else 0)
    assert now == before


@pytest.mark.parametrize("method, scene, parts", MORE_PARTS)
def test_without_shortened_drafts_the_run_is_that_of_the_commit_before(before_shorten, tmp_path, method, scene, parts):
    now = _case(HERE.parent / "src", tmp_path / "now", method, scene, parts)
    before = _case(before_shorten, tmp_path / "before", method, scene, parts.removesuffix("-off"))
    if parts == "most-off":   # the written option stands in the saved settings, and nowhere else
        now = now.replace('"lag_rule_shorten_to_fit": false, ', "", 1).replace(', "lag_rule_shorten_to_fit": false', "", 1)
    rows, report = json.loads(now)[0]
    assert len(rows) > 500 and len({r["gamma"] for r in rows}) > 1 and "shorten" not in now
    assert (report.get("shared_acceptance_decisions", 0) > 0) is (scene == "trace" and method == "lag_rule")
    assert now == before


def _module(folder, name):
    """edge_specsim.lag_rule of the program in this folder, under a package name of its own."""
    spec = importlib.util.spec_from_file_location(name, folder / "edge_specsim" / "__init__.py", submodule_search_locations=[str(folder / "edge_specsim")])
    sys.modules[name] = package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    return importlib.import_module(name + ".lag_rule")


def test_a_depth_score_without_a_ratio_has_every_bit_of_the_base(base):
    now, before = _module(HERE.parent / "src", "program_now").score_depth, _module(base, "program_before").score_depth
    draw, depths, other = random.Random(7), set(), 0
    for _ in range(20000):
        case = ([draw.random() for _ in range(4)], 4, draw.uniform(-1500.0, 1500.0), draw.uniform(0.0, 120.0), draw.choice((2.15, 0.028, 4.3)),
                draw.randrange(0, 129))
        choices = draw.choice((None, [], [0, 2, 4], [3]))
        assert now(*case, gamma_choices=choices) == before(*case, gamma_choices=choices)
        depths.add(now(*case)[0])
        other += now(*case, cost_ratio=1.0 + 1e-9) != now(*case)
    assert depths == {0, 1, 2, 3, 4} and other > 19000


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    _write(Path(sys.argv[1]), *sys.argv[2:])
