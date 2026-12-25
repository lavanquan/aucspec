"""With the depth form, first requests and speed factors off, a run is that of commit bbbbd8c, which has none of them.

The program of that commit is taken from the history of this repository (`git archive`) and runs in a process of its own, with
the same fixed models, settings and seed. Nothing is rounded: every round (all columns but the real times), the report of
the state, run_config.json and summary.json are compared as text.

    python test_new_options_off.py FOLDER METHOD SCENE      runs one case with the program on PYTHONPATH, writes FOLDER/content.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BASE = "bbbbd8c"
METHODS = ("lag_rule", "windowed_fairness", "deficit", "wisp", "fcfs")
# steady: all clients from the start. join: client 0 joins at 60 s. trace: 16 clients, 32 join at 30 s and 16 at 45 s, 40
# leave at 60 s. late: the request of client 3 comes 20 s late, with the stall repair. off: the option that can be written
# as "off" is written.
SCENES = [(m, s) for m in METHODS for s in ("steady", "join", "trace")] + [
    ("lag_rule", "late"), ("windowed_fairness", "late"), ("lag_rule", "off")]
# Names and times of one run. They differ between two runs of the same program.
OF_ONE_RUN = {"run_id", "timestamp", "config_path", "output_csv", "artifacts_dir", "git_commit"}


def _change(method, scene):
    def change(cfg):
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


def _write(folder, method, scene):
    import test_stall_event as program

    late = scene == "late"
    patch = pytest.MonkeyPatch()
    sim = program._run(program._simulator(
        patch, folder, "deficit" if method == "fcfs" else method, event=program.LATE if late else None, repair=late,
        change=_change(method, scene)))
    files = {name: json.loads((folder / "run_artifacts" / name).read_text()) for name in ("run_config.json", "summary.json")}
    files = {name: {k: v for k, v in content.items() if k not in OF_ONE_RUN} for name, content in files.items()}
    files["run_config.json"]["simulation"].pop("output_csv")
    program_file = sys.modules["edge_specsim.lag_rule"].__file__
    (folder / "content.json").write_text(json.dumps([program._content(sim), files]))
    (folder / "program.txt").write_text(program_file)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    folder = tmp_path_factory.mktemp("base")
    git = subprocess.run(["git", "-C", str(HERE.parents[1]), "archive", "--output", str(folder / "base.tar"), f"{BASE}:legacy/src"],
                         capture_output=True, text=True)
    if git.returncode != 0:
        pytest.skip(f"commit {BASE} is not in this copy of the repository: {git.stderr.strip()}")
    subprocess.run(["tar", "-xf", str(folder / "base.tar"), "-C", str(folder)], check=True)
    assert "DepthForm" not in (folder / "edge_specsim" / "lag_rule.py").read_text()
    return folder


def _case(source, folder, method, scene):
    folder.mkdir()
    done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(folder), method, scene],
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


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    _write(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
