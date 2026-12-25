"""Tests of the stages s14_native128 and s14_native64: five arms with the depth set 0 to 8 under the native verifier."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path[:0] = [str(KIT), str(KIT / "tests")]

import preflight as pf  # noqa: E402
import s14_lists  # noqa: E402
import s8_common as kc  # noqa: E402
import test_kit as tk  # noqa: E402

isolated_modules, _simulator, legacy_path = tk.isolated_modules, tk._simulator, tk.legacy_path  # fixtures: the GPU stack is stubbed

N128, N64 = "s14_native128", "s14_native64"
ROWS = ("--split-rows", "train=7473,test=1319")
HEADING = "## Depth set 0 to 8 at native N = 128 and N = 64"
JOB_SEEDS = {N128: {"1": (4021, 4022), "2": (4023, 4024), "3": (4025,)}, N64: {"1": (4011, 4012), "2": (4013, 4014), "3": (4015,)}}
TIMES = {N128: "11:00:00", N64: "10:00:00"}
ABSENT = "<absent>"
LAG = {"controller.policy": "capacity_dpp", "verification_batching.scheduler": "capacity_knapsack", "controller.lag_rule": True,
       "controller.lag_rule_surplus_cap": 20.0}
WISP = {"controller.policy": "wisp", "verification_batching.scheduler": "wisp", "verification_batching.wisp_stop": True,
        "verification_batching.wisp_service_ms": 148, "verification_batching.wisp_batch_time_ms": [20.0, 3.86, 0.03]}
FIXED = {"controller.policy": "fixed_gamma", "verification_batching.scheduler": "capacity_knapsack", "controller.fixed_gamma": 8}
FCFS = {"controller.policy": "fixed_gamma", "verification_batching.scheduler": "fcfs", "controller.fixed_gamma": 8}


def _fairness(scale: float, window_ms: float, age: float) -> dict:
    return {"controller.policy": "capacity_dpp", "verification_batching.scheduler": "capacity_knapsack", "controller.beta_fair_ra": True,
            "controller.beta_fair_scale": scale, "controller.beta_fair_rate_window_ms": window_ms,
            "controller.beta_fair_alpha_age": age, "controller.beta_fair_join_warmup_ms": 3000.0}


# Written out, not computed. By tag without the seed: target rate x and the settings of the arm. The rules of the arms lag, beta1 and
# fcfs use no target rate; their x is the one of the earlier runs at the load.
SETTINGS = {
    N128: {
        "native_lag_n128_tail9_sync_cap20_gmax8": (5.0, LAG),
        "native_wisp_stop_n128_tail9_sync_gmax8_x8.4": (8.4, WISP),
        "native_static_depth8_n128_tail9_sync_x8": (8.0, FIXED),
        "native_beta1_n128_tail9_sync_betatuned_joinwarm3s_gmax8": (5.0, _fairness(600000.0, 60000.0, 0.1)),
        "native_fcfs_depth8_n128_tail9_sync": (5.0, FCFS),
    },
    N64: {
        "native_lag_n64_tail9_sync_cap20_gmax8": (9.0, LAG),
        "native_wisp_stop_n64_tail9_sync_gmax8_x12.6": (12.6, WISP),
        "native_static_depth8_n64_tail9_sync_x15": (15.0, FIXED),
        "native_beta1_n64_tail9_sync_beta1e5_joinwarm3s_gmax8": (9.0, _fairness(100000.0, 10000.0, 1.0)),
        "native_fcfs_depth8_n64_tail9_sync": (9.0, FCFS),
    },
}
OF_SOME_ARMS = sorted({key for arms in SETTINGS.values() for _, own in arms.values() for key in own if key != "controller.fixed_gamma"}
                      | {"controller.lag_rule_hold_back_mode", "controller.lag_rule_aging_only", "controller.lift_join_active_mean",
                         "simulation.membership_event", "simulation.cycle_prompts"})


def _slots(stage: str) -> dict[str, tuple[list[str], list[str]]]:
    """Job -> the list lines of slot A and of slot B."""
    return {job.job: tuple(kc.read_list(kc.LISTS_DIR / name) for name in (job.list_a, job.list_b))
            for job in kc.read_stages() if job.stage == stage}


def _tag(line: str) -> str:
    return kc.tag_of(kc.split_words(line))


def _lines(stage: str) -> dict[str, str]:
    return {_tag(line): line for slots in _slots(stage).values() for slot in slots for line in slot}


def test_lists_are_those_of_the_generator():
    lists = s14_lists.all_lists()
    assert sorted(lists) == sorted(path.name for path in kc.LISTS_DIR.glob("s14_*.txt")) and len(lists) == 12
    for name, text in lists.items():
        assert (kc.LISTS_DIR / name).read_bytes() == text.encode("utf-8"), name


def test_rows_of_the_stage_table():
    rows = [(j.stage, j.job, j.mode, j.time, j.gate, j.list_a, j.list_b) for j in kc.read_stages() if j.stage.startswith("s14_")]
    assert rows == [(stage, job, "native", TIMES[stage], "go", f"{stage}_{job}A.txt", f"{stage}_{job}B.txt")
                    for stage in (N128, N64) for job in "123"]


@pytest.mark.parametrize("stage", [N128, N64])
def test_jobs_seeds_and_order(stage):
    """25 runs. Every arm of a seed is in the one job of the seed, and two runs of the same arm never start together."""
    jobs = _slots(stage)
    assert list(jobs) == ["1", "2", "3"]
    for job, slots in jobs.items():
        arms = [[_tag(line).rsplit("_s", 1)[0] for line in slot] for slot in slots]
        assert sorted(_tag(line) for slot in slots for line in slot) == sorted(
            f"{arm}_s{seed}" for arm in SETTINGS[stage] for seed in JOB_SEEDS[stage][job])
        assert all(a != b for a, b in zip(*arms))
        if job == "3":
            assert [len(slot) for slot in arms] == [3, 2] and any("wisp" in arm for arm in arms[0])   # the shorter run in the longer slot
        else:
            assert sorted(arms[0]) == sorted(arms[1]) == sorted(SETTINGS[stage])


def test_seeds_are_in_no_other_list():
    ours = {str(seed) for jobs in JOB_SEEDS.values() for seeds in jobs.values() for seed in seeds}
    assert len(ours) == 10
    for path in kc.LISTS_DIR.glob("*.txt"):
        if not path.name.startswith("s14_"):
            assert not ours & {seed for line in kc.read_list(path) for seed in kc.option_values(line.split(), "--seeds")}, path.name


@pytest.mark.parametrize("stage", [N128, N64])
def test_settings_of_every_run(stage):
    n = 128 if stage == N128 else 64
    lines = _lines(stage)
    assert len(lines) == 25
    for tag, line in lines.items():
        arm, seed = tag.rsplit("_s", 1)
        x, own = SETTINGS[stage][arm]
        have = pf.flatten(tk.crc.config_of_line("native", line))
        expected = {
            **{key: ABSENT for key in OF_SOME_ARMS},
            "controller.gamma_choices": [0, 1, 2, 3, 4, 5, 6, 7, 8], "simulation.gamma_max": 8, "models.target_native_tail": 9,
            "models.target_verify_mode": "v1_native", "verification_batching.max_batch_size": 32,
            "verification_batching.verify_token_budget": 100, "verification_batching.wait_for_all_drafts": True,
            "verification_batching.dispatch_mode": "continuous", "simulation.min_interactivity_tps": x,
            "controller.min_interactivity_tps": x, "simulation.seed": int(seed), "simulation.num_clients": n,
            "simulation.population_n_max": n, "simulation.questions_per_client": 58 if n == 128 else 116,
            "simulation.require_full_catalog": True, "dataset.name": "gsm8k", "dataset.split": "train", "dataset.max_new_tokens": 96,
            "experiment.warmup_seconds": 30.0, "experiment.measurement_seconds": 120.0, "experiment.stop_at_measurement_end": True,
            **own}
        assert {key: have.get(key, ABSENT) for key in expected} == expected, tag


@pytest.mark.parametrize("arm", ["native_lag_n64_tail9_sync_cap20_gmax8", "native_wisp_stop_n64_tail9_sync_gmax8_x12.6",
                                 "native_static_depth8_n64_tail9_sync_x15"])
def test_arms_that_ran_before_differ_in_the_seed_only(arm):
    assert tk.crc.line_of_tag(f"{arm}_s4011")[2] == tk.crc.line_of_tag(f"{arm}_s3701")[2].replace("3701", "4011")


@pytest.mark.parametrize("load", [128, 64])
def test_each_load_has_the_clients_and_prompts_of_the_other_arms(load):
    """Within a load, the arms differ in the settings of the arm only: the clients, links, prompts and models are the same."""
    stage = N128 if load == 128 else N64
    first = min(seeds[0] for seeds in JOB_SEEDS[stage].values())
    runs = [tk._native_yaml(kc.split_words(line)) for tag, line in _lines(stage).items() if tag.endswith(f"_s{first}")]
    assert len(runs) == 5
    for run in runs[1:]:
        assert {key.split(".")[0] for key in pf.diff_keys(runs[0], run)} <= {"controller", "verification_batching", "simulation"}
        assert set(key for key in pf.diff_keys(runs[0], run) if key.startswith("simulation.")) <= {
            "simulation.min_interactivity_tps", "simulation.output_csv"}


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("stage, arm", [(stage, arm) for stage, arms in SETTINGS.items() for arm in arms])
def test_the_program_runs_the_arm_and_proposes_depth_8(legacy_path, _simulator, monkeypatch, tmp_path, stage, arm):
    """A short run of the real simulator with a fake draft and a fake verifier, on the YAML that the list line builds."""
    seed = JOB_SEEDS[stage]["1"][0]
    cfg = tk.crc.config_of_line("native", _lines(stage)[f"{arm}_s{seed}"])
    run = tk._run_simulator(_simulator, monkeypatch, tmp_path, cfg, "run")
    rounds = pd.DataFrame(run.records)
    assert run.controller.gamma_choices == list(range(9)) and cfg["models"]["target_native_tail"] == 9
    assert rounds["client_id"].nunique() == (128 if stage == N128 else 64)
    assert rounds["gamma"].max() == rounds["selected_gamma"].max() == 8 and (rounds["selected_gamma"] == 8).sum() > 100
    if "_depth8_" in arm:
        assert set(rounds["selected_gamma"]) == {8}
    assert rounds["verification_batch_size"].max() <= 32 and rounds["verification_batch_token_cost"].max() <= 100
    rule = run._lag_rule.startup_info() if run._lag_rule is not None else {}
    if "_beta1_" in arm:
        own = SETTINGS[stage][arm][1]
        assert rule["controller_mode"] == "beta1_ra" and rule["K0"] == 11
        assert [rule[key] for key in ("scale", "rate_window_ms", "alpha_age", "join_warmup_ms")] == [
            own[f"controller.beta_fair_{key}"] for key in ("scale", "rate_window_ms", "alpha_age", "join_warmup_ms")]
    elif "_lag_" in arm:
        assert rule["surplus_cap"] == 20.0 and rule["K0"] == 11
    else:
        assert rule == {}


@pytest.mark.parametrize("stage", [N128, N64])
def test_preflight_accepts_the_stage(stage):
    r = tk.run_preflight(*ROWS, "--stage", stage)
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == "PREFLIGHT OK (25 runs)", r.stdout + r.stderr


# One line of a list is damaged: the arm and seed of the line, the changes, and what preflight has to say.
EIGHT = "--gamma-choices 0,1,2,3,4,5,6,7,8 "
WRONG = [
    # target rate
    (N128, "wisp", [("--cells 8.4:", "--cells 12.6:")], "simulation.min_interactivity_tps = 12.6, expected 8.4"),
    (N128, "static", [("--cells 8.0:", "--cells 15.0:"), ("_x8_", "_x15_")], f"is not a run of stage {N128}"),
    (N64, "wisp", [("--cells 12.6:", "--cells 8.4:")], "simulation.min_interactivity_tps = 8.4, expected 12.6"),
    (N64, "static", [("--cells 15.0:", "--cells 8.0:")], "simulation.min_interactivity_tps = 8.0, expected 15.0"),
    # depth set, depth and tail
    (N128, "lag", [(EIGHT, "")], "controller.gamma_choices = [0, 1, 2, 3, 4], expected"),
    (N128, "beta1", [(EIGHT, "")], "simulation.gamma_max = 4, expected 8"),
    (N64, "beta1", [(EIGHT, "--gamma-choices 0,1,2,3,4,5,6,7,8,9 ")], "simulation.gamma_max = 9, expected 8"),
    (N64, "wisp", [(EIGHT, "--gamma-choices 0,2,4,6,8 ")], "controller.gamma_choices = [0, 2, 4, 6, 8], expected"),
    (N64, "fcfs", [("fixed_gamma=8", "fixed_gamma=4")], "controller.fixed_gamma = 4, expected 8"),
    (N128, "fcfs", [("native_tail=9", "native_tail=8")], "models.target_native_tail = 8, expected 9"),
    # load
    (N128, "lag", [("--cells 5.0:128", "--cells 5.0:64")], "simulation.num_clients = 64, expected 128"),
    (N64, "fcfs", [("--cells 9.0:64", "--cells 9.0:128")], "simulation.num_clients = 128, expected 64"),
    (N128, "lag", [("_n128_", "_n64_"), ("--cells 5.0:128", "--cells 9.0:64")], f"is not a run of stage {N128}"),
    (N128, "fcfs", [("population_n_max=128", "population_n_max=64")], "simulation.population_n_max = 64, expected 128"),
    # windows: of the measurement, and of windowed fairness
    (N128, "wisp", [("--tag ", "--measurement-seconds 60 --tag ")], "experiment.measurement_seconds = 60.0, expected 120.0"),
    (N64, "lag", [("--tag ", "--warmup-seconds 15 --tag ")], "experiment.warmup_seconds = 15.0, expected 30.0"),
    (N128, "beta1", [("window_ms=60000.0", "window_ms=40000.0")], "controller.beta_fair_rate_window_ms = 40000.0, expected 60000.0"),
    (N64, "beta1", [("window_ms=10000.0", "window_ms=60000.0")], "controller.beta_fair_rate_window_ms = 60000.0, expected 10000.0"),
    (N64, "beta1", [("fair_scale=100000.0", "fair_scale=600000.0")], "controller.beta_fair_scale = 600000.0, expected 100000.0"),
    (N64, "beta1", [("_beta1e5_", "_betatuned_")], f"is not a run of stage {N64}"),
    (N128, "beta1", [("--set controller.beta_fair_join_warmup_ms=3000.0 ", "")], "controller.beta_fair_join_warmup_ms = '<absent>', expected 3000.0"),
    # the rest of a run
    (N64, "lag", [("surplus_cap=20.0", "surplus_cap=40.0")], "controller.lag_rule_surplus_cap = 40.0, expected 20.0"),
    (N128, "fcfs", [("scheduler=fcfs", "scheduler=capacity_knapsack")], "verification_batching.scheduler = 'capacity_knapsack', expected 'fcfs'"),
    (N64, "static", [("max_batch_size=32", "max_batch_size=12")], "verification_batching.max_batch_size = 12, expected 32"),
    (N128, "lag", [("dataset.split=train", "dataset.split=test")], "dataset.split = 'test', expected 'train'"),
    (N64, "wisp", [("--seeds 4011", "--seeds 4012")], "simulation.seed = 4012, expected 4011"),
    (N64, "wisp", [("4011", "4021")], f"_s4021 is not a run of stage {N64}"),
]


@pytest.mark.parametrize("stage, arm, edits, message", WRONG)
def test_preflight_refuses_a_damaged_line(tmp_path, stage, arm, edits, message):
    seed = JOB_SEEDS[stage]["1"][0]
    tag, = (tag for tag in _lines(stage) if f"_{arm}_" in tag and tag.endswith(f"_s{seed}"))
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    path, = (p for p in lists.glob(f"{stage}_*.txt") if f"--tag {tag} " in p.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    at, = (i for i, line in enumerate(lines) if f"--tag {tag} " in line)
    for old, new in edits:
        assert old in lines[at], old
        lines[at] = lines[at].replace(old, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = tk.run_preflight(*ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


@pytest.mark.parametrize("stage", [N128, N64])
def test_preflight_refuses_a_missing_seed_and_a_seed_in_the_wrong_job(tmp_path, stage):
    seed = JOB_SEEDS[stage]["2"][1]
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    moved = []
    for slot in "AB":
        path = lists / f"{stage}_2{slot}.txt"
        lines = path.read_text(encoding="utf-8").splitlines()
        moved += [line for line in lines if line.endswith(f"--seeds {seed}")]
        path.write_text("".join(line + "\n" for line in lines if not line.endswith(f"--seeds {seed}")), encoding="utf-8")
    assert len(moved) == 5
    r = tk.run_preflight(*ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and r.stdout.count("is in no job, all runs of its seed belong to job 2") == 5, r.stdout
    path = lists / f"{stage}_3B.txt"
    path.write_text(path.read_text(encoding="utf-8") + "".join(line + "\n" for line in moved), encoding="utf-8")
    r = tk.run_preflight(*ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and r.stdout.count("is in job 3, all runs of its seed belong to job 2") == 5, r.stdout


@pytest.mark.parametrize("stage, other", [(N128, N64), (N64, N128)])
def test_each_stage_is_submitted_alone(tmp_path, stage, other):
    """Also when the lists of the other stage are absent: no stage needs a file of the other one."""
    repo, env = tk._submit_repo(tmp_path)
    env["AUCSPEC_REPO"] = str(repo)
    for path in (repo / "scripts/s8/lists").glob(f"{other}_*.txt"):
        path.unlink()
    r = tk._submit(repo, env, stage)
    assert r.returncode == 2 and "only after a go message" in r.stderr
    r = tk._submit(repo, env, stage, "go")
    assert r.returncode == 0 and "PREFLIGHT OK (25 runs)" in r.stdout, r.stdout + r.stderr
    # singleton holds a job back only behind an earlier job of the same name
    assert (tmp_path / "sbatch.log").read_text(encoding="utf-8").splitlines() == [
        f"{repo.resolve()} --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --dependency=singleton --time={TIMES[stage]} "
        f"--job-name=s8_{stage}_{job} --output=results/s8/{stage}/jobs/{stage}_{job}_%j.out scripts/s8/seq_slots_s8.sh native "
        f"results/s8/{stage} scripts/s8/lists/{stage}_{job}A.txt scripts/s8/lists/{stage}_{job}B.txt" for job in "123"]


def _block(start: str) -> str:
    """The commands of the block of the README section that starts with these words."""
    blocks = [b.removeprefix("bash\n") for b in tk._readme_section(HEADING).split("```")[1::2]]
    block, = (b for b in blocks if b.lstrip().startswith(start))
    return block


@pytest.mark.parametrize("stage, jobs", [(N128, "3"), (N64, "3"), (N64, "13"), (N64, "123")])
def test_readme_packs_the_jobs_that_have_run(tmp_path, stage, jobs):
    """The commands as they stand in the README. The archive holds every run of the jobs that ran, and names the others."""
    repo, env = tk._submit_repo(tmp_path)
    (repo / "scripts/s8/python_env_s8.sh").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    ran = {_tag(line) for job, slots in _slots(stage).items() if job in jobs for slot in slots for line in slot}
    for tag in ran:
        tk._write_raw(repo / "results/s8" / stage / "runs" / tag, tag, tk._rounds(8))
    block = _block(f"st={N128} ").replace(f"st={N128} ", f"st={stage} ", 1).replace(" --population <population file>", "")
    if jobs != "123":
        block = block.replace("P=results/s8/packages\n", "P=results/s8/packages_part\n")
        assert "packages_part" in block and "`P=results/s8/packages_part`" in tk._readme_section(HEADING)
    r = subprocess.run(["bash", "-c", block], capture_output=True, text=True, cwd=str(repo), env=env, check=False)
    assert "overlap exit=2" in r.stdout, r.stdout + r.stderr      # the made-up rounds have no column to check
    said = {word: {line.split()[0] for line in r.stdout.splitlines() if line.split()[1:2] == [word]} for word in ("packaged", "missing")}
    assert said == {"packaged": ran, "missing": kc.STAGE_TAGS[stage] - ran}, r.stdout + r.stderr
    folder = repo / "results/s8" / ("packages" if jobs == "123" else "packages_part")
    assert sorted(path.name for path in folder.iterdir()) == [f"s8_{stage}_all.tar.gz", f"s8_{stage}_all.tar.gz.sha256", f"s8_{stage}_overlap.txt"]
    held = {name.split("/")[1] for name in tk._members(folder / f"s8_{stage}_all.tar.gz") if name.endswith("/sanity.txt")}
    assert held == ran
    report = (folder / f"s8_{stage}_overlap.txt").read_text(encoding="utf-8").splitlines()
    assert {line.partition(": ")[0] for line in report if line.endswith("absent")} == kc.STAGE_TAGS[stage] - ran


def test_readme_names_the_stages_the_counts_and_the_runs():
    text = tk._readme_section(HEADING)
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    assert [line for line in lines if line.startswith("bash scripts/s8/submit_s8.sh ") ] == [
        f"bash scripts/s8/submit_s8.sh {stage} go" for stage in (N128, N64)]
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["770", "25", "25"]
    assert re.findall(r"time limit (\d+) h$", text, re.M) == ["11", "10"]
    assert set(re.findall(r"^\| `(\S+)` \|", text, re.M)) == {arm for arms in SETTINGS.values() for arm in arms}
    assert "git worktree add <new worktree> origin/s14-native8" in lines


def test_readme_block_for_a_dead_job_is_the_one_of_the_pilot():
    """The block is tested with the stages of the pilot; it takes the stage and the job from its first line."""
    assert _block("st=<stage>;") == tk._s12_readme_block("st=<stage>;")
