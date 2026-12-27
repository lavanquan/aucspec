"""CNN/DailyMail under the fan-out verifier: the stages s13_cnn_smoke and s13_cnn_fanout, the row counts per dataset, prompts
whose ids do not end in a number, and the comparison of the batch times. No GPU, no dataset."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tests"))

import cnn_lists  # noqa: E402
import compare_run_config as crc  # noqa: E402
import fit_price  # noqa: E402
import package_runs as pr  # noqa: E402
import preflight as pf  # noqa: E402
import s12_lists  # noqa: E402
import s8_common as kc  # noqa: E402
import test_kit as tk  # noqa: E402
from test_kit import _simulator, isolated_modules, legacy_path  # noqa: E402, F401

SMOKE, EVAL = "s13_cnn_smoke", "s13_cnn_fanout"
ROWS = "train=7473,test=1319,cnn_dailymail/test=11490"
ADD = "add-k0.3half-first-stallfix-ratio"
CNN_TIMED = {"fanout_lag_n64_sync_cap20_cnn_s4000", "fanout_fcfs_depth0_n64_sync_cnn_s4000",
             "fanout_lift_n64_sync_cnn_gsm8kset_x5.1_s4000", "fanout_lag_n48_sync_cap20_cnn_s4000"}
GSM8K_TIMED = {"fanout_lag_n64_sync_cap20_s4000", "fanout_fcfs_depth0_n64_sync_s4000", "fanout_lift_n64_sync_x5.1_s4000",
               "fanout_lag_n48_sync_cap20_s4000"}
ADDED_SMOKE = f"fanout_lag_n64_sync_cap20_{ADD}_cnn_s4000"
SMOKE_TAGS = CNN_TIMED | GSM8K_TIMED | {ADDED_SMOKE}
EVAL_ARMS = ("fanout_lag_n{n}_sync_cap20_cnn_s{s}", "fanout_lag_n{n}_sync_cap20_" + ADD + "_cnn_s{s}",
             "fanout_fcfs_depth0_n{n}_sync_cnn_s{s}", "fanout_lift_n{n}_sync_cnn_gsm8kset_x{x}_s{s}", "fanout_lift_n{n}_sync_cnn_x{low}_s{s}")
EVAL_TAGS = {arm.format(n=n, x=x, low=low, s=s) for arm in EVAL_ARMS for n, x, low in ((48, "5.8", "4"), (64, "5.1", "3"))
             for s in range(4001, 4006)}
WINDOWED = {f"fanout_beta1_n{n}_sync_betatuned_cnn_gsm8kset_s{s}" for n in (48, 64) for s in range(4001, 4006)}
# The options of the added parts that the program of this repository does not read (yet): none once it has all of them
MISSING = pf.missing_options(kc.PROGRAM_WORDS)


def program_with_all_options(repo):
    """Gives a copy of the repository a program that names every option, so that preflight checks the stages with the added parts."""
    if (repo / "legacy").is_symlink():
        (repo / "legacy").unlink()
        shutil.copytree(REPO / "legacy/src", repo / "legacy/src", ignore=shutil.ignore_patterns("__pycache__"))
    if MISSING:
        (repo / "legacy/src/edge_specsim/stand_in_for_the_test.py").write_text(f"OPTIONS = {json.dumps(MISSING)}\n", encoding="utf-8")


@pytest.fixture
def kit(tmp_path):
    """A copy of the kit in which a test can set the constants of these stages, as an editor of s8_common.py would.
    kit(CNN_WINDOWED_FAIRNESS="True") writes the constant, the lists, and returns a function that runs a script of the copy."""
    repo = tmp_path / "repo"
    for name in ("scripts", "configs"):
        shutil.copytree(REPO / name, repo / name, ignore=shutil.ignore_patterns("tests", "*.pyc", "results"))
    (repo / "legacy").symlink_to(REPO / "legacy")
    program_with_all_options(repo)

    def script(name, *args):
        return subprocess.run([sys.executable, "-B", str(repo / "scripts/s8" / name), *args], capture_output=True, text=True,
                              cwd=str(repo), check=False)

    def change(write_lists=True, **constants):
        path = repo / "scripts/s8/s8_common.py"
        text = path.read_text(encoding="utf-8")
        for name, value in constants.items():
            text, count = re.subn(rf"^({name}\b[^=\n]*=) [^\n]*$", lambda m, v=value: f"{m[1]} {v}", text, flags=re.M)
            assert count == 1, name
        path.write_text(text, encoding="utf-8")
        if write_lists:
            r = script("cnn_lists.py")
            assert r.returncode == 0, r.stderr
        script.repo, script.lists = repo, repo / "scripts/s8/lists"
        return script
    return change


@pytest.fixture
def full(kit):
    """The lists that the generator writes with the constants of the repository."""
    return kit().lists


def _check(script, stage=EVAL, *args):
    return script("preflight.py", "--split-rows", ROWS, *(["--stage", stage] if stage else []), *args)


def _lines(folder, stage):
    """{(job, slot): [list line, ...]}"""
    return {(m[1], m[2]): kc.read_list(path) for path in sorted(folder.glob(f"{stage}_*.txt"))
            for m in [re.fullmatch(rf"{stage}_(\d)([AB])\.txt", path.name)]}


def _tag(line):
    return kc.tag_of(kc.split_words(line))


def _settings(line):
    return pf.flatten(crc.config_of_line("fanout", line))


# --- the runs --------------------------------------------------------------------------------------------------------------

def test_the_runs_of_both_stages(full):
    smoke, runs = _lines(full, SMOKE), _lines(full, EVAL)
    assert {key: [_tag(line) for line in lines] for key, lines in smoke.items()} == {
        ("1", "A"): ["fanout_lag_n64_sync_cap20_cnn_s4000", "fanout_fcfs_depth0_n64_sync_cnn_s4000", "fanout_lift_n64_sync_x5.1_s4000",
                     "fanout_lag_n48_sync_cap20_s4000", ADDED_SMOKE],
        ("1", "B"): ["fanout_lift_n64_sync_cnn_gsm8kset_x5.1_s4000", "fanout_lag_n48_sync_cap20_cnn_s4000",
                     "fanout_lag_n64_sync_cap20_s4000", "fanout_fcfs_depth0_n64_sync_s4000"]}
    assert set(runs) == {(str(job), slot) for job in range(1, 6) for slot in "AB"}
    tags = [_tag(line) for lines in runs.values() for line in lines]
    assert len(tags) == 50 and set(tags) == EVAL_TAGS and kc.STAGE_TAGS[SMOKE] == SMOKE_TAGS
    for (job, _), lines in runs.items():   # all arms of a seed are in one job
        assert len(lines) in (4, 5, 6) and all(_tag(line).endswith(f"_s400{job}") for line in lines)
    assert all(len(runs[job, "A"] + runs[job, "B"]) == 10 for job in "12345")
    jobs = {(j.stage, j.job): (j.mode, j.time, j.gate) for j in kc.read_stages() if j.stage in (SMOKE, EVAL)}
    assert jobs == {(SMOKE, "1"): ("fanout", "03:00:00", "closed"),
                    **{(EVAL, str(job)): ("fanout", "05:00:00", "closed") for job in range(1, 6)}}


def test_the_order_within_a_job(full):
    """By the planned times, no arm runs in both slots at once and the slots end within one run
    of each other. Over the five seeds, each arm at each load is two or three times in each slot and at four places or more, and each
    two arms run side by side at some time, so that no arm has the better slot, the better hour or the better companion."""
    runs = {key: [_tag(line).rsplit("_s", 1)[0] for line in lines] for key, lines in _lines(full, EVAL).items()}
    minutes = {_tag(line).rsplit("_s", 1)[0]: 8 if "depth0" in line.split("--tag ")[1] else 35 for lines in _lines(full, EVAL).values() for line in lines}

    def arm(tag):   # the two targets of the target-rate controller are two arms
        return re.sub(r"_n\d+|_x[\d.]+", "", tag)
    slots, places, together = {}, {}, set()
    for job in "12345":
        times = {}
        for slot in "AB":
            now = 0
            for place, tag in enumerate(runs[job, slot]):
                slots.setdefault(tag, []).append(slot)
                places.setdefault(tag, set()).add(place)
                times.setdefault(slot, []).append((now, now + minutes[tag], arm(tag)))
                now += minutes[tag]
        assert abs(times["A"][-1][1] - times["B"][-1][1]) <= 35
        both = {frozenset((x, y)) for s, e, x in times["A"] for u, v, y in times["B"] if min(e, v) > max(s, u)}
        assert all(len(pair) == 2 for pair in both), (job, both)
        together |= both
    assert len(together) == 10 and len(slots) == 10
    assert all(found.count("A") in (2, 3) and len(found) == 5 for found in slots.values())
    assert all(len(found) >= 4 for found in places.values()), places


DATASET = {"dataset.name": "cnn_dailymail", "dataset.split": "test", "dataset.max_article_chars": 12000, "dataset.max_new_tokens": 96,
           "dataset.streaming": False, "dataset.shuffle": True, "dataset.seed": 42}


@pytest.mark.parametrize("seed", [4001, 4005])
@pytest.mark.parametrize("n, target, fixed_row", [(48, 5.8, 4.6333), (64, 5.1, 4.0)])
def test_the_settings_of_every_arm(full, n, target, fixed_row, seed):
    lines = {_tag(line): line for lines in _lines(full, EVAL).values() for line in lines}
    common = {**DATASET, "simulation.num_clients": n, "simulation.seed": seed, "simulation.population_n_max": 64,
              "simulation.questions_per_client": 20, "simulation.require_full_catalog": True, "simulation.gamma_max": 4,
              "controller.gamma_choices": [0, 1, 2, 3, 4], "models.target_verify_mode": "prefix_fanout",
              "models.target": "Qwen/Qwen2.5-7B-Instruct", "models.draft": "Qwen/Qwen2.5-1.5B-Instruct",
              "verification_batching.wait_for_all_drafts": True, "verification_batching.verify_token_budget": 100,
              "verification_batching.max_batch_size": 32, "experiment.warmup_seconds": 30.0, "experiment.measurement_seconds": 120.0}
    lag = {"controller.policy": "capacity_dpp", "controller.lag_rule": True, "controller.lag_rule_surplus_cap": 20.0,
           "verification_batching.scheduler": "capacity_knapsack", "simulation.min_interactivity_tps": target}
    parts = {"controller.lag_rule_depth_form.reaction": 0.3, "controller.lag_rule_depth_form.half_round": True,
             "controller.lag_rule_first_requests": True, "controller.stall_repair": True,
             "controller.lag_rule_price_profile.fixed_ms": 45.72, "controller.lag_rule_price_profile.per_request_ms": 0.0,
             "controller.lag_rule_price_profile.per_position_ms": 1.701}
    price, low = "verification_batching.theta_f_fixed_ms", {48: 4.0, 64: 3.0}[n]
    expected = {
        f"fanout_lag_n{n}_sync_cap20_cnn_s{seed}": {**lag, **dict.fromkeys(parts), price: 2.15},
        f"fanout_lag_n{n}_sync_cap20_{ADD}_cnn_s{seed}": {**lag, **parts, price: 2.15, "verification_batching.service_time_model": "batch_wall"},
        f"fanout_fcfs_depth0_n{n}_sync_cnn_s{seed}": {
            "controller.policy": "fixed_gamma", "controller.fixed_gamma": 0, "verification_batching.scheduler": "fcfs",
            "controller.lag_rule": None, price: 2.15, "simulation.min_interactivity_tps": fixed_row},
        f"fanout_lift_n{n}_sync_cnn_gsm8kset_x{target}_s{seed}": {
            "controller.policy": "capacity_dpp", "controller.lag_rule": None, "verification_batching.scheduler": "capacity_knapsack",
            "simulation.min_interactivity_tps": target, "controller.min_interactivity_tps": target, price: 2.15},
        f"fanout_lift_n{n}_sync_cnn_x{low:g}_s{seed}": {
            "controller.policy": "capacity_dpp", "controller.lag_rule": None, "verification_batching.scheduler": "capacity_knapsack",
            "simulation.min_interactivity_tps": low, "controller.min_interactivity_tps": low, price: 2.15}}
    for tag, own in expected.items():
        have = _settings(lines[tag])
        assert {key: have.get(key) for key in {**common, **own}} == {**common, **own}, tag


def test_only_the_dataset_and_the_seed_differ_from_the_runs_on_gsm8k(full):
    """LIFT-RA and the target-rate controller are the arms that ran on GSM8K at fan-out N = 64."""
    lines = {_tag(line): line for lines in _lines(full, EVAL).values() for line in lines}
    new_keys = {"dataset.name", "dataset.max_article_chars", "dataset.streaming", "simulation.seed", "simulation.output_csv"}
    for new, stage, old in (("fanout_lag_n64_sync_cap20_cnn_s4001", "s11_g2_fanout64", "fanout_lag_n64_sync_cap20_s3401"),
                            ("fanout_lift_n48_sync_cnn_gsm8kset_x5.8_s4001", "lag_fanout_eval", "fanout_lift_n48_sync_s3101")):
        a, b = (crc.config_of_line("fanout", line) for line in (lines[new], crc.line_of_tag(old, stage)[2]))
        assert set(pf.diff_keys(a, b)) == new_keys, new
    a, b = (crc.config_of_line("fanout", lines[f"fanout_lag_n64_sync_cap20_{word}cnn_s4001"]) for word in ("", f"{ADD}_"))
    assert {key.split(".")[1] for key in pf.diff_keys(a, b)} == {
        "lag_rule_depth_form", "lag_rule_first_requests", "lag_rule_price_profile", "stall_repair", "output_csv"}


def test_the_timed_runs_are_the_same_with_both_datasets(full):
    """The four settings that fit_price.py compares differ in the dataset only, window and seed included. The runs with GSM8K are those
    of an earlier stage with the short window and another seed."""
    lines = {_tag(line): line for lines in _lines(full, SMOKE).values() for line in lines}
    assert fit_price.FITS == {"cnn_dailymail": CNN_TIMED, "gsm8k": GSM8K_TIMED}
    pairs = [(tag, tag.replace("_cnn", "").replace("_gsm8kset", "")) for tag in sorted(CNN_TIMED)]
    assert {b for _, b in pairs} == GSM8K_TIMED
    for cnn, gsm8k in pairs:
        a, b = (crc.config_of_line("fanout", lines[tag]) for tag in (cnn, gsm8k))
        assert set(pf.diff_keys(a, b)) == {"dataset.name", "dataset.max_article_chars", "dataset.streaming", "simulation.output_csv"}, cnn
        assert (b["experiment"]["warmup_seconds"], b["experiment"]["measurement_seconds"]) == (15.0, 60.0)
    a, b = (crc.config_of_line("fanout", line) for line in (
        lines["fanout_lag_n64_sync_cap20_s4000"], crc.line_of_tag("fanout_lag_n64_sync_cap20_s3401", "s11_g2_fanout64")[2]))
    assert set(pf.diff_keys(a, b)) == {"capacity_search.warmup_seconds", "experiment.warmup_seconds", "experiment.measurement_seconds",
                                       "simulation.seed", "simulation.output_csv"}


def test_the_lists_are_those_of_the_generator():
    assert cnn_lists.all_lists() == {path.name: path.read_text(encoding="utf-8") for path in kc.LISTS_DIR.glob("s13_cnn_*.txt")}
    assert s12_lists.all_lists() == {path.name: path.read_text(encoding="utf-8") for path in kc.LISTS_DIR.glob("s12_*.txt")}


# --- a program without the added parts -------------------------------------------------------------------------------------------

def _forget(script, *options):
    """Takes the names of these options out of the program of a copy."""
    for path in (script.repo / "legacy/src/edge_specsim").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for option in options:
            text = text.replace(f'"{option}"', '"forgotten"')
        path.write_text(text, encoding="utf-8")


def test_a_stage_with_parts_that_the_program_does_not_read_is_refused(kit):
    """Such a program would run the added controller as the plain lag rule, without a word."""
    script = kit()
    r = _check(script, None)
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == "PREFLIGHT OK (1468 runs)", r.stdout   # 720 + 13 + 178 + 373 + 184
    assert [line.split(": ")[1] for line in r.stdout.splitlines()[:-1]] == [f"stage {stage}" for stage in tk.NOT_CHOSEN]
    _forget(script, "lag_rule_price_profile", "stall_repair")
    for stage in (SMOKE, EVAL):
        r = _check(script, stage)
        assert r.returncode == 1 and r.stdout.splitlines() == [
            f"!! stages: stage {stage} cannot run: the program in legacy/src does not read lag_rule_price_profile, stall_repair",
            "PREFLIGHT FAILED: 1 problem(s) in 0 run(s)"], r.stdout
    r = _check(script, None)   # a check of all stages names every new stage and leaves it out
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == "PREFLIGHT OK (734 runs)", r.stdout   # s13_light and the s17 stages need no new part
    assert [line.split(": ")[1] for line in r.stdout.splitlines()[:-1]] == [
        f"stage {stage}" for stage in (SMOKE, EVAL, "s13_fanout_smoke", "s13_trace", "s13_rtt200", "s13_mixed", "s13_steady", "s13_stall",
                               kc.SHORTEN_SMOKE, "s15_own", "s15_mixed_own", "s15_native_trace", "s15_native_steady", "s15_steady", "s15_rtt200", "s15_trace", "s15_cnn", "s15_mixed",
                               "s17_natural", "s17_light", *tk.NOT_CHOSEN)]


def test_the_older_stages_do_not_need_the_added_parts(kit):
    script = kit()
    _forget(script, *pf.missing_options(kc.PROGRAM_WORDS), "lag_rule_price_profile", "stall_repair")
    r = _check(script, "s12_depths_fanout")
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (30 runs)"], r.stdout


@pytest.fixture
def submit(tmp_path):
    """submit(STAGE, ...) runs submit_s8.sh in a committed copy of the kit, with a stand-in for sbatch. submit.sent()
    is the number of jobs that were sent."""
    repo, env = tk._submit_repo(tmp_path)
    program_with_all_options(repo)
    env["AUCSPEC_REPO"] = str(repo)
    (repo / "scripts/s8/python_env_s8.sh").write_text(
        f'#!/bin/bash\nif [[ $1 == */preflight.py ]]; then exec "{sys.executable}" -B "$@" --split-rows {ROWS}; fi\nexec "{sys.executable}" "$@"\n',
        encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args], cwd=str(repo), check=True,
                       capture_output=True)

    def run(*args):
        return tk._submit(repo, env, *args)
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "kit")
    log = tmp_path / "sbatch.log"
    run.repo, run.git, run.sent = repo, git, lambda: len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
    return run


SENT = "s17_pilot"   # a stage with the gate go, in one job


def reopen(submit, *stages):
    """In the copy of the kit, gives closed stages the gate go again, as in the commit from which they ran."""
    path = submit.repo / "scripts/s8/stages.txt"
    text, count = re.subn(rf"^({'|'.join(stages)})( .*) closed ", r"\1\2 go ", path.read_text(encoding="utf-8"), flags=re.M)
    assert count == sum(len(kc.JOB_SEEDS[stage]) for stage in stages)
    path.write_text(text, encoding="utf-8")
    submit.git("commit", "-q", "-a", "-m", "gates of an earlier commit")


def test_submit_from_a_clean_worktree(submit):
    r = submit(SENT)
    assert r.returncode == 2 and "only after a go message" in r.stderr and submit.sent() == 0
    for number in (1, 2):   # the output of the first submission under results/s8 does not count as a change
        r = submit(SENT, "go")
        assert r.returncode == 0 and "PREFLIGHT OK (2 runs)" in r.stdout and "worktree" not in r.stderr, r.stdout + r.stderr
        assert submit.sent() == number
        (submit.repo / f"results/s8/{SENT}/jobs/s17_pilot_1_7.out").write_text("x", encoding="utf-8")


def test_submit_sends_nothing_with_a_program_without_the_added_parts(submit):
    for path in (submit.repo / "legacy/src/edge_specsim").glob("*.py"):
        path.write_text(path.read_text(encoding="utf-8").replace('"lag_rule_first_requests"', '"forgotten"'), encoding="utf-8")
    submit.git("commit", "-q", "-a", "-m", "older program")
    reopen(submit, "s15_cnn", "s15_trace")
    for stage in ("s15_cnn", "s15_trace"):
        r = submit(stage, "go")
        assert r.returncode == 1 and "does not read lag_rule_first_requests" in r.stdout and "nothing submitted" in r.stderr
    assert submit.sent() == 0


@pytest.mark.parametrize("path, tracked", [
    ("scripts/s8/s8_common.py", True), ("scripts/s8/lists/s17_pilot_1A.txt", True), ("legacy/src/edge_specsim/dataset.py", True),
    ("configs/capacity_frontier_v2_screen.yaml", True), ("scripts/s8/new_module.py", False), ("legacy/src/edge_specsim/new_module.py", False),
    ("notes.txt", False), ("scripts/new_script.sh", False), ("new_folder/results/x.csv", False)])
def test_submit_refuses_a_changed_worktree(submit, path, tracked):
    """A change of a tracked file anywhere, and a new file anywhere outside results/. After the commit the stage goes out."""
    (submit.repo / path).parent.mkdir(parents=True, exist_ok=True)
    with (submit.repo / path).open("a", encoding="utf-8") as handle:
        handle.write("# a comment\n")
    r = submit(SENT, "go")
    assert r.returncode == 1 and path in r.stderr and "nothing submitted" in r.stderr and submit.sent() == 0, r.stderr
    assert "PREFLIGHT" not in r.stdout   # refused before the long check
    if tracked:
        submit.git("add", path)          # staged is not committed
        assert submit(SENT, "go").returncode == 1 and submit.sent() == 0
    submit.git("add", path)
    submit.git("commit", "-q", "-m", "change")
    r = submit(SENT, "go")
    assert r.returncode == 0 and submit.sent() == 1, r.stdout + r.stderr


def test_submit_refuses_a_missing_file_and_a_folder_without_git(submit):
    (submit.repo / "scripts/s8/fit_price.py").unlink()
    r = submit(SENT, "go")
    assert r.returncode == 1 and "scripts/s8/fit_price.py" in r.stderr and submit.sent() == 0
    shutil.rmtree(submit.repo / ".git")
    r = submit(SENT, "go")
    assert r.returncode == 1 and "git status failed" in r.stderr and submit.sent() == 0


def test_submit_lets_new_files_in_results_pass(submit):
    """The runs do not read them. Outside results/s8 they are named, because the packages then record tree_clean=no."""
    (submit.repo / f"results/s8/{SENT}").mkdir(parents=True)
    (submit.repo / f"results/s8/{SENT}/x.csv").write_text("x", encoding="utf-8")
    r = submit(SENT, "go")
    assert r.returncode == 0 and submit.sent() == 1 and r.stderr == "", r.stderr
    (submit.repo / "results/other.csv").write_text("x", encoding="utf-8")
    r = submit(SENT, "go")
    assert r.returncode == 0 and submit.sent() == 2 and "results/other.csv" in r.stderr and "tree_clean=no" in r.stderr


def test_submit_does_not_count_ignored_files(submit):
    (submit.repo / "scripts/__pycache__").mkdir(exist_ok=True)
    (submit.repo / "scripts/__pycache__/x.pyc").write_bytes(b"x")
    r = submit(SENT, "go")
    assert r.returncode == 0 and submit.sent() == 1 and r.stderr == "", r.stderr


def test_the_older_stages_are_submitted_as_before(submit):
    for path in ("scripts/s8/fit_price.py", "scripts/s8/new_module.py", "notes.txt"):
        with (submit.repo / path).open("a", encoding="utf-8") as handle:
            handle.write("# a comment\n")
    r = submit("s12_depths_fanout", "go")
    assert r.returncode == 0 and submit.sent() == 2 and r.stderr == "", r.stdout + r.stderr


def test_a_run_in_the_job_of_another_seed_is_refused(kit):
    script = kit()
    one, two = (script.lists / f"{EVAL}_{job}A.txt" for job in "12")
    a, b = one.read_text(encoding="utf-8").splitlines(), two.read_text(encoding="utf-8").splitlines()
    a[0], b[0] = b[0], a[0]
    one.write_text("\n".join(a) + "\n", encoding="utf-8")
    two.write_text("\n".join(b) + "\n", encoding="utf-8")
    r = _check(script)
    assert r.returncode == 1 and r.stdout.count("all runs of its seed belong to job") == 2, r.stdout


# --- the fit -------------------------------------------------------------------------------------------------------------------

def test_the_fit_by_hand():
    """Two values of the positions and two of the new questions. The price is the mean of the two slopes,
    (40 / 20 + 44 / 20) / 2 = 2.1. A new question costs (110 + 114) / 2 = 112. The fixed part is 136 - 2.1 x 20 - 112 / 2 = 38."""
    fixed, question, price = fit_price.fit([(10, 0, 60.0), (30, 0, 100.0), (10, 1, 170.0), (30, 1, 214.0)])
    assert (fixed, question, price) == (pytest.approx(38.0), pytest.approx(112.0), pytest.approx(2.1))


def test_the_standard_errors_by_hand():
    """The four batches of the test above. Each lies 1 ms from the fit, so the squares sum to 4, with 4 - 3 = 1 degree of freedom.
    Positions: the squared distances from the mean 20 sum to 400, so the error is sqrt(4 / 400) = 0.1. New questions: distances of 0.5,
    sum of squares 1, error sqrt(4 / 1) = 2. Fixed part: sqrt(4 x (1 / 4 + 20^2 / 400 + 0.5^2 / 1)) = sqrt(6). The times lie
    -76, -36, 34 and 78 from their mean 136, with squares that sum to 14312."""
    batches = [(10, 0, 60.0), (30, 0, 100.0), (10, 1, 170.0), (30, 1, 214.0)]
    errors, explained = fit_price.quality(batches, fit_price.fit(batches))
    assert errors == (pytest.approx(6 ** 0.5), pytest.approx(2.0), pytest.approx(0.1))
    assert explained == pytest.approx(1 - 4 / 14312)


def test_the_error_of_the_difference_of_the_fixed_parts(tmp_path, capsys, monkeypatch):
    """Errors of 3 and 4 ms give 5 ms. The values of the package are exact, so its own errors are 0."""
    package = str(_smoke_package(tmp_path / "p.tar.gz"))
    assert fit_price.main([package]) == 0
    assert "difference +30.0 ms with a standard error of 0.0 ms" in capsys.readouterr().out
    monkeypatch.setattr(fit_price, "quality", lambda batches, solution: ((3.0 if solution[0] > 60 else 4.0, 1.0, 0.1), 0.9))
    assert fit_price.main([package]) == 0
    out = capsys.readouterr().out
    assert "standard errors: 3.0, 1.0 and 0.100 ms" in out and "standard errors: 4.0, 1.0 and 0.100 ms" in out
    assert "difference +30.0 ms with a standard error of 5.0 ms" in out


def test_the_reading_of_a_new_article_is_not_part_of_the_price():
    """T = 40 + 100 new + 2 positions, and large batches hold a new question more often. Positions alone would give
    (500 / 3 - 280 / 3) / 20 = 3.667."""
    batches = [(10, 0, 60.0)] * 2 + [(30, 1, 200.0)] * 2 + [(10, 1, 160.0), (30, 0, 100.0)]
    assert fit_price.fit(batches)[2] == pytest.approx(2.0)
    assert fit_price.positions_only(batches)[1] == pytest.approx(11 / 3)


@pytest.mark.parametrize("batches", [
    [(10, 0, 60.0)] * 9, [(10, 0, 60.0), (30, 1, 200.0)] * 9, [(10, 0, 100.0), (30, 0, 60.0), (10, 1, 200.0), (30, 1, 160.0)]])
def test_a_fit_without_a_clear_positive_price_stops(batches):
    """All batches alike, positions and new questions that move together, and a price below 0."""
    with pytest.raises(fit_price.NoFit):
        fit_price.fit(batches)


def _rounds_of_batches(batches, run=0):
    """Rounds of (requests, positions, new questions, ms). A client of a new question starts sample <n>."""
    rows, sample, count = [], {}, {}
    start = 15000.0
    for number, (requests, positions, new, ms) in enumerate(batches):
        for k in range(requests):
            if k < new or k not in sample:
                sample[k] = sample.get(k, -1) + 1
            count[k] = count.get(k, -1) + 1
            rows.append({"client_id": k, "sample_id": f"{run:02x}{k:03x}{sample[k]:05x}", "round_id": count[k],
                         "verification_batch_id": number, "verification_batch_token_cost": positions,
                         "verification_batch_service_ms": ms, "verification_batch_measured_service_ms": ms + 7.0,
                         "batch_start_ms": start, "verify_finish_ms": start + ms, "experiment_warmup_end_ms": 15000.0,
                         "experiment_measurement_end_ms": 75000.0, "wall_clock_time_ms": 100.0 * number})
        start += ms
    return pd.DataFrame(rows)


def test_batches_are_read_from_the_rounds():
    """Three batches. In the first all clients start a question, in the last one does. The last ends after the window."""
    df = _rounds_of_batches([(2, 6, 0, 100.0), (2, 4, 0, 50.0), (2, 5, 1, 80.0)])
    assert fit_price.batches_of(df) == [(6, 2, 100.0), (4, 0, 50.0), (5, 1, 80.0)]
    df["experiment_measurement_end_ms"] = 15229.0
    assert fit_price.batches_of(df) == [(6, 2, 100.0), (4, 0, 50.0)]
    df["experiment_warmup_end_ms"] = 15001.0
    assert fit_price.batches_of(df) == [(4, 0, 50.0)]
    assert fit_price.batches_of(df.sample(frac=1.0, random_state=1)) == [(4, 0, 50.0)]   # the order of the rows does not count


def _smoke_package(path, tags=SMOKE_TAGS, sanity="problems=none\nexit=0\ntree_clean=yes\n", count=60, only=None):
    """CNN/DailyMail: T = 75 + 130 new + 3.874 positions, exactly. GSM8K: 45 + 15 new + 1.8 positions. The added controller has times
    that fit neither. sanity and count are those of the run named by only, or of all runs."""
    shapes = [(8, 8 + 8 * (k % 4), int(k % 5 == 0)) for k in range(200)]
    with tarfile.open(path, "w:gz") as tar:
        for run, tag in enumerate(sorted(tags)):
            c0, new_ms, ms = (500.0, 0.0, 9.0) if ADD in tag else (75.0, 130.0, 3.874) if "_cnn" in tag else (45.0, 15.0, 1.8)
            mine = only is None or tag == only
            full = [(m, p, new, c0 + new_ms * (m if k == 0 else new) + ms * p)
                    for k, (m, p, new) in enumerate(shapes[:count if mine else 60])]
            files = {"rounds_reduced.csv.gz": gzip.compress(_rounds_of_batches(full, run).to_csv(index=False).encode()),
                     "sanity.txt": f"tag={tag}\n{sanity if mine else 'problems=none' + chr(10) + 'exit=0' + chr(10) + 'tree_clean=yes'}".encode(),
                     "run.meta": b"start_epoch=1000\nend_epoch=1306\n", "summary.json": b'{"goodput": 1}'}
            for name, content in files.items():
                member = tarfile.TarInfo(f"s8_{SMOKE}_all/{tag}/{name}")
                member.size = len(content)
                tar.addfile(member, io.BytesIO(content))
    return path


def test_the_two_fits_of_a_smoke_package(tmp_path, capsys):
    """240 batches of four runs for each dataset; the added controller is in neither. Of the 306 s of a run, the last round came 5.9 s
    after the start of the simulator, so a run of 150 s in place of 75 s takes about 306 + 5.9 = 311.9 s = 5.2 min.
    3.874 / 1.8 = 2.15."""
    assert fit_price.main([str(_smoke_package(tmp_path / "p.tar.gz"))]) == 0
    out = capsys.readouterr().out
    assert "cnn_dailymail: 240 batches of 4 runs\n  batch time = 75.0 + 130.0 x new questions + 3.874 x positions" in out
    assert "gsm8k: 240 batches of 4 runs\n  batch time = 45.0 + 15.0 x new questions + 1.800 x positions" in out
    assert "fixed part of a batch: 75.0 against 45.0 ms, difference +30.0 ms" in out
    assert "time per position: 3.874 against 1.800 ms, ratio 2.15" in out
    assert len(re.findall(r"5\.1 min, about 5\.2 min with the full window", out)) == 9
    assert not re.search(r"goodput|tokens/s|rate|floor", out)


def test_the_fit_changes_nothing_in_the_kit():
    """It is a check: no constant of the kit takes its value, and it prints no line to copy into one."""
    assert not [name for name in vars(kc) if "PRICE" in name] and "fitprice" not in kc.VARIANTS
    assert "s8_common.py" not in (KIT / "fit_price.py").read_text(encoding="utf-8")


ONE_CNN, ONE_GSM8K = "fanout_fcfs_depth0_n64_sync_cnn_s4000", "fanout_fcfs_depth0_n64_sync_s4000"


@pytest.mark.parametrize("change, name, message", [
    ({"tags": SMOKE_TAGS - {ONE_CNN}}, "cnn_dailymail", f"{ONE_CNN} is not in the package"),
    ({"tags": SMOKE_TAGS - {ONE_GSM8K}}, "gsm8k", f"{ONE_GSM8K} is not in the package"),
    ({"only": ONE_CNN, "sanity": "problems=run.log missing\nexit=0\ntree_clean=yes\n"}, "cnn_dailymail", "problems is run.log missing"),
    ({"only": ONE_GSM8K, "sanity": "problems=none\nexit=1\ntree_clean=yes\n"}, "gsm8k", "exit is 1"),
    ({"only": ONE_CNN, "sanity": "problems=none\nexit=0\ntree_clean=no\n"}, "cnn_dailymail", "tree_clean is no"),
])
def test_a_dataset_without_its_four_runs_has_no_fit(tmp_path, capsys, change, name, message):
    """The other dataset is printed all the same, but there is no comparison, and the exit code says so."""
    assert fit_price.main([str(_smoke_package(tmp_path / "p.tar.gz", **change))]) == 1
    out = capsys.readouterr()
    other, = {"cnn_dailymail", "gsm8k"} - {name}
    assert out.err.startswith(f"!! {name}: no fit: ") and message in out.err and out.err.count("no fit") == 1
    assert f"{other}: 240 batches of 4 runs" in out.out and f"{name}: " not in out.out and " against " not in out.out


def test_the_added_controller_does_not_hold_up_the_fits(tmp_path, capsys):
    for k, change in enumerate(({"tags": SMOKE_TAGS - {ADDED_SMOKE}}, {"only": ADDED_SMOKE, "sanity": "problems=none\nexit=1\n"})):
        assert fit_price.main([str(_smoke_package(tmp_path / f"{k}.tar.gz", **change))]) == 0
        out = capsys.readouterr().out
        assert "ratio 2.15" in out and ADDED_SMOKE in out   # named under the wall times, with what is wrong


def test_too_few_batches_and_a_wrong_package(tmp_path, capsys):
    assert fit_price.main([str(_smoke_package(tmp_path / "a.tar.gz", count=20))]) == 1
    assert capsys.readouterr().err.count("80 batches, at least 100 are needed") == 2
    assert fit_price.main([str(_smoke_package(tmp_path / "b.tar.gz", tags=SMOKE_TAGS | {"fanout_lag_n64_sync_cap20_cnn_s4001"}))]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "not runs of s13_cnn_smoke: fanout_lag_n64_sync_cap20_cnn_s4001" in out.err
    assert fit_price.main([str(tmp_path / "missing.tar.gz")]) == 1


# --- preflight -----------------------------------------------------------------------------------------------------------------

ADDED, LAG_GSM8K = ADDED_SMOKE, "fanout_lag_n64_sync_cap20_s4000"
LAG, TARGET_ONLY, LIFT = ("fanout_lag_n64_sync_cap20_cnn_s4000", "fanout_fcfs_depth0_n64_sync_cnn_s4000",
                          "fanout_lift_n64_sync_cnn_gsm8kset_x5.1_s4000")


@pytest.mark.parametrize("tag, edits, message", [
    (LAG, [("dataset.name=cnn_dailymail", "dataset.name=gsm8k")], "dataset.name = 'gsm8k', expected 'cnn_dailymail'"),
    (LAG, [("dataset.split=test", "dataset.split=validation")], "dataset.split = 'validation', expected 'test'"),
    (LAG, [("max_article_chars=12000", "max_article_chars=6000")], "dataset.max_article_chars = 6000, expected 12000"),
    (LAG, [("max_new_tokens=96", "max_new_tokens=160")], "dataset.max_new_tokens = 160, expected 96"),
    (LAG, [("dataset.streaming=false", "dataset.streaming=true")], "dataset.streaming = True, expected False"),
    (LAG, [("--set dataset.streaming=false ", "")], "dataset.streaming = '<absent>', expected False"),
    (LAG, [("_cnn_", "_")], "dataset.name = 'cnn_dailymail', expected 'gsm8k'"),   # the tag of the run with the other dataset
    (LAG, [("wait_for_all_drafts=true", "wait_for_all_drafts=false")], "wait_for_all_drafts = False, expected True"),
    (LAG, [("surplus_cap=20.0", "surplus_cap=40.0")], "controller.lag_rule_surplus_cap = 40.0, expected 20.0"),
    (LAG, [("--tag ", "--set verification_batching.theta_f_fixed_ms=3.0 --tag ")], "theta_f_fixed_ms = 3.0"),
    (LAG, [("4000", "4001")], f"_s4001 is not a run of stage {SMOKE}"),
    (LAG, [("--warmup-seconds 15", "--warmup-seconds 30")], "experiment.warmup_seconds = 30.0, expected 15.0"),
    (TARGET_ONLY, [("fixed_gamma=0", "fixed_gamma=1")], "controller.fixed_gamma = 1, expected 0"),
    (TARGET_ONLY, [("scheduler=fcfs", "scheduler=capacity_knapsack")], "verification_batching.scheduler = 'capacity_knapsack', expected 'fcfs'"),
    (LIFT, [("--cells 5.1:", "--cells 6.885:")], "simulation.min_interactivity_tps = 6.885, expected 5.1"),
    (LAG_GSM8K, [("--tag ", "--set dataset.name=cnn_dailymail --tag ")], "dataset.name = 'cnn_dailymail', expected 'gsm8k'"),
    (LAG, [("--tag ", "--set controller.stall_repair=true --tag ")], "controller.stall_repair = True"),
    (ADDED, [("reaction=0.3", "reaction=0.5")], "controller.lag_rule_depth_form.reaction = 0.5, expected 0.3"),
    (ADDED, [("reaction=0.3", "reaction=round")], "controller.lag_rule_depth_form.reaction = 'round', expected 0.3"),
    (ADDED, [("half_round=true", "half_round=false")], "controller.lag_rule_depth_form.half_round = False, expected True"),
    (ADDED, [("--set controller.lag_rule_first_requests=true ", "")], "controller.lag_rule_first_requests = '<absent>', expected True"),
    (ADDED, [("stall_repair=true", "stall_repair=1")], "controller.stall_repair = 1, expected True"),
    (ADDED, [("fixed_ms=45.72", "fixed_ms=42")], "controller.lag_rule_price_profile.fixed_ms = 42, expected 45.72"),
    (ADDED, [("per_position_ms=1.701", "per_position_ms=2.15")], "controller.lag_rule_price_profile.per_position_ms = 2.15, expected 1.701"),
    (ADDED, [(f"_{ADD}_", "_ratio_")], f"is not a run of stage {SMOKE}"),
    (ADDED, [(f"_{ADD}_", "_first_ratio_")], "unknown combination first + ratio: a run has one of k0.3half, k0.15half, k0.6half, first, order, shared, stallfix, ratio, natratio, shorten, add-"),
    (ADDED, [(f"_{ADD}_", f"_{ADD}_ratio_")], f"unknown combination {ADD} + ratio"),
    (ADDED, [(f"_{ADD}_", "_add-first-ratio_")], "does not follow <mode>_<arm>"),
])
def test_preflight_refuses_a_wrong_line(kit, tag, edits, message):
    script = kit()
    lists = script.lists
    path, = (p for p in lists.glob(f"{SMOKE}_*.txt") if f"--tag {tag} " in p.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    at, = (i for i, line in enumerate(lines) if f"--tag {tag} " in line)
    for old, new in edits:
        assert old in lines[at], old
        lines[at] = lines[at].replace(old, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = _check(script, SMOKE)
    assert r.returncode == 1 and message in r.stdout, r.stdout


WORDS = " ".join(f"--set {key}={str(value).lower() if isinstance(value, bool) else value}" for key, value in DATASET.items()
                 if key not in ("dataset.shuffle", "dataset.seed"))


@pytest.mark.parametrize("name, edits, message", [
    ("s11_g2_fanout64_1A.txt", [("--tag ", f"{WORDS} --tag ")], "dataset.name = 'cnn_dailymail'"),
    ("s11_g2_fanout64_1A.txt", [("--tag ", f"{WORDS} --tag "), ("_sync_", "_sync_cnn_")], "is not a run of stage s11_g2_fanout64"),
    ("s12_depths_fanout_1A.txt", [("--tag ", f"{WORDS} --tag ")], "dataset.name = 'cnn_dailymail', expected 'gsm8k'"),
    ("loadsweep_1A.txt", [("--tag ", f"{WORDS} --tag ")], "dataset.name = 'cnn_dailymail'"),
    ("wisp_fanout_mid_load_1A.txt", [("--tag ", f"{WORDS} --tag ")], "dataset.name = 'cnn_dailymail'"),
])
def test_the_dataset_stays_out_of_every_other_stage(tmp_path, name, edits, message):
    def edit(line):
        for old, new in edits:
            assert old in line, old
            line = line.replace(old, new)
        return line
    r = tk.run_preflight("--split-rows", ROWS, "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(tk._lists_with(tmp_path, name, edit)))
    assert r.returncode == 1 and message in r.stdout, r.stdout


@pytest.mark.parametrize("rows, code, message", [
    (ROWS, 0, "PREFLIGHT OK (9 runs)"),
    ("train=7473,test=1319", 1, "no row count for split 'cnn_dailymail/test'"),
    ("train=7473,test=11490,cnn_dailymail/test=1279", 1, "catalog of 1280 prompts, split cnn_dailymail/test has 1279"),
    ("test=1279,cnn_dailymail/test=11490", 1, "catalog of 1280 prompts, split test has 1279"),
    ("test=1280,cnn_dailymail/test=1280", 0, "PREFLIGHT OK (9 runs)"),
])
def test_the_two_test_splits_have_counts_of_their_own(kit, rows, code, message):
    r = kit()("preflight.py", "--split-rows", rows, "--stage", SMOKE)
    assert r.returncode == code and message in r.stdout, r.stdout


def test_the_count_of_gsm8k_does_not_come_from_the_other_dataset():
    r = tk.run_preflight("--split-rows", "cnn_dailymail/test=11490", "--stage", "s12_depths_fanout")
    assert r.returncode == 1 and "no row count for split 'test'" in r.stdout


class _Table(list):
    """What load_dataset returns, as far as the loader uses it."""
    def shuffle(self, seed, **unknown):
        if unknown:
            raise TypeError("a table in memory has no buffer")
        rows = list(self)
        __import__("random").Random(seed).shuffle(rows)
        return _Table(rows)


def _articles(count):
    """Ids of forty hexadecimal digits, as in the dataset. The texts hold quotes, commas and every kind of line end."""
    return _Table({"id": f"{k * 7919:040x}", "article": f'(CNN) -- "Text {k}", he said,\r\nthen\rleft.\n\n\u201cEnd\u201d ' + "x" * (k % 7),
                   "highlights": "h"} for k in range(count))


@pytest.fixture
def cache(monkeypatch):
    """The dataset cache of the login node, with the splits that a test puts into it. calls: what was asked of it."""
    held, calls = {}, []

    def load_dataset(path, name, *, split, streaming, cache_dir, download_config):
        calls.append((path, name, split, streaming))
        if (path, split) not in held:
            raise FileNotFoundError(f"offline: {path} {split}")
        return held[path, split]
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset, DownloadConfig=lambda **k: k))
    monkeypatch.syspath_prepend(str(REPO / "legacy/src"))
    import edge_specsim.dataset as dataset
    monkeypatch.setattr(dataset.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(pf, "weights_problem", lambda model, folder: None)
    monkeypatch.setattr(pf, "missing_options", lambda words: [])   # the program is not what these tests are about
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return held, calls


@pytest.mark.parametrize("count, code, message", [(1280, 0, "PREFLIGHT OK (9 runs)"), (1279, 1, "split cnn_dailymail/test has 1279")])
def test_preflight_reads_the_split_from_the_cache(cache, capsys, count, code, message):
    held, calls = cache
    held["abisee/cnn_dailymail", "test"] = _articles(count)
    held["openai/gsm8k", "test"] = _Table({"question": "q", "answer": "a"} for _ in range(5000))
    assert pf.main(["--stage", SMOKE]) == code
    assert message in capsys.readouterr().out
    assert calls == [("abisee/cnn_dailymail", "3.0.0", "test", False), ("openai/gsm8k", "main", "test", False)]   # each read once


def test_preflight_stops_if_the_split_is_not_in_the_cache(cache, capsys):
    held, calls = cache
    held["openai/gsm8k", "test"] = _Table({"question": "q", "answer": "a"} for _ in range(5000))
    assert pf.main(["--stage", SMOKE]) == 1
    out = capsys.readouterr().out
    assert out.count("Failed to load dataset path='abisee/cnn_dailymail'") == 5   # its five runs
    assert len([call for call in calls if call[0] == "abisee/cnn_dailymail"]) == 5   # the five attempts of the loader, once and not for every run


def test_preflight_looks_for_the_weights_of_both_models(cache, capsys, monkeypatch):
    held, _ = cache
    held["abisee/cnn_dailymail", "test"] = _articles(1280)
    held["openai/gsm8k", "test"] = _Table({"question": "q", "answer": "a"} for _ in range(1319))
    asked = []
    monkeypatch.setattr(pf, "weights_problem", lambda model, folder: asked.append(model) or (f"{model} not found" if "1.5B" in model else None))
    assert pf.main(["--stage", SMOKE]) == 1
    assert asked == ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
    assert "weights of Qwen/Qwen2.5-1.5B-Instruct not found" in capsys.readouterr().out


@pytest.mark.parametrize("value", [None, "0"])
def test_preflight_proves_nothing_with_a_network(cache, capsys, monkeypatch, value):
    """With a network the loader could fetch the split on the login node, and the jobs would still not find it."""
    held, _ = cache
    held["abisee/cnn_dailymail", "test"] = _articles(1280)
    monkeypatch.delenv("HF_HUB_OFFLINE") if value is None else monkeypatch.setenv("HF_HUB_OFFLINE", value)
    assert pf.main(["--stage", SMOKE]) == 1
    assert "HF_HUB_OFFLINE" in capsys.readouterr().out


# --- packaging -----------------------------------------------------------------------------------------------------------------

def test_the_catalog_holds_the_place_of_every_article(cache):
    held, _ = cache
    held["abisee/cnn_dailymail", "test"] = _articles(30)
    settings = {"name": "cnn_dailymail", "split": "test", "streaming": False, "max_article_chars": 12000, "max_new_tokens": 96}
    catalog = pr.load_catalog(settings, 20)
    from edge_specsim.dataset import load_samples
    samples = load_samples({**settings, "num_questions": 20})
    assert list(catalog) == [s.prompt for s in samples] and catalog.positions == {s.sample_id: k for k, s in enumerate(samples)}
    rows = pd.DataFrame({"sample_id": [s.sample_id for s in samples], "prompt": [s.prompt for s in samples]})
    assert pr.prompt_mismatch_rows(rows, catalog) == 0
    rows.loc[3, "prompt"] = rows.loc[4, "prompt"]             # the text of another article
    rows.loc[7, "sample_id"] = "f" * 40                      # an article that is not in the catalog
    assert pr.prompt_mismatch_rows(rows, catalog) == 2
    held["abisee/cnn_dailymail", "test"] = _Table([held["abisee/cnn_dailymail", "test"][0]] * 30)
    with pytest.raises(ValueError, match="twice"):
        pr.load_catalog(settings, 20)


def test_the_catalog_of_gsm8k_is_a_plain_list(cache):
    held, _ = cache
    held["openai/gsm8k", "test"] = _Table({"question": f"q{k}", "answer": "a"} for k in range(30))
    for settings in ({"name": "gsm8k", "split": "test"}, {"split": "test"}):   # gsm8k is the default of the loader
        catalog = pr.load_catalog(settings, 20)
        assert type(catalog) is list and len(catalog) == 20


def population_of(rounds, cfg, folder):
    """A population file with the standard clients of these rounds, as the usual file has them: three decimals."""
    first = rounds.groupby("client_id", as_index=False).first()
    _, factors = pr.client_settings(cfg)
    path = folder / "population.csv"
    pd.DataFrame({"client_id": first["client_id"], "rtt": first["rtt_ms"].round(3), "dfix": first["draft_fixed_latency_ms"].round(3),
                  "tau_d": [round(1000.0 / speed * (factors[client] if factors else 1.0), 3)
                            for client, speed in zip(first["client_id"], first["draft_tokens_per_second"])]}).to_csv(path, index=False)
    return path


def _run_and_pack(sim, monkeypatch, tmp_path, stage, line):
    """One list line with made-up models and articles, through the simulator and the packager: (package, tag, raw rounds file)."""
    tag = _tag(line)
    stages, lists, outdir = tk._fake_stage(tmp_path, stage, [tag])
    stages.write_text(stages.read_text().replace(" native ", " fanout "), encoding="utf-8")
    raw = outdir / "runs" / tag / "raw"
    cfg = crc.config_of_line("fanout", line)
    cfg["simulation"]["output_csv"] = str(raw / "label.csv")
    import edge_specsim.dataset as dataset
    monkeypatch.setattr(tk, "_FakeTarget", type("Fanout", (tk._FakeTarget,), {"verify_mode": "prefix_fanout"}))
    setattr_, dump, window = monkeypatch.setattr, yaml.safe_dump, dict(cfg["experiment"])

    def with_the_window_of_the_line(settings, *args, **kwargs):   # the helper of the older tests cuts every run to 22 s
        settings["experiment"].update(window)
        return dump(settings, *args, **kwargs)
    setattr_(tk.yaml, "safe_dump", with_the_window_of_the_line)
    monkeypatch.setattr = lambda owner, name, value: setattr_(owner, name, dataset.load_samples if name == "load_samples" else value)
    rounds = tk._simulate(sim, monkeypatch, tmp_path, cfg, "run", wall_clock=True, write=True)
    (raw / "label.yaml").write_text(yaml.safe_dump(tk._written_for(cfg, stage, tag)), encoding="utf-8")
    (outdir / "runs" / f"{tag}.log").write_text(f"Wrote {len(rounds)} records to label.csv\n", encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage(stage, outdir, dest, population_of(rounds, cfg, tmp_path), stages_file=stages, lists_dir=lists) == 0
    return tk._members(dest / f"s8_{stage}_all.tar.gz"), tag, raw / "label.csv"


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("tag, depths", [(LAG, None), (TARGET_ONLY, {0}), (LIFT, None)])
def test_a_run_through_the_simulator_and_the_packager(_simulator, monkeypatch, tmp_path, cache, tag, depths):  # noqa: F811
    """The settings of a shipped line: the run ends, the articles are those of the catalog, and sanity.txt names the dataset and the
    price that the controller was told."""
    held, _ = cache
    held["abisee/cnn_dailymail", "test"] = _articles(1400)
    stage, _, line = crc.line_of_tag(tag)
    assert stage == SMOKE
    members, _, raw = _run_and_pack(_simulator, monkeypatch, tmp_path, SMOKE, line)
    sanity = tk._sanity(members, tag, SMOKE)
    assert sanity["problems"] == "none" and sanity["rows_prompt_not_in_catalog"] == "0" and sanity["catalog_prompts"] == "1280"
    assert {key: sanity[key] for key in ("dataset", "split", "max_article_chars", "told_price_ms", "all_drafts_first")} == {
        "dataset": "cnn_dailymail", "split": "test", "max_article_chars": "12000", "told_price_ms": "2.15", "all_drafts_first": "True"}
    packed = tk._csv_rows(members[f"s8_{SMOKE}_all/{tag}/rounds_reduced.csv.gz"])
    with raw.open(newline="", encoding="utf-8") as handle:
        assert len(packed) == len(list(csv.DictReader(handle))) > 300
    assert set(fit_price.COLUMNS) <= set(packed[0])
    if depths is not None:
        assert {int(row["gamma"]) for row in packed} == depths
        assert sanity["static_depth"] == "0" and sanity["static_rounds_not_fixed_depth_or_last_round_cut"] == "0"


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.skipif(bool(MISSING), reason=f"the program of this repository does not read {', '.join(MISSING)}")
def test_a_run_of_the_added_controller_through_the_simulator_and_the_packager(_simulator, monkeypatch, tmp_path, cache):  # noqa: F811
    """The settings of the shipped line are accepted by the program, all parts are reported as on, and their columns are packed."""
    held, _ = cache
    held["abisee/cnn_dailymail", "test"] = _articles(1400)
    members, tag, _ = _run_and_pack(_simulator, monkeypatch, tmp_path, SMOKE, crc.line_of_tag(ADDED)[2])
    sanity = tk._sanity(members, tag, SMOKE)
    assert {key: sanity[key] for key in ("problems", "missing_columns", "depth_form", "first_requests", "stall_repair", "price_profile")} == {
        "problems": "none", "missing_columns": "none", "depth_form": "reaction 0.3, half_round True", "first_requests": "True",
        "stall_repair": "True", "price_profile": "fixed_ms 45.72, per_request_ms 0.0, per_position_ms 1.701"}
    packed = tk._csv_rows(members[f"s8_{SMOKE}_all/{tag}/rounds_reduced.csv.gz"])
    assert len(packed) > 300 and {row["lag_form_reaction"] for row in packed} == {"0.3"}
    assert len({row["lag_price_ratio"] for row in packed}) > 5


@pytest.mark.usefixtures("legacy_path")
def test_a_run_on_gsm8k_through_the_simulator_and_the_packager(_simulator, monkeypatch, tmp_path, cache):  # noqa: F811
    held, _ = cache
    held["openai/gsm8k", "test"] = _Table({"question": f"q{k}", "answer": "a"} for k in range(1319))
    members, tag, _ = _run_and_pack(_simulator, monkeypatch, tmp_path, SMOKE, crc.line_of_tag(LAG_GSM8K, SMOKE)[2])
    sanity = tk._sanity(members, tag, SMOKE)
    assert sanity["problems"] == "none" and sanity["rows_prompt_not_in_catalog"] == "0" and sanity["catalog_prompts"] == "1280"
    assert not {"dataset", "depth_form", "price_profile"} & set(sanity) and sanity["split"] == "test"
    packed = tk._csv_rows(members[f"s8_{SMOKE}_all/{tag}/rounds_reduced.csv.gz"])
    assert set(fit_price.COLUMNS) <= set(packed[0]) and "lag_price_ratio" not in packed[0]


def test_the_loader_cuts_no_article_of_the_split(cache):
    """The longest article of the split has 11991 characters. It reaches the prompt whole, and a longer one is cut at 12000. The packager
    cannot see a wrong cut, because its catalog comes from the same loader."""
    held, _ = cache
    before = "Summarize the following news article faithfully and concisely. Do not add facts that are absent from the article.\n\nArticle:\n"
    after = "\n\nSummary:"
    texts = ["Start." + "a" * 11979 + " End..", "b" * 12001]
    held["abisee/cnn_dailymail", "test"] = _Table({"id": f"{k:040x}", "article": text, "highlights": "h"} for k, text in enumerate(texts))
    settings = {key.removeprefix("dataset."): value for key, value in _settings(kc.read_list(kc.LISTS_DIR / f"{SMOKE}_1A.txt")[0]).items()
                if key.startswith("dataset.")}
    assert len(texts[0]) == 11991 and settings["max_article_chars"] == 12000
    from edge_specsim.dataset import load_samples
    prompts = {s.sample_id: s.prompt for s in load_samples({**settings, "num_questions": 2})}
    assert prompts == {f"{0:040x}": before + texts[0] + after, f"{1:040x}": before + "b" * 12000 + after}
    assert sorted(pr.load_catalog(settings, 2)) == sorted(prompts.values())


def test_the_sanity_file_of_a_run_on_gsm8k_has_no_new_line(tmp_path):
    tag = "native_static_depth4_n64_tail5_s1"
    _, dest = tk._package(tmp_path, "tailscan", [tag])
    sanity = tk._sanity(tk._members(dest / "s8_tailscan_all.tar.gz"), tag, "tailscan")
    assert not {"dataset", "max_article_chars", "told_price_ms"} & set(sanity)


# --- arms that can change --------------------------------------------------------------------------------------------------------

def test_windowed_fairness_is_off_and_can_be_turned_on(kit):
    assert kc.CNN_WINDOWED_FAIRNESS is False and not any("beta1" in tag for tag in kc.STAGE_TAGS[EVAL])
    script = kit(CNN_WINDOWED_FAIRNESS="True")
    lines = {_tag(line): line for lines in _lines(script.lists, EVAL).values() for line in lines}
    assert set(lines) == EVAL_TAGS | WINDOWED
    assert {len(lines) for lines in _lines(script.lists, EVAL).values()} <= {5, 6, 7}
    r = _check(script)
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (60 runs)"], r.stdout
    have = _settings(lines["fanout_beta1_n48_sync_betatuned_cnn_gsm8kset_s4001"])
    expected = {**DATASET, "controller.beta_fair_ra": True, "controller.beta_fair_scale": 600000.0,
                "controller.beta_fair_rate_window_ms": 60000.0, "controller.beta_fair_alpha_age": 0.1,
                "verification_batching.theta_f_fixed_ms": 2.15, "verification_batching.wait_for_all_drafts": True}
    assert {key: have.get(key) for key in expected} == expected


def test_the_arm_of_the_main_controller_is_set_at_one_place(kit):
    """Another rule for the main controller: one constant changes it in both stages, with and without the added parts."""
    script = kit(CNN_MAIN_ARM='S12Arm("lag", ("sync", "cap20", "holdnever"))')
    for stage, runs in ((SMOKE, 9), (EVAL, 50)):
        r = _check(script, stage)
        assert r.returncode == 0 and r.stdout.splitlines() == [f"PREFLIGHT OK ({runs} runs)"], r.stdout
    lag = [line for stage in (SMOKE, EVAL) for lines in _lines(script.lists, stage).values() for line in lines if "fanout_lag_" in line]
    assert len(lag) == 25 and all("_sync_cap20_holdnever_" in line and "lag_rule_hold_back_mode=never" in line for line in lag)


# --- README --------------------------------------------------------------------------------------------------------------------

README = "## Eight stages, each on its own"     # of the branch s13-wait: its counts are those of its own worktree
NOW = ("s13_stall", "s13_trace", "s13_rtt200", EVAL, "s13_mixed", "s13_steady", kc.SHORTEN_SMOKE, "s13_light")   # in the order of the README
STARTED = (kc.SHORTEN_SMOKE, "s13_light")   # the ones that may be started from this commit


def _readme_commands():
    return [line.split("   #")[0].strip() for block in tk._readme_section(README).split("```")[1::2]
            for line in block.removeprefix("bash\n").splitlines()]


def test_the_readme_of_s13_wait_starts_with_its_stages():
    text = (KIT / "README.md").read_text(encoding="utf-8")
    head = "\n## README of the branch `s13-wait`\n"
    assert text.count(head) == 1
    before, opening = text[text.index(head):text.index(f"\n{README}\n")].split("This branch, `s13-wait`, ")
    assert set(re.findall(r"`(s13_\w+)`", before)) == {stage for stage in tk.CLOSED if stage.startswith("s13_")}
    assert re.findall(r"`(s\d+_\w+)`", opening) == list(NOW)
    assert "178 runs in 21 jobs" in opening and sum(len(kc.PLANNED_RUNS[stage]) for stage in NOW) == 178
    assert sum(len(kc.JOB_SEEDS[stage]) for stage in NOW) == 21
    assert sum(len(kc.PLANNED_RUNS[stage]) for stage in STARTED) == 12 and sum(len(kc.JOB_SEEDS[stage]) for stage in STARTED) == 2


def test_the_readme_gives_the_steps_in_order():
    env = "bash scripts/s8/python_env_s8.sh scripts/s8/"
    commands = [line for line in _readme_commands() if line.startswith(("bash ", "python3 ", "git "))]
    assert commands == [
        "git fetch origin", "git worktree add <new worktree> <commit named in the message>", "git rev-parse --short=7 HEAD", "git status --short",
        f"{env}preflight.py --split-rows {ROWS}",
        """bash scripts/s8/python_env_s8.sh -c 'import os; os.environ["HF_HUB_OFFLINE"]="0"; from datasets import load_dataset; """
        """load_dataset("abisee/cnn_dailymail","3.0.0",split="test")'""",
        *(f"bash scripts/s8/submit_s8.sh {stage} go" for stage in STARTED),
        f'{env}check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${{st}}_overlap.txt"; echo "overlap exit=$?"',
        f'{env}package_runs.py "$st" --dest "$P" --population <population file>']
    text = tk._readme_section(README)
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["911", *(str(len(kc.PLANNED_RUNS[stage])) for stage in STARTED)]
    assert "Only `s13_shorten_smoke` and `s13_light` are started from this commit. The other six stages are in the tree, but please do not submit them from here" in text
    for stage in STARTED:
        assert re.search(rf"submit_s8.sh {stage} go .*then {len(kc.JOB_SEEDS[stage])} jobs?,", text)


def test_the_readme_names_every_run_and_explains_its_words():
    text = tk._readme_section(README)
    runs = text.index("### 6. The runs")
    table = [line for line in text[runs:text.index("### 7.")].splitlines() if line.startswith("|")]
    rows, named = [line for line in table if line.startswith("| `s13_")], []
    for line in rows:
        seeds = [int(seed) for seed in line.split("|")[3].split(" to ")]
        named += [f"{tag}_s{seed}" for tag in re.findall(r"`((?:fanout|native)_\S+)`", line) for seed in range(seeds[0], seeds[-1] + 1)]
        jobs = line.split("|")[2].strip()
        assert jobs in ("the same", str(len(kc.JOB_SEEDS[re.match(r"\| `(\w+)`", line)[1]])))
    assert sorted(named) == sorted(tag for stage in NOW for tag in kc.PLANNED_RUNS[stage])
    explained = {word for line in table if line not in rows for word in re.findall(r"`([^`]+)`", line.split("|")[1])}
    assert explained == {word for stage in NOW for _, arm in kc.PLANNED_RUNS[stage].values() for word in arm.words} - {"sync", "cap20", "gs600"}
