"""CPU tests of the s8 run kit: preflight, launcher, packaging, agreement alignment.

  uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zlib
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))

import compare_run_config as crc  # noqa: E402
import package_runs as pr  # noqa: E402
import paper_lists  # noqa: E402
import preflight as pf  # noqa: E402
import s12_lists  # noqa: E402
import s8_common as kc  # noqa: E402

PREFLIGHT = [sys.executable, str(KIT / "preflight.py")]
SHELL_SCRIPTS = ["seq_slots_s8.sh", "submit_s8.sh", "python_env_s8.sh"]
# words that must never appear as a field of sanity.txt (red line: layout only)
OUTCOME_WORDS = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted", "questions_done",
                 "questions_completed", "tokens_per", "throughput", "latency")
# Stages with gate repack: they ran already, and are only packed again, from the worktree where they ran.
PACKED_AGAIN = ("wisp_fanout_grid", "wisp_native_rest")
# Stages that ran already from an earlier commit, and stages that are not sent
RAN = ("s13_fanout_smoke", "s13_cnn_smoke", "s13_cnn_fanout", "s13_trace", "s13_rtt200", "s13_steady", "s13_stall", "s15_own", "s15_mixed_own", "s15_native_trace",
       "s15_steady", "s15_rtt200", "s15_trace", "s15_cnn", "s15_mixed")
CLOSED = (*RAN, "s13_mixed", "s13_shorten_smoke", "s13_light", "s15_native_steady")


def run_preflight(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(PREFLIGHT + list(args), capture_output=True, text=True, cwd=str(REPO),
                          env={**os.environ, **(env or {})}, check=False)


# --- preflight ---------------------------------------------------------------

# Preflight leaves out a stage with a part that the program does not read
S13_RUNS = {"s13_fanout_smoke": 4, "s13_cnn_smoke": 9, "s13_cnn_fanout": 50,
            "s13_trace": 20, "s13_rtt200": 20, "s13_mixed": 10, "s13_steady": 60, "s13_stall": 6, "s13_shorten_smoke": 2, "s13_light": 10}
S15_RUNS = {"s15_own": 100, "s15_mixed_own": 20, "s15_native_trace": 10, "s15_native_steady": 20,
            "s15_steady": 115, "s15_rtt200": 30, "s15_trace": 30, "s15_cnn": 18, "s15_mixed": 30}
# Without the two stages whose settings are not chosen yet: they have no runs, and preflight names them
S17_RUNS = {"s17_pilot": 2, "s17_answers": 2}
NOT_CHOSEN = ["s17_natural", "s17_light"]
WITH_ADDED_PARTS = sum(runs for stage, runs in S13_RUNS.items() if not pf.missing_options(
    {word for _, arm in kc.PLANNED_RUNS[stage].values() for word in arm.words}))


def _stages_all_go(tmp_path: Path) -> Path:
    """The shipped stage table with the gate go in place of repack, so that preflight checks those lines too."""
    path = tmp_path / "stages_all_go.txt"
    text = (KIT / "stages.txt").read_text(encoding="utf-8")
    assert text.count("  repack  ") == 3
    path.write_text(text.replace("  repack  ", "  go  "), encoding="utf-8")
    return path


def test_preflight_passes_on_every_shipped_list():
    """The stages that are only packed again are left out of the count, and so are those that the program cannot run yet."""
    r = run_preflight("--split-rows", "7473")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == f"PREFLIGHT OK ({720 + WITH_ADDED_PARTS + 373 + 4} runs)"


def test_lines_of_the_stages_packed_again_still_pass(tmp_path):
    """Their lines are those that ran: with the gate go, every check passes on them as before (720 + 87 + 12 runs)."""
    r = run_preflight("--split-rows", "train=7473,test=1319,cnn_dailymail/test=11490", "--stages-file", str(_stages_all_go(tmp_path)))
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == f"PREFLIGHT OK ({819 + WITH_ADDED_PARTS + 373 + 4} runs)"


def test_shipped_lists_follow_the_stage_table():
    jobs = kc.read_stages()
    tags = {}
    for job in jobs:
        for name in (job.list_a, job.list_b):
            if name:
                tags.setdefault(job.stage, []).extend(
                    kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / name))
    assert {s: len(t) for s, t in tags.items()} == {
        "smoke": 1, "agreement": 2, "tailcheck": 2, "loadsweep": 16, "fanout_batchlog": 6,
        "tailscan": 6, "depthpair_tight": 6, "depthloads_tight": 12, "pair2_agreement": 1, "pair2_batchtime": 8,
        "slower_devices": 18, "pair2_depths": 12, "pair2_curve_n16": 8, "pair2_depths_n32": 6, "pair2_curve_n32": 6,
        "wisp_fanout_high_load": 48, "wisp_native_n128": 21, "wisp_fanout_grid": 87, "wisp_native_rest": 12,
        "wisp_fanout_mid_load": 36, "wisp_fanout_wait": 36,
        "lag_fanout_smoke": 1, "lag_native_smoke": 1, "lag_fanout_eval": 66, "lag_native_eval": 21,
        "ra_fanout_smoke": 2, "ra_native_smoke": 1, "ra_core_fanout": 66, "ra_core_native": 64,
        "ra_wisp_diag": 12, "ra_fanout_dyn": 9,
        "s11_smoke": 4, "s11_core_native64": 25, "s11_core_fanout16": 20,
        "s11_dyn_fanout": 18, "s11_dyn_native": 18,
        "s11_gs_native128": 10, "s11_llama_ra": 12,
        "s11_dyn_native_cyc_smoke": 2, "s11_dyn_native_cyc": 18,
        "s11_g1_fanout40": 20, "s11_g2_fanout64": 15, "s11_g3_dynfair": 10,
        "s12_depths_fanout": 30, "s12_limits_native64": 24,
        **S13_RUNS, **S15_RUNS, **S17_RUNS, **dict.fromkeys(NOT_CHOSEN, 0)}
    assert sum(len(t) for s, t in tags.items() if s not in kc.PAPER_STAGES and s not in kc.LAG_STAGES and s not in kc.RA_STAGES and s not in kc.S11_STAGES) == 110 + 2   # s17_answers
    assert sum(len(t) for s, t in tags.items() if s in kc.LAG_STAGES) == 89
    assert sum(len(t) for s, t in tags.items() if s in kc.RA_STAGES) == 154
    assert sum(len(t) for s, t in tags.items() if s in kc.S11_STAGES) == 172 + 54 + 191 + 373 + 2   # s17_pilot
    assert sum(len(t) for s, t in tags.items() if s in kc.PAPER_STAGES) == 240
    assert tags["loadsweep"][0].endswith("_repeat")          # the repeat run opens list A
    first_b = kc.read_list(kc.LISTS_DIR / "loadsweep_1B.txt")[0]
    assert "_n56_" in kc.tag_of(kc.split_words(first_b))     # with a busy companion from the start
    for name in ("loadsweep_1A.txt", "loadsweep_1B.txt"):     # the long N = 96 runs start early in both
        order = [kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / name)]
        assert all(i < 3 for i, t in enumerate(order) if "_n96_" in t), order
        assert "_n8_" in order[-1], order                            # a short run ends each slot
    loads = sorted({int(kc.TAG_RE.match(t)["n"]) for t in tags["loadsweep"] if not t.endswith("_repeat")})
    assert loads == [8, 32, 48, 56, 96]
    assert sorted(int(kc.TAG_RE.match(t)["tail"]) for t in tags["tailcheck"]) == [8, 16]
    assert [g.gate for g in jobs if g.stage in ("smoke", "agreement", "tailcheck", *kc.LAG_SMOKE_STAGES, *kc.RA_SMOKE_STAGES, *kc.S11_SMOKE_STAGES)] == ["open"] * 10
    assert [(g.stage, g.gate) for g in jobs if g.stage in PACKED_AGAIN] == [
        ("wisp_fanout_grid", "repack"), ("wisp_fanout_grid", "repack"), ("wisp_native_rest", "repack")]
    assert all(g.gate == "go" for g in jobs if g.stage not in ("smoke", "agreement", "tailcheck", *kc.LAG_SMOKE_STAGES, *kc.RA_SMOKE_STAGES, *kc.S11_SMOKE_STAGES, *PACKED_AGAIN, *CLOSED))
    assert {g.stage for g in jobs if g.gate == "closed"} == set(CLOSED)


def test_dropped_common_flag_fails(tmp_path):
    src = (REPO / "scripts/s7/seq_slots_wt_native.sh").read_text(encoding="utf-8")
    flag = " --set verification_batching.causal_release_bound=true"
    assert flag in src
    doctored = tmp_path / "launcher.sh"
    doctored.write_text(src.replace(flag, ""), encoding="utf-8")
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck",
                      env={"S8_TEST": "1", "S8_NATIVE_LAUNCHER": str(doctored)})
    assert r.returncode == 1
    assert "verification_batching.causal_release_bound" in r.stdout


def _lists_with(tmp_path: Path, name: str, edit) -> Path:
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    path = lists / name
    lines = kc.read_list(path)
    lines[0] = edit(lines[0])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lists


BROKEN = {
    "a COMMON flag overridden": ("tailcheck_1A.txt", lambda s: s + " --set verification_batching.server_queue_work=none"),
    "old questions per client": ("tailcheck_1A.txt", lambda s: s.replace("questions_per_client=116", "questions_per_client=20")),
    "test split": ("tailcheck_1A.txt", lambda s: s.replace("dataset.split=train", "dataset.split=test")),
    "no full-catalog key": ("tailcheck_1A.txt", lambda s: s.replace(" --set simulation.require_full_catalog=true", "")),
    "wrong x": ("tailcheck_1A.txt", lambda s: s.replace("--cells 9.0:64", "--cells 9.5:64")),
    "tag and tail disagree": ("tailcheck_1A.txt", lambda s: s.replace("target_native_tail=8", "target_native_tail=16")),
    "three seeds on one line": ("tailcheck_1A.txt", lambda s: s.replace("--seeds 1", "--seeds 1,2,3")),
    "window changed": ("tailcheck_1A.txt", lambda s: s + " --measurement-seconds 60"),
    "tail too short for the depth": ("depthpair_tight_1B.txt",
                                     lambda s: s.replace("target_native_tail=9", "target_native_tail=8").replace("tail9", "tail8")),
    "depth outside the depth set": ("tailcheck_1A.txt",
                                    lambda s: s.replace("fixed_gamma=4", "fixed_gamma=8").replace("depth4", "depth8")),
    "scheduler changed": ("tailcheck_1A.txt", lambda s: s.replace("scheduler=capacity_knapsack", "scheduler=fcfs")),
    "out-dir in the line": ("tailcheck_1A.txt", lambda s: s + " --out-dir results/x"),
    "shell syntax in the line": ("tailcheck_1A.txt", lambda s: s + " $(true)"),
    "agreement prompt count": ("agreement_1A.txt", lambda s: s.replace("7424", "7000")),
    "pair2 agreement prompt count": ("pair2_agreement_1A.txt", lambda s: s.replace("7424", "7000")),
}


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_broken_line_fails(tmp_path, case):
    name, edit = BROKEN[case]
    stage = name.rsplit("_", 1)[0]
    lists = _lists_with(tmp_path, name, edit)
    r = run_preflight("--split-rows", "7473", "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1, case + "\n" + r.stdout
    assert "PREFLIGHT FAILED" in r.stdout


def _list_runs(name: str) -> list[dict]:
    """(depth, N, tail, depth set, seed, repeat) of every run of a shipped list, in order."""
    runs = []
    for line in kc.read_list(kc.LISTS_DIR / name):
        words = kc.split_words(line)
        m = kc.TAG_RE.match(kc.tag_of(words))
        runs.append({"depth": int(m["depth"]), "n": int(m["n"]), "tail": int(m["tail"]), "seed": int(m["seed"]),
                     "repeat": bool(m["repeat"]),
                     "set": [int(g) for g in kc.option_values(words, "--gamma-choices")[0].split(",")]})
    return runs


def test_tailscan_slot_table():
    """Static depth 4 at N = 64, seed 1; every tail runs once in each slot."""
    slot_a, slot_b = _list_runs("tailscan_1A.txt"), _list_runs("tailscan_1B.txt")
    assert [(r["tail"], r["repeat"]) for r in slot_a] == [(5, False), (9, False), (8, True)]
    assert [(r["tail"], r["repeat"]) for r in slot_b] == [(8, False), (5, True), (9, True)]
    assert all((r["depth"], r["n"], r["seed"], r["set"]) == (4, 64, 1, [0, 1, 2, 3, 4]) for r in slot_a + slot_b)


@pytest.mark.parametrize("prefix, n", [("depthpair_tight_1", 64), ("depthloads_tight_1", 16), ("depthloads_tight_2", 128)])
def test_tight_pairs_alternate_the_slot(prefix, n):
    """Depth 4 at tail 5 beside depth 8 at tail 9: depth 4 in slot A for seeds 1 and 3, in slot B for seed 2."""
    slot_a, slot_b = _list_runs(f"{prefix}A.txt"), _list_runs(f"{prefix}B.txt")
    assert [(r["seed"], r["depth"]) for r in slot_a] == [(1, 4), (2, 8), (3, 4)]
    assert [(r["seed"], r["depth"]) for r in slot_b] == [(1, 8), (2, 4), (3, 8)]
    for r in slot_a + slot_b:
        assert r["n"] == n and not r["repeat"]
        assert r["tail"] == r["depth"] + 1 and r["set"] == list(range(r["depth"] + 1))


WIDE = "--gamma-choices " + ",".join(map(str, kc.DEPTHS_WIDE)) + " "


@pytest.mark.parametrize("name, edit, message", [
    ("depthpair_tight_1A.txt",  # tail 8 is valid at depth 4, but not the shortest one
     lambda s: s.replace("target_native_tail=5", "target_native_tail=8").replace("tail5", "tail8"),
     "stage depthpair_tight runs at max depth 4 + 1"),
    ("depthloads_tight_2B.txt",
     lambda s: s.replace("target_native_tail=9", "target_native_tail=16").replace("tail9", "tail16"),
     "stage depthloads_tight runs at max depth 8 + 1"),
    ("depthpair_tight_1A.txt", lambda s: s.replace("--gamma-choices 0,1,2,3,4 ", WIDE),
     "a native static arm of depth 4 has 0 to 4"),
    ("tailscan_1B.txt", lambda s: s.replace("--gamma-choices 0,1,2,3,4 ", WIDE),
     "a native static arm of depth 4 has 0 to 4"),
    ("tailscan_1A.txt", lambda s: s.replace("target_native_tail=5", "target_native_tail=6").replace("tail5", "tail6"),
     "target_native_tail 6: (3, 5, 7, 8, 9, 16) only"),
    ("smoke_1A.txt", lambda s: s.replace("target_native_tail=16", "target_native_tail=9").replace("tail16", "tail9"),
     "target_native_tail 9 < max depth 12 + 1"),
])
def test_tail_and_depth_set_rules(tmp_path, name, edit, message):
    lists = _lists_with(tmp_path, name, edit)
    r = run_preflight("--split-rows", "7473", "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_stage_names_in_the_code_exist():
    stages = {j.stage for j in kc.read_stages()}
    assert set(kc.TIGHT_STAGES) <= pr.TOKEN_STAGES <= stages
    assert set(kc.PAPER_STAGES) <= stages and not set(kc.PAPER_STAGES) & pr.TOKEN_STAGES
    assert set(kc.STAGE_TAGS) == (
        {s for s in stages if s.startswith("pair2")} | {"slower_devices", "wisp_fanout_wait", "s17_answers"}
        | set(kc.LAG_STAGES) | set(kc.RA_STAGES) | set(kc.S11_STAGES)
    )


# --- the stages with the settings of the rows of the paper -----------------------

@pytest.mark.parametrize("prefix, mode, loads, all_arms", [
    ("wisp_fanout_high_load_1", "fanout", [64], True),
    ("wisp_fanout_high_load_2", "fanout", [48], True),
    ("wisp_native_n128_1", "native", [128], True),
    ("wisp_fanout_grid_1", "fanout", [56, 32, 16, 8, 2], False),
    ("wisp_fanout_grid_2", "fanout", [40, 24, 12, 4, 1], False),
    ("wisp_native_rest_1", "native", [64, 16], False),
])
def test_paper_stage_slots(prefix, mode, loads, all_arms):
    """Every arm and seed of a load once, side by side, with the sides changing from seed to seed."""
    order = {"A": ["wisp_stop 1", "wisp_nostop x 1", "lift 1", "wisp_nostop 2", "wisp_stop x 2", "wisp_stop 3", "wisp_nostop x 3", "lift 3"],
             "B": ["wisp_nostop 1", "wisp_stop x 1", "wisp_stop 2", "wisp_nostop x 2", "lift 2", "wisp_nostop 3", "wisp_stop x 3"]}
    if all_arms:    # x: the second target rate of an arm
        one, two = ["wisp_stop", "fcfs_depth4", "static_depth4", "wisp_stop x"], ["lift", "wisp_nostop", "wisp_nostop x", "lift x"]
        order = {slot: [f"{arm} {seed}" for seed, arms in enumerate(halves, 1) for arm in arms]
                 for slot, halves in (("A", (one, two, one)), ("B", (two, one, two)))}

    def is_run(run, n):
        arm, *second, _ = run.split()
        return arm in ROW_SECOND_X.get((mode, n), {}) if second else arm != "lift" or all_arms or mode == "fanout" and n in (24, 32, 40, 56)

    def tag_of_run(run, n):
        arm, *second, seed = run.split()
        return (f"{mode}_{arm}_n{n}{'_tail8' if mode == 'native' else ''}"
                f"{f'_x{ROW_SECOND_X[mode, n][arm]}' if second else ''}_s{seed}")

    for slot, runs in order.items():
        tags = [kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{prefix}{slot}.txt")]
        assert tags == [tag_of_run(run, n) for n in loads for run in runs if is_run(run, n)]


def test_paper_lists_come_from_the_reference_file(tmp_path):
    """The shipped lists are the ones paper_lists.py writes, and one edit of the reference file reaches every list
    of that arm and verifier, and passes preflight."""
    assert paper_lists.main(["--check"]) == 0
    lists, reference = tmp_path / "lists", tmp_path / "reference.txt"
    shutil.copytree(kc.LISTS_DIR, lists)
    text = kc.PAPER_REFERENCE_FILE.read_text(encoding="utf-8")
    head, sep, tail = text.partition("\nfanout_lift\t")
    reference.write_text(head + sep + tail.replace("--V 1100", "--V 900", 1), encoding="utf-8")
    options = ["--lists-dir", str(lists), "--reference-file", str(reference)]
    assert paper_lists.main(["--check", *options]) == 1
    assert paper_lists.main(options) == 0 and paper_lists.main(["--check", *options]) == 0
    changed = [line for path in sorted(lists.iterdir()) for line in kc.read_list(path)
               if line not in kc.read_list(kc.LISTS_DIR / path.name)]
    assert sorted(kc.tag_of(line.split()) for line in changed) == sorted(
        [f"fanout_lift_n{n}_s{s}" for n in (24, 32, 40, 48, 56, 64) for s in (1, 2, 3)]
        + [f"fanout_lift_n{n}_x{x}_s{s}" for n, x in ((48, 6.96), (64, 6.12)) for s in (1, 2, 3)]
        + [f"fanout_lift_n{n}_s{s}" for n in (24, 32, 40, 56) for s in (1, 2, 3)]            # in wisp_fanout_mid_load too
        + [f"fanout_lift_n{n}_x{x}_s{s}" for n, x in MID_LOAD_LIFT_X.items() for s in (1, 2, 3)]
        + [f"fanout_lift_n{n}_{word}{x}_s{s}" for n, second in ((56, "_x6.48"), (64, "_x6.12")) for x in ("", second)    # wisp_fanout_wait
           for word in ("waiton", "waitoff") for s in (1, 2, 3)])
    stage = ["--split-rows", "7473", "--stage", "wisp_fanout_high_load", "--lists-dir", str(lists)]
    assert run_preflight(*stage, "--paper-reference-file", str(reference)).returncode == 0
    r = run_preflight(*stage)   # against the shipped reference file, the same lists fail
    assert r.returncode == 1 and "controller.V = 900" in r.stdout


MID_LOAD = "wisp_fanout_mid_load"
MID_LOAD_WISP_X = {56: "9.72", 40: "9.45", 32: "11.4", 24: "9.48"}


def _lines_by_tag(stage: str) -> dict[str, tuple[str, str, str]]:
    """tag -> (job, slot, list line as it stands in the file) of every run of a stage."""
    out = {}
    for job in (j for j in kc.read_stages() if j.stage == stage):
        for slot, name in zip("AB", (job.list_a, job.list_b), strict=True):
            for line in (kc.LISTS_DIR / name).read_text(encoding="utf-8").splitlines():
                if line.strip() and not line.lstrip().startswith("#"):
                    tag = kc.tag_of(kc.split_words(line))
                    assert tag not in out, tag
                    out[tag] = (job.job, slot, line)
    return out


def test_mid_load_jobs_and_slots():
    """Two fan-out jobs with gate go and the time limit of wisp_fanout_grid. Job 1 holds N = 56 and 32, job 2 N = 40 and 24.
    At each load and seed: lift at the x of its row, lift at its second target rate and wisp_stop at its second target
    rate. The three runs of a seed are in both slots, the slots change sides from load to load, and each slot of a job
    holds three runs of each arm."""
    jobs = [j for j in kc.read_stages() if j.stage == MID_LOAD]
    assert [(j.job, j.mode, j.time, j.gate, j.list_a, j.list_b) for j in jobs] == [
        (job, "fanout", "10:00:00", "go", f"{MID_LOAD}_{job}A.txt", f"{MID_LOAD}_{job}B.txt") for job in ("1", "2")]
    loads = {"1": (56, 32), "2": (40, 24)}

    def tag(arm, n, seed):
        return {"own": f"fanout_lift_n{n}_s{seed}", "second": f"fanout_lift_n{n}_x{MID_LOAD_LIFT_X[n]}_s{seed}",
                "wisp": f"fanout_wisp_stop_n{n}_x{MID_LOAD_WISP_X[n]}_s{seed}"}[arm]

    first = ([("own", 1), ("wisp", 1), ("second", 2), ("own", 3), ("wisp", 3)], [("second", 1), ("own", 2), ("wisp", 2), ("second", 3)])
    runs = _lines_by_tag(MID_LOAD)
    for job, (one, two) in loads.items():
        for side, slot in enumerate("AB"):
            shown = [kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{MID_LOAD}_{job}{slot}.txt")]
            assert shown == [tag(arm, one, seed) for arm, seed in first[side]] + [tag(arm, two, seed) for arm, seed in first[1 - side]]
            assert len(shown) == 9
            arms = [arm for arm in ("own", "second", "wisp") for n in (one, two) for seed in (1, 2, 3) if tag(arm, n, seed) in shown]
            assert sorted(arms) == sorted(["own", "second", "wisp"] * 3), (job, slot)
        for n in (one, two):
            for seed in (1, 2, 3):
                assert {runs[tag(arm, n, seed)][:2] for arm in ("own", "second", "wisp")} == {(job, "A"), (job, "B")}
    assert len(runs) == 36 and {j for j, _, _ in runs.values()} == {"1", "2"}
    assert sum(j == "1" for j, _, _ in runs.values()) == 18


def test_mid_load_lines_are_the_grid_lines_with_the_target_of_lift_changed():
    """lift at the x of its row and wisp_stop: the line of wisp_fanout_grid with the same tag, byte for byte. lift at its
    second target rate: the line of lift at that load and seed with --tag and --cells changed and nothing else, the target
    written as its two-place decimal, which is also the form that preflight compares with the tag."""
    grid = {tag: line for tag, (_, _, line) in _lines_by_tag("wisp_fanout_grid").items()}
    second = 0
    for tag, (_, _, line) in _lines_by_tag(MID_LOAD).items():
        m = kc.TAG_RE.match(tag)
        if not (m["lift"] and m["x"]):
            assert line == grid[tag], tag
            continue
        second += 1
        n, seed, x = int(m["n"]), m["seed"], MID_LOAD_LIFT_X[int(m["n"])]
        source, words = grid[f"fanout_lift_n{n}_s{seed}"].split(" "), line.split(" ")
        assert len(words) == len(source)
        assert [(source[i - 1], a, b) for i, (a, b) in enumerate(zip(source, words, strict=True)) if a != b] == [
            ("--tag", f"fanout_lift_n{n}_s{seed}", tag), ("--cells", f"{ROW_X['fanout'][n]}:{n}", f"{x}:{n}")]
        assert m["x"] == x == f"{float(x):g}" == f"{kc.second_x('fanout', n, 'lift', MID_LOAD):g}"
    assert second == 12


def test_lift_target_of_one_stage_only():
    """The second target rates of lift in wisp_fanout_mid_load are the exact decimals, in that stage only. The other stages
    keep theirs, and the stage takes none of theirs."""
    assert kc.LIFT_STAGE_X == ROW_STAGE_LIFT_X and set(kc.LIFT_STAGE_X) <= set(kc.PAPER_STAGES)
    assert ROW_STAGE_LIFT_X[MID_LOAD]["fanout", 24] != 1.5 * 7.9    # a product in floating point is another number
    for n, x in MID_LOAD_LIFT_X.items():
        assert kc.second_x("fanout", n, "lift", MID_LOAD) == float(x)
        for stage in (None, *(s for s in kc.PAPER_STAGES if s != MID_LOAD)):
            here = 6.48 if (stage, n) == ("wisp_fanout_wait", 56) else None    # this stage has the same target at N = 56
            assert kc.second_x("fanout", n, "lift", stage) == here
        assert kc.second_x("fanout", n, "wisp_stop", MID_LOAD) == kc.second_x("fanout", n, "wisp_stop") == float(MID_LOAD_WISP_X[n])
    for n, x in ((48, 6.96), (64, 6.12)):
        assert kc.second_x("fanout", n, "lift") == x and kc.second_x("fanout", n, "lift", MID_LOAD) is None
    assert kc.LIFT_SECOND_X == {("fanout", 64): 6.12, ("fanout", 48): 6.96}


@pytest.fixture
def run_config(tmp_path):
    """Writes the run_config.json that a run of a list line leaves, after an edit of its settings."""
    def write(tag, edit=lambda cfg: None, stage=None):
        cfg = crc.config_of_line(*crc.line_of_tag(tag, stage)[1:])
        edit(cfg)
        path = tmp_path / "run_config.json"
        sections = ("models", "dataset", "simulation", "controller", "verification_batching", "clients", "experiment")
        path.write_text(json.dumps({"git_commit": "abc", **{k: cfg[k] for k in sections}}), encoding="utf-8")
        return path
    return write


def test_compare_run_config(run_config, capsys):
    tag = "fanout_lift_n48_s1"
    assert crc.main([str(run_config(tag)), tag]) == 1
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in out if line.startswith("DIFFERS")] == ["DIFFERS simulation.output_csv"]
    assert out[-1] == "1 field(s) differ, 0 of them can change a run" and "not compared: the file has no section decoding" in out

    def edit(cfg):
        cfg["controller"]["V"] = 900.0
        cfg["verification_batching"]["age_weights"] = False
        cfg["verification_batching"]["an_old_key"] = 1
        del cfg["simulation"]["require_full_catalog"]
        cfg["models"]["target_native_tail"] = 16

    assert crc.main([str(run_config(tag, edit)), tag]) == 1
    out = capsys.readouterr().out
    assert "DIFFERS controller.V: file 900.0, line 1100.0\n" in out
    assert "DIFFERS verification_batching.age_weights: file False, line True\n" in out
    assert "DIFFERS verification_batching.an_old_key: file 1, line '<absent>'\n" in out
    assert "DIFFERS models.target_native_tail: file 16, line '<absent>'\n" in out
    assert "DIFFERS simulation.require_full_catalog" in out
    assert out.splitlines()[-1] == "6 field(s) differ, 4 of them can change a run"


SHARED_TAGS = {   # tags that stand in two stages: in each stage the run has other settings or another companion
    "native_static_depth4_n64_tail8_s1": ["tailcheck", "tailscan"],
    "native_static_depth4_n64_tail5_s1": ["tailscan", "depthpair_tight"],
    "fanout_static_depth4_n64_s1": ["fanout_batchlog", "wisp_fanout_high_load"],
    "native_static_depth4_n16_tail5_pair2_slow1.5_s1": ["pair2_depths", "pair2_curve_n16"],
    "native_static_depth4_n16_tail5_pair2_slow1.5_s2": ["pair2_depths", "pair2_curve_n16"],
    # lift at the x of its row and wisp_stop at its second target rate, the same lines in both stages
    **{f"fanout_{arm}_n{n}{x}_s{seed}": ["wisp_fanout_grid", "wisp_fanout_mid_load"]
       for n, wisp_x in ((56, "9.72"), (40, "9.45"), (32, "11.4"), (24, "9.48")) for seed in (1, 2, 3)
       for arm, x in (("lift", ""), ("wisp_stop", f"_x{wisp_x}"))},
}


def test_tags_shared_by_two_stages():
    stages: dict[str, list[str]] = {}
    for job in kc.read_stages():
        for name in filter(None, (job.list_a, job.list_b)):
            for line in kc.read_list(kc.LISTS_DIR / name):
                stages.setdefault(kc.tag_of(kc.split_words(line)), []).append(job.stage)
    assert {tag: names for tag, names in stages.items() if len(names) > 1} == SHARED_TAGS


@pytest.mark.parametrize("tag", sorted(SHARED_TAGS))
def test_compare_needs_the_stage_of_a_shared_tag(run_config, capsys, tag):
    path = run_config(tag, stage=SHARED_TAGS[tag][0])
    r = subprocess.run([sys.executable, str(KIT / "compare_run_config.py"), str(path), tag],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2 and r.stdout == "" and f"name one with --stage: {', '.join(SHARED_TAGS[tag])}" in r.stderr
    for stage in SHARED_TAGS[tag]:   # the line of the named stage is the one that is compared
        assert crc.main([str(run_config(tag, stage=stage)), tag, "--stage", stage]) == 1
        out = capsys.readouterr().out
        assert f"line   {tag} of stage {stage}\n" in out and out.endswith("1 field(s) differ, 0 of them can change a run\n")


def test_compare_takes_the_line_of_the_named_stage(run_config, capsys):
    tag = "fanout_static_depth4_n64_s1"
    paper = run_config(tag, stage="wisp_fanout_high_load")
    assert crc.main([str(paper), tag, "--stage", "fanout_batchlog"]) == 1
    out = capsys.readouterr().out
    assert "DIFFERS dataset.split: file 'test', line 'train'\n" in out
    assert "DIFFERS simulation.min_interactivity_tps: file 4.0, line 9.0\n" in out
    assert "DIFFERS simulation.questions_per_client: file 20, line 116\n" in out
    for stage, message in (("tailscan", f"no list line has the tag {tag} in stage tailscan"), ("no_stage", "unknown stage no_stage")):
        with pytest.raises(SystemExit, match=message):
            crc.main([str(paper), tag, "--stage", stage])
    assert crc.main([str(run_config("fanout_lift_n48_s1")), "fanout_lift_n48_s1"]) == 1   # one stage only: no argument needed


def test_compare_run_config_stops_without_input(tmp_path, run_config, capsys):
    tag = "fanout_lift_n48_s1"
    assert crc.main([str(tmp_path / "none.json"), tag]) == 2
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    assert crc.main([str(tmp_path / "empty.json"), tag]) == 2
    assert capsys.readouterr().err.count("!! cannot compare") == 2
    r = subprocess.run([sys.executable, str(KIT / "compare_run_config.py"), str(run_config(tag)), "no_such_tag"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2 and "no list line has the tag no_such_tag" in r.stderr


def test_tags():
    m = kc.TAG_RE.match("native_wisp_stop_n128_tail8_s1")
    assert (m["wisp"], m["fixed"], m["lift"], m["n"], m["tail"], m["seed"], m["x"]) == ("wisp_stop", None, None, "128", "8", "1", None)
    for tag, x in (("fanout_wisp_nostop_n64_x6.12_s1", "6.12"), ("native_wisp_stop_n128_tail8_x10_s3", "10")):
        assert kc.TAG_RE.match(tag)["x"] == x
    m = kc.TAG_RE.match("fanout_fcfs_depth4_n64_s2")
    assert (m["fixed"], m["depth"], m["tail"], m["wisp"]) == ("fcfs", "4", None, None)
    m = kc.TAG_RE.match("native_static_depth4_n64_tail5_s1_repeat")
    assert (m["fixed"], m["depth"], m["tail"], m["repeat"]) == ("static", "4", "5", "_repeat")
    for wrong in ("native_wisp_n64_s1", "native_wisp_stop_depth4_n64_s1", "fanout_fcfs_n64_s1", "native_lift_n64_g400_s1",
                  "fanout_wisp_stop_n64_x_s1", "fanout_wisp_stop_n64_x6._s1", "fanout_wisp_stop_n64_s1_x6"):
        assert kc.TAG_RE.match(wrong) is None


def test_paper_layout_by_load():
    layouts = {n: tuple(kc.paper_layout_for_n(n).values()) for n in (1, 16, 24, 32, 64, 128)}
    assert layouts == {1: (80, 16), 16: (80, 16), 24: (50, 24), 32: (20, 64), 64: (20, 64), 128: (10, 128)}
    assert all(questions * clients <= 1319 for questions, clients in layouts.values())   # GSM8K test split


V = "verification_batching."
# The settings of the rows of the paper, written out once more: a wrong value that stands in the kit's table, in the
# reference file or in a launcher and in the lists alike must still fail a test.
ROW_X = {
    "fanout": {1: 20.0, 2: 11.3, 4: 11.2, 8: 10.6, 12: 10.3, 16: 9.7, 24: 7.9, 32: 7.6, 40: 6.3, 48: 5.8, 56: 5.4, 64: 5.1},
    "native": {16: 12.0, 64: 9.0, 128: 5.0}}
ROW_X_FIXED_DEPTH = {("fanout", 48): 4.6333, ("fanout", 64): 4.0}
ROW_SECOND_X = {("fanout", 64): {"wisp_stop": 6.12, "wisp_nostop": 6.12, "lift": 6.12},
                ("fanout", 48): {"wisp_stop": 10.44, "wisp_nostop": 6.96, "lift": 6.96},
                ("native", 128): {"wisp_stop": 10, "wisp_nostop": 10}, ("fanout", 56): {"wisp_stop": 9.72, "wisp_nostop": 9.72},
                ("fanout", 40): {"wisp_stop": 9.45}, ("fanout", 32): {"wisp_stop": 11.4}, ("fanout", 24): {"wisp_stop": 9.48}}
# lift at a second target rate in one stage only, by load
MID_LOAD_LIFT_X = {56: "6.48", 40: "9.45", 32: "9.12", 24: "11.85"}
ROW_STAGE_LIFT_X = {"wisp_fanout_mid_load": {("fanout", n): float(x) for n, x in MID_LOAD_LIFT_X.items()},
                    "wisp_fanout_wait": {("fanout", 56): 6.48, ("fanout", 64): 6.12}}
ROW_QUESTIONS = {1: (80, 16), 2: (80, 16), 4: (80, 16), 8: (80, 16), 12: (80, 16), 16: (80, 16), 24: (50, 24), 32: (20, 64),
                 40: (20, 64), 48: (20, 64), 56: (20, 64), 64: (20, 64), 128: (10, 128)}
ROW_VERIFIER = {"fanout": ("prefix_fanout", 2.15, [42.0, 0.0, 2.15]), "native": ("v1_native", 0.03, [20.0, 3.86, 0.03])}
ROW_FULL_BATCH = {"fanout": 257, "native": 148}
KNAPSACK = {V + "scheduler": "capacity_knapsack", V + "service_weight_v": 50, V + "age_weights": True}
ROW_ARM = {
    "lift": KNAPSACK | {"controller.policy": "capacity_dpp", "controller.V": 1100, "controller.capacity_dpp.z_weight": 500,
                        "controller.capacity_dpp.z_relative": True, "controller.capacity_dpp.z_load_damping": 0.8},
    "static": KNAPSACK | {"controller.policy": "fixed_gamma", "controller.fixed_gamma": 4},
    "fcfs": {"controller.policy": "fixed_gamma", "controller.fixed_gamma": 4, V + "scheduler": "fcfs"},
    "wisp": {"controller.policy": "wisp", V + "scheduler": "wisp"}}


@pytest.mark.parametrize("stage", kc.PAPER_STAGES)
def test_settings_of_every_run_of_the_paper_stages(stage):
    for job in (j for j in kc.read_stages() if j.stage == stage):
        for line in (line for name in (job.list_a, job.list_b) for line in kc.read_list(kc.LISTS_DIR / name)):
            tag = kc.tag_of(kc.split_words(line))
            m = kc.TAG_RE.match(tag)
            n, mode = int(m["n"]), m["mode"]
            (questions, clients), (verify_mode, theta, batch_time) = ROW_QUESTIONS[n], ROW_VERIFIER[mode]
            if m["x"] and m["lift"] and stage in ROW_STAGE_LIFT_X:
                x = ROW_STAGE_LIFT_X[stage][mode, n]
            else:
                x = ROW_SECOND_X[mode, n][m["wisp"] or "lift"] if m["x"] else ROW_X[mode][n]
            if m["fixed"]:
                x = ROW_X_FIXED_DEPTH.get((mode, n), x)
            want = {
                "simulation.num_clients": n, "simulation.seed": int(m["seed"]), "simulation.min_interactivity_tps": x,
                "controller.min_interactivity_tps": x, "simulation.questions_per_client": questions,
                "simulation.population_n_max": clients, "simulation.require_full_catalog": True, "dataset.split": "test",
                "dataset.max_new_tokens": 96, "experiment.warmup_seconds": 30.0, "experiment.measurement_seconds": 120.0,
                "models.target_verify_mode": verify_mode, V + "theta_f_fixed_ms": theta, V + "dispatch_mode": "continuous",
                V + "verify_token_budget": 100, V + "max_batch_size": 32,
                "controller.gamma_choices": [0, 1, 2, 3, 4],
            } | ROW_ARM["wisp" if m["wisp"] else m["fixed"] or "lift"]
            if m["wisp"]:
                want |= {V + "wisp_stop": m["wisp"] == "wisp_stop", V + "wisp_service_ms": ROW_FULL_BATCH[mode],
                         V + "wisp_batch_time_ms": batch_time}
            if mode == "native":
                want["models.target_native_tail"] = 8
            have = pf.flatten(crc.config_of_line(mode, line))
            assert {key: have.get(key) for key in want} == want, tag


HIGH, N48, N128 = "wisp_fanout_high_load_1A.txt", "wisp_fanout_high_load_2A.txt", "wisp_native_n128_1A.txt"
N48B = "wisp_fanout_high_load_2B.txt"
MID1A, MID2A = "wisp_fanout_mid_load_1A.txt", "wisp_fanout_mid_load_2A.txt"
BROKEN_PAPER = {   # case: (list, line number, edit, part of the message)
    "wrong x": (HIGH, 0, lambda s: s.replace("--cells 5.1:64", "--cells 5.2:64"), "simulation.min_interactivity_tps = 5.2"),
    "x of another arm": (HIGH, 1, lambda s: s.replace("--cells 4.0:64", "--cells 5.1:64"), "simulation.min_interactivity_tps = 5.1"),
    "x of a fixed depth in lift": ("wisp_fanout_high_load_1B.txt", 0, lambda s: s.replace("--cells 5.1:64", "--cells 4.0:64"), "simulation.min_interactivity_tps = 4.0"),
    "old x of another stage": (N128, 0, lambda s: s.replace("--cells 5.0:128", "--cells 7.0:128"), "min_interactivity_tps"),
    "second target without its tag": (HIGH, 3, lambda s: re.sub(r"_x[0-9.]+_s1", "_s1b", s).replace("_s1b", "_s1_repeat"), "min_interactivity_tps"),
    "first target with the tag of the second": (HIGH, 3, lambda s: re.sub(r"--cells [0-9.]+:", "--cells 5.1:", s), "min_interactivity_tps = 5.1"),
    "another second target": (HIGH, 3, lambda s: re.sub(r"_x[0-9.]+_s1 --cells [0-9.]+:", "_x6.5_s1 --cells 6.5:", s), "tag says x = 6.5"),
    "second target of another arm": (HIGH, 1, lambda s: s.replace("_n64_s1 --cells 4.0:", "_n64_x6.12_s1 --cells 6.12:"), "this arm and load is None"),
    "second target of the other wisp arm": (N48, 3, lambda s: s.replace("_x10.44_s1 --cells 10.44:", "_x6.96_s1 --cells 6.96:"), "this arm and load is 10.44"),
    "another second target of lift": (N48B, 3, lambda s: s.replace("_x6.96_s1 --cells 6.96:", "_x8.7_s1 --cells 8.7:"), "this arm and load is 6.96"),
    "second target of lift with the target of lift": (N48B, 3, lambda s: s.replace("--cells 6.96:", "--cells 5.8:"), "min_interactivity_tps = 5.8"),
    "second target of lift without its tag": (N48B, 3, lambda s: s.replace("_x6.96_s1", "_s1_repeat"), "min_interactivity_tps = 6.96"),
    "second target of wisp in lift": (N48B, 3, lambda s: s.replace("_x6.96_s1 --cells 6.96:", "_x10.44_s1 --cells 10.44:"), "this arm and load is 6.96"),
    "second target of lift of the other load": ("wisp_fanout_high_load_1B.txt", 3, lambda s: s.replace("_x6.12_s1 --cells 6.12:", "_x6.96_s1 --cells 6.96:"), "this arm and load is 6.12"),
    "second target of lift at a load without one": ("wisp_native_n128_1B.txt", 0, lambda s: s.replace("_tail8_s1 --cells 5.0:", "_tail8_x6_s1 --cells 6.0:"), "this arm and load is None"),
    "second target at a load without one": ("wisp_native_rest_1A.txt", 0, lambda s: s.replace("_tail8_s1 --cells 9.0:", "_tail8_x13.5_s1 --cells 13.5:"), "this arm and load is None"),
    "wrong layout": (HIGH, 0, lambda s: s.replace("per_client=20", "per_client=80"), "questions_per_client = 80, expected 20"),
    "train split": (HIGH, 0, lambda s: s + " --set dataset.split=train", "dataset.split = 'train', expected 'test'"),
    "stop against the tag": (HIGH, 0, lambda s: s.replace("wisp_stop=true", "wisp_stop=false"), f"{V}wisp_stop = False"),
    "stop not a boolean": (HIGH, 0, lambda s: s.replace("wisp_stop=true", "wisp_stop=1"), f"{V}wisp_stop = 1"),
    "wrong full batch time": (HIGH, 0, lambda s: s.replace("service_ms=257", "service_ms=148"), f"{V}wisp_service_ms = 148"),
    "wrong batch time": (HIGH, 0, lambda s: s.replace("[42.0,0.0,2.15]", "[20.0,3.86,0.03]"), f"{V}wisp_batch_time_ms"),
    "missing key": (HIGH, 0, lambda s: s.replace(f" --set {V}wisp_stop=true", ""), f"{V}wisp_stop = '<absent>'"),
    "wisp key in another arm": (HIGH, 1, lambda s: s + f" --set {V}wisp_stop=true", f"{V}wisp_stop = True"),
    "another budget": (HIGH, 0, lambda s: s.replace("token_budget=100", "token_budget=200"), f"{V}verify_token_budget = 200"),
    "another request limit": (HIGH, 0, lambda s: s.replace("max_batch_size=32", "max_batch_size=128"), f"{V}max_batch_size = 128"),
    "another policy": (HIGH, 1, lambda s: s.replace("fixed_gamma ", "capacity_dpp ", 1), "controller.policy"),
    "another scheduler": (HIGH, 1, lambda s: s.replace("scheduler=fcfs", "scheduler=vtc"), f"{V}scheduler = 'vtc'"),
    "depth against the tag": (HIGH, 1, lambda s: s.replace("fixed_gamma=4", "fixed_gamma=3"), "controller.fixed_gamma = 3"),
    "a load without a row": (HIGH, 0, lambda s: s.replace("_n64_", "_n60_").replace("5.1:64", "5.1:60"), "no row of the paper at N = 60"),
    "load against the tag": (HIGH, 0, lambda s: s.replace("_n64_", "_n56_"), "simulation.num_clients = 64"),
    "wrong tail": (N128, 0, lambda s: s.replace("tail=8", "tail=5").replace("tail8", "tail5"), "models.target_native_tail = 5"),
    "no full-catalog key": (HIGH, 0, lambda s: s.replace("full_catalog=true", "full_catalog=false"), "require_full_catalog = False"),
    "common flag changed": (HIGH, 3, lambda s: s + f" --set {V}server_queue_work=none", f"{V}server_queue_work"),
    "window changed": (HIGH, 0, lambda s: s + " --measurement-seconds 60", "experiment.measurement_seconds"),
    "repeat tag": (HIGH, 0, lambda s: s.replace("_s1 ", "_s1_repeat "), "each once"),
    "fan-out tag in a native stage": (N128, 0, lambda s: s.replace("native_", "fanout_").replace("_tail8", ""), "tag says fanout"),
    # lift at the second target rate of wisp_fanout_mid_load: list 1A line 2 is N = 56, seed 2; list 2A line 5 is N = 24, seed 1
    "the other candidate of lift": (MID1A, 2, lambda s: s.replace("_x6.48_s2 --cells 6.48:", "_x8.1_s2 --cells 8.1:"), "tag says x = 8.1, the second target rate of this arm and load is 6.48"),
    "target of lift as a product": (MID2A, 5, lambda s: s.replace("--cells 11.85:", "--cells 11.850000000000001:"), "simulation.min_interactivity_tps = 11.850000000000001"),
    "target of lift in the stage with the x of its row": (MID2A, 5, lambda s: s.replace("--cells 11.85:", "--cells 7.9:"), "min_interactivity_tps = 7.9"),
    "target of lift in the stage without its tag": (MID2A, 5, lambda s: s.replace("_x11.85_s1", "_s1_repeat"), "min_interactivity_tps = 11.85"),
    "target of lift of the stage in another stage": ("wisp_fanout_grid_1A.txt", 2, lambda s: s.replace("fanout_lift_n56_s1 --cells 5.4:", "fanout_lift_n56_x6.48_s1 --cells 6.48:"), "this arm and load is None"),
    "second target of lift of the other stages in the stage": (MID1A, 2, lambda s: s.replace("_n56_x6.48_s2 --cells 6.48:56", "_n48_x6.96_s2 --cells 6.96:48"), "this arm and load is None"),
}


@pytest.mark.parametrize("case", sorted(BROKEN_PAPER))
def test_broken_paper_line_fails(tmp_path, case):
    name, number, edit, message = BROKEN_PAPER[case]
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    lines = kc.read_list(lists / name)
    assert edit(lines[number]) != lines[number]
    lines[number] = edit(lines[number])
    (lists / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = run_preflight("--split-rows", "train=7473,test=1319", "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(lists),
                      "--stages-file", str(_stages_all_go(tmp_path)))
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout
    assert any(f"{name}:{number + 1}: " in line and message in line for line in r.stdout.splitlines()), r.stdout


def test_paper_stage_needs_its_split():
    r = run_preflight("--split-rows", "train=7473,test=1199", "--stage", "wisp_fanout_high_load")
    assert r.returncode == 1 and "catalog of 1280 prompts, split test has 1199" in r.stdout


@pytest.mark.parametrize("edit, message", [
    (lambda s: s.replace("scheduler=capacity_knapsack", "scheduler=wisp"), "scheduler wisp runs only in the stages"),
    (lambda s: s.replace("static_depth4", "wisp_stop"), "this arm or target rate belongs to the stages"),
    (lambda s: s.replace("_tail8_", "_tail8_x9_"), "this arm or target rate belongs to the stages"),
    (lambda s: s.replace("static_depth4", "fcfs_depth4"), "this arm or target rate belongs to the stages"),
])
def test_other_stages_still_refuse_wisp(tmp_path, edit, message):
    lists = _lists_with(tmp_path, "tailcheck_1A.txt", edit)
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck", "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


# --- stages of the second model pair ---------------------------------------------

# written out, not taken from s8_common: the models are folders on the cluster
LLAMA_8B = "/software/projects/pawsey1257/quanla/specplan-models/huggingface/Meta-Llama-3.1-8B-Instruct"
LLAMA_1B = "/software/projects/pawsey1257/quanla/specplan-models/huggingface/Llama-3.2-1B-Instruct"
PAIR2_CONFIG = "--config scripts/s8/configs/pair2.yaml "
RANGE = "clients.draft_tokens_per_second_range"


def test_pair2_slot_table():
    """Rows of the job in order: (N, depth, seed) in slot A and in slot B."""
    slot_a, slot_b = _list_runs("pair2_batchtime_1A.txt"), _list_runs("pair2_batchtime_1B.txt")
    assert [(r["n"], r["depth"], r["seed"]) for r in slot_a] == [(8, 4, 1), (48, 4, 1), (96, 4, 1), (96, 8, 1)]
    assert [(r["n"], r["depth"], r["seed"]) for r in slot_b] == [(8, 4, 2), (48, 4, 2), (96, 8, 2), (96, 4, 2)]
    for r in slot_a + slot_b:
        assert r["tail"] == r["depth"] + 1 and r["set"] == list(range(r["depth"] + 1)) and not r["repeat"]
    for stage, names in (("pair2_agreement", ["pair2_agreement_1A.txt"]),
                         ("pair2_batchtime", ["pair2_batchtime_1A.txt", "pair2_batchtime_1B.txt"])):
        tags = [kc.tag_of(kc.split_words(line)) for name in names for line in kc.read_list(kc.LISTS_DIR / name)]
        assert sorted(tags) == sorted(kc.STAGE_TAGS[stage])


@pytest.mark.parametrize("name, edit, message", [
    ("pair2_batchtime_1A.txt", lambda s: s.replace("max_batch_size=20", "max_batch_size=32"),
     "verification_batching.max_batch_size = 32, the tag stands for 20"),
    ("depthpair_tight_1A.txt", lambda s: s.replace("max_batch_size=32", "max_batch_size=20"),
     "verification_batching.max_batch_size = 20, 9 December: 32"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_pair2_s1", "_s1"), "native_static_depth4_n8_tail5_s1 is not a run of stage pair2_batchtime"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("token_budget=100", "token_budget=180"),
     "verification_batching.verify_token_budget = 180, the tag stands for 100"),
    ("pair2_batchtime_1A.txt",  # the depth 8 line in the place of the first one
     lambda s: kc.read_list(kc.LISTS_DIR / "pair2_batchtime_1A.txt")[3].replace("token_budget=180", "token_budget=100"),
     "verification_batching.verify_token_budget = 100, the tag stands for 180"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace(PAIR2_CONFIG, ""),
     f"models.target = 'Qwen/Qwen2.5-7B-Instruct', the tag stands for '{LLAMA_8B}'"),
    ("pair2_batchtime_1A.txt", lambda s: s + " --set models.draft=Qwen/Qwen2.5-1.5B-Instruct",
     f"models.draft = 'Qwen/Qwen2.5-1.5B-Instruct', the tag stands for '{LLAMA_1B}'"),
    ("depthpair_tight_1A.txt", lambda s: s.replace("tail5_s1", "tail5_pair2_s1"),
     "the word pair2 is not allowed in stage depthpair_tight"),
    ("depthpair_tight_1A.txt", lambda s: PAIR2_CONFIG + s,
     f"models.target = '{LLAMA_8B}', 9 December: 'Qwen/Qwen2.5-7B-Instruct'"),
    ("pair2_batchtime_1A.txt", lambda s: s + f" --set {RANGE}=[10.0,30.0]", f"{RANGE} = [10.0, 30.0], 9 December: [20.0, 60.0]"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("native_tail=5", "native_tail=8").replace("tail5", "tail8"),
     "stage pair2_batchtime runs at max depth 4 + 1"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("--cells 12.0:8", "--cells 10.0:8"), "x = 10.0 at N = 8, layout says 12.0"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_n8_", "_n16_").replace("12.0:8", "12.0:16"),
     "native_static_depth4_n16_tail5_pair2_s1 is not a run of stage pair2_batchtime"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_pair2_s1", "_pair2_s3").replace("--seeds 1", "--seeds 3"),
     "native_static_depth4_n8_tail5_pair2_s3 is not a run of stage pair2_batchtime"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_pair2_s1", "_pair3_s1"), "does not follow"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("static_depth4", "lift"), "the word pair2 needs a static arm"),
    ("pair2_agreement_1A.txt", lambda s: s.replace("scripts/s8/configs/pair2.yaml", "configs/capacity_frontier_v2_screen.yaml"),
     "tag agreement_train_pair2 uses scripts/s8/configs/pair2.yaml"),
    ("agreement_1A.txt", lambda s: s.replace("configs/capacity_frontier_v2_screen.yaml", "scripts/s8/configs/pair2.yaml"),
     "tag agreement_train uses configs/capacity_frontier_v2_screen.yaml"),
    ("pair2_agreement_1A.txt", lambda s: s.replace("agreement_train_pair2", "agreement_train"),
     "agreement_train is not a run of stage pair2_agreement"),
    ("agreement_1A.txt", lambda s: s.replace("agreement_train", "agreement_train_pair2"),
     "the word pair2 is not allowed in stage agreement"),
    ("pair2_agreement_1A.txt", lambda s: s.replace("train", "test").replace("7424", "1280"),
     "agreement_test_pair2 is not a run of stage pair2_agreement"),
])
def test_pair2_settings_are_exact(tmp_path, name, edit, message):
    """Every setting of the word pair2 has one value, and no setting of it reaches another stage."""
    line = kc.read_list(kc.LISTS_DIR / name)[0]
    assert edit(line) != line
    lists = _lists_with(tmp_path, name, edit)
    r = run_preflight("--split-rows", "7473", "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(lists))
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout and message in r.stdout, r.stdout


def test_pair2_config_changes_the_two_models_only():
    old, new = (yaml.safe_load((REPO / kc.AGREEMENT_CONFIGS[w]).read_text(encoding="utf-8")) for w in (None, "pair2"))
    assert pf.diff_keys(new, old) == ["models.draft", "models.target"]
    assert pf.flatten(new)[RANGE] == [20.0, 60.0]


@pytest.mark.parametrize("name, row", [(f"pair2_batchtime_1{slot}.txt", row) for slot in "AB" for row in range(4)])
def test_pair2_line_differs_in_declared_keys_only(name, row):
    """Against the 9 December line: outside the whitelist, exactly the settings of the word pair2 that are not those of that day."""
    words = kc.split_words(kc.read_list(kc.LISTS_DIR / name)[row])
    depth = int(kc.TAG_RE.match(kc.tag_of(words))["depth"])
    ref = kc.read_reference()
    ref_line = next(line for line in ref["arm_static"] if f":{pf.REFERENCE_N} " in line + " ")
    with tempfile.TemporaryDirectory(prefix=".s8-test-", dir=REPO / "results") as tmp:
        builder = pf.YamlBuilder(Path(tmp))
        cfg = builder.build(pf.common_string("native").split() + words)[0]
        old = builder.build(kc.strip_out_dir(ref["common_native"][0]).split() + kc.split_words(ref_line))[0]
    differ = {k: pf.flatten(cfg)[k] for k in pf.diff_keys(cfg, old) if k not in pf.WHITELIST}
    declared = kc.VARIANTS["pair2"](depth)
    if depth == 4:
        assert declared.pop("verification_batching.verify_token_budget") == 100  # the budget of 9 December
    assert differ == declared


# written out, so that a change in a table of the kit and in the lists together still shows
PAIR2_SAME = {
    "models.target": LLAMA_8B, "models.draft": LLAMA_1B,
    "models.target_verify_mode": "v1_native", "dataset.name": "gsm8k", "dataset.split": "train", "dataset.max_new_tokens": 96,
    "controller.policy": "fixed_gamma", "simulation.require_full_catalog": True,
    "experiment.warmup_seconds": 30.0, "experiment.measurement_seconds": 120.0,
    "verification_batching.scheduler": "capacity_knapsack", "verification_batching.dispatch_mode": "continuous",
    "verification_batching.max_batch_size": 20, "verification_batching.service_weight_v": 50,
    "verification_batching.age_weights": True, "verification_batching.theta_f_fixed_ms": 0.03,
    "controller.capacity_dpp.z_weight": 50, RANGE: [20.0, 60.0],
}
PAIR2_BY_LOAD = {8: (12.0, 116, 64), 48: (10.0, 116, 64), 96: (7.0, 58, 128)}   # N: x, questions per client, largest N
PAIR2_BY_DEPTH = {4: (5, 100, [0, 1, 2, 3, 4]), 8: (9, 180, [0, 1, 2, 3, 4, 5, 6, 7, 8])}   # depth: tail, token budget, depth set


def _native_yaml(words: list[str]) -> dict:
    with tempfile.TemporaryDirectory(prefix=".s8-test-", dir=REPO / "results") as tmp:
        return pf.YamlBuilder(Path(tmp)).build(pf.common_string("native").split() + words)[0]


def _written_for(cfg: dict, stage: str, tag: str) -> dict:
    """The run YAML with the output path that the launcher gives a run of this stage; the packager checks it."""
    cfg["simulation"]["output_csv"] = f"results/s8/{stage}/runs/{tag}/raw/label.csv"
    return cfg


def test_settings_of_every_pair2_run():
    for slot in "AB":
        for line in kc.read_list(kc.LISTS_DIR / f"pair2_batchtime_1{slot}.txt"):
            words = kc.split_words(line)
            m = kc.TAG_RE.match(kc.tag_of(words))
            x, questions, largest = PAIR2_BY_LOAD[int(m["n"])]
            tail, budget, depths = PAIR2_BY_DEPTH[int(m["depth"])]
            want = {**PAIR2_SAME, "simulation.num_clients": int(m["n"]), "simulation.seed": int(m["seed"]),
                    "simulation.min_interactivity_tps": x, "controller.min_interactivity_tps": x,
                    "simulation.questions_per_client": questions, "simulation.population_n_max": largest,
                    "controller.fixed_gamma": int(m["depth"]), "controller.gamma_choices": depths,
                    "models.target_native_tail": tail, "verification_batching.verify_token_budget": budget}
            flat = pf.flatten(_native_yaml(words))
            assert {key: flat.get(key) for key in want} == want, kc.tag_of(words)


def test_pair2_agreement_line():
    assert kc.read_list(kc.LISTS_DIR / "pair2_agreement_1A.txt") == [
        "--config scripts/s8/configs/pair2.yaml --split train --num-prompts 7424 --max-tokens 192 "
        "--draft-device cuda:1 --tag agreement_train_pair2"]


def _model_files(folder: Path, shards: int) -> None:
    folder.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    if shards == 1:
        (folder / "model.safetensors").write_text("w", encoding="utf-8")
        return
    names = [f"model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
    for name in names:
        (folder / name).write_text("w", encoding="utf-8")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"layer{i}": n for i, n in enumerate(names)}}), encoding="utf-8")


FIRST_PAIR = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
SECOND_PAIR = (LLAMA_8B, LLAMA_1B)


def _model_files_of(root: Path, pair: tuple[str, str]) -> Path:
    """Made-up files of both models of a pair; returns the folder that holds the files of the target. A name that is a path
    is a plain folder, here below root; another name is a repository in the Hugging Face cache root/models."""
    (root / "models").mkdir(parents=True, exist_ok=True)
    folders = []
    for model, shards in zip(pair, (4, 1)):
        folder = Path(f"{root}{model}")
        if not model.startswith("/"):
            repo = root / "models" / ("models--" + model.replace("/", "--"))
            (repo / "refs").mkdir(parents=True)
            (repo / "refs/main").write_text("abc", encoding="utf-8")
            folder = repo / "snapshots/abc"
        _model_files(folder, shards)
        folders.append(folder)
    return folders[0]


def _weights_problems(root: Path, monkeypatch, stage: str = "pair2_agreement") -> list[str]:
    """Problems of one stage as on the cluster, with the row count of the split given in place of the dataset cache and
    with the paths of the model folders below root."""
    monkeypatch.setenv("HF_HUB_CACHE", str(root / "models"))
    check = pf.Preflight(kc.STAGES_FILE, kc.LISTS_DIR, None, kc.REFERENCE_FILE)
    check._rows_cache["train"] = 7473
    with monkeypatch.context() as patch:
        patch.setattr(pf, "weights_problem", lambda model, cache, real=pf.weights_problem: real(
            f"{root}{model}" if model.startswith("/") else model, cache))
        check.run([stage])
    assert check.checked > 0
    return list(check.problems)


@pytest.mark.parametrize("stage, pair, other", [("pair2_agreement", SECOND_PAIR, FIRST_PAIR),
                                                ("pair2_batchtime", SECOND_PAIR, FIRST_PAIR),
                                                ("slower_devices", FIRST_PAIR, SECOND_PAIR)])
def test_weights_found(tmp_path, monkeypatch, stage, pair, other):
    """A stage needs the two models of its own pair and no other model."""
    _model_files_of(tmp_path / "own", pair)
    assert _weights_problems(tmp_path / "own", monkeypatch, stage) == []
    _model_files_of(tmp_path / "other", other)
    problems = _weights_problems(tmp_path / "other", monkeypatch, stage)
    texts = [f"weights of {tmp_path / 'other'}{name}: there is no such folder" if name.startswith("/")
             else f"weights of {name} not found, searched {tmp_path / 'other/models'}" for name in pair]
    assert len(problems) == 2 and all(text in p for text, p in zip(texts, problems)), problems


@pytest.mark.parametrize("stage, pair", [("pair2_batchtime", SECOND_PAIR), ("slower_devices", FIRST_PAIR)])
@pytest.mark.parametrize("missing", ["model-00003-of-00004.safetensors", "tokenizer.json", "config.json"])
def test_weights_with_a_missing_file(tmp_path, monkeypatch, missing, stage, pair):
    folder = _model_files_of(tmp_path, pair)
    (folder / missing).unlink()
    for link_to_nowhere in (False, True):  # a snapshot holds links to the blobs; a blob may be gone
        if link_to_nowhere:
            (folder / missing).symlink_to(tmp_path / "gone")
        problems = _weights_problems(tmp_path, monkeypatch, stage)
        assert len(problems) == 1
        assert f"{pair[0]}: {missing} missing in {folder}" in problems[0]


def test_a_missing_model_folder_is_named_by_its_path(tmp_path):
    """A path is never looked up in the cache, so the message does not send the reader there."""
    path = str(tmp_path / "Meta-Llama-3.1-8B-Instruct")
    for cache in (None, str(tmp_path)):
        assert pf.weights_problem(path, cache) == f"{path}: there is no such folder"
    Path(path).write_text("a file", encoding="utf-8")
    assert pf.weights_problem(path, None) == f"{path}: there is no such folder"
    assert "HF_HUB_CACHE is not set" in pf.weights_problem(FIRST_PAIR[1], None)


def test_weights_in_a_folder(tmp_path):
    target, one = tmp_path / "Meta-Llama-3.1-8B-Instruct", tmp_path / "one-file"
    _model_files(target, 4)
    assert pf.weights_problem(str(target), None) is None
    (target / "model-00001-of-00004.safetensors").unlink()
    assert "model-00001-of-00004.safetensors missing" in pf.weights_problem(str(target), None)
    _model_files(one, 1)
    assert pf.weights_problem(str(one), None) is None
    (one / "model.safetensors").write_text("", encoding="utf-8")  # an empty file is no weights file
    assert "model.safetensors missing" in pf.weights_problem(str(one), None)
    (target / "model.safetensors.index.json").write_text("[]", encoding="utf-8")
    assert "cannot be read" in pf.weights_problem(str(target), None)


# --- stage slower_devices: the first model pair ------------------------------------

def _stage_lines(stage: str) -> dict[str, list[str]]:
    """Words of every line of a stage with one job, by tag."""
    return {kc.tag_of(w): w for slot in "AB" for w in map(kc.split_words, kc.read_list(kc.LISTS_DIR / f"{stage}_1{slot}.txt"))}


# written out, like PAIR2_SAME
SLOWER_SAME = {**PAIR2_SAME, "models.target": "Qwen/Qwen2.5-7B-Instruct", "models.draft": "Qwen/Qwen2.5-1.5B-Instruct",
               "verification_batching.max_batch_size": 128, "verification_batching.verify_token_budget": 100}
SLOWER_BY_LOAD = {16: (12.0, 116, 64), 128: (5.0, 58, 128)}   # N: x, questions per client, largest N
SLOWER_BY_DEPTH = {4: (5, [0, 1, 2, 3, 4]), 8: (9, [0, 1, 2, 3, 4, 5, 6, 7, 8])}   # depth: tail, depth set
DEVICES = {"max128": [20.0, 60.0], "max128_slow2": [10.0, 30.0]}   # words of the tag: range of the drafting speed


def test_slower_devices_slot_table():
    """Rows of the job in order: (N, depth, words, seed) in slot A and in slot B. The two depths of a seed share a row."""
    rows = []
    for slot in "AB":
        runs = [kc.TAG_RE.match(kc.tag_of(kc.split_words(s))) for s in kc.read_list(kc.LISTS_DIR / f"slower_devices_1{slot}.txt")]
        assert not any(m["repeat"] for m in runs)
        rows.append([(int(m["n"]), int(m["depth"]), m["words"], int(m["seed"])) for m in runs])
    standard, slow = "_max128", "_max128_slow2"
    assert rows[0] == [(16, 8, slow, 1), (16, 8, standard, 1), (16, 4, standard, 2), (16, 4, slow, 2), (16, 8, slow, 3),
                       (16, 8, standard, 3), (128, 4, slow, 1), (128, 8, slow, 2), (128, 4, slow, 3)]
    assert rows[1] == [(n, 12 - depth, words, seed) for n, depth, words, seed in rows[0]]
    assert set(_stage_lines("slower_devices")) == kc.STAGE_TAGS["slower_devices"]


def test_settings_of_every_slower_devices_run():
    lines = _stage_lines("slower_devices")
    for tag, words in lines.items():
        m = kc.TAG_RE.match(tag)
        x, questions, largest = SLOWER_BY_LOAD[int(m["n"])]
        tail, depths = SLOWER_BY_DEPTH[int(m["depth"])]
        want = {**SLOWER_SAME, "simulation.num_clients": int(m["n"]), "simulation.seed": int(m["seed"]),
                "simulation.min_interactivity_tps": x, "controller.min_interactivity_tps": x,
                "simulation.questions_per_client": questions, "simulation.population_n_max": largest,
                "controller.fixed_gamma": int(m["depth"]), "controller.gamma_choices": depths,
                "models.target_native_tail": tail, RANGE: DEVICES[m["words"].strip("_")]}
        flat = pf.flatten(_native_yaml(words))
        assert {key: flat.get(key) for key in want} == want, tag


@pytest.mark.parametrize("edit, message", [
    (lambda s: s.replace("max_batch_size=128", "max_batch_size=32"), "max_batch_size = 32, the tag stands for 128"),
    (lambda s: s.replace("token_budget=100", "token_budget=180"), "verify_token_budget = 180, 9 December: 100"),
    (lambda s: s.replace("[10.0,30.0]", "[13.333333333333334,40.0]"), f"{RANGE} = [13.333333333333334, 40.0], the tag stands for [10.0, 30.0]"),
    (lambda s: s.replace("[10.0,30.0]", "[10.0,60.0]"), f"{RANGE} = [10.0, 60.0], the tag stands for [10.0, 30.0]"),
    (lambda s: s.replace(f" --set {RANGE}=[10.0,30.0]", ""), f"{RANGE} = [20.0, 60.0], the tag stands for [10.0, 30.0]"),
    (lambda s: s.replace("_max128_slow2_", "_max128_"), f"{RANGE} = [10.0, 30.0], 9 December: [20.0, 60.0]"),
    (lambda s: s.replace("_max128_slow2_", "_slow2_"), "is not a run of stage slower_devices"),
    (lambda s: s.replace("_max128_slow2_", "_max128_slow1.5_"), "is not a run of stage slower_devices"),
    (lambda s: s.replace("_max128_slow2_", "_pair2_"), "is not a run of stage slower_devices"),
    (lambda s: s.replace("_max128_slow2_", "_"), "is not a run of stage slower_devices"),
    (lambda s: PAIR2_CONFIG + s, f"models.target = '{LLAMA_8B}', 9 December: 'Qwen/Qwen2.5-7B-Instruct'"),
    (lambda s: s + f" --set models.draft={LLAMA_1B}",
     f"models.draft = '{LLAMA_1B}', 9 December: 'Qwen/Qwen2.5-1.5B-Instruct'"),
    (lambda s: re.sub(r"native_tail=\d+", "native_tail=16", s).replace("_tail5_", "_tail16_").replace("_tail9_", "_tail16_"),
     "stage slower_devices runs at max depth"),
    (lambda s: re.sub(r"--cells \S+:", "--cells 11.0:", s), "x = 11.0 at N ="),
    (lambda s: re.sub(r"questions_per_client=\d+", "questions_per_client=20", s), "questions_per_client = 20 at N ="),
    (lambda s: s + " --set clients.rtt_ms_range=[1.0,2.0]", "clients.rtt_ms_range = [1.0, 2.0], 9 December:"),
])
def test_slower_devices_settings_are_exact(tmp_path, edit, message):
    name = "slower_devices_1A.txt"
    line = next(s for s in kc.read_list(kc.LISTS_DIR / name) if "_slow2_" in s)
    assert edit(line) != line
    lists = _lists_with(tmp_path, name, lambda _: edit(line))
    r = run_preflight("--split-rows", "7473", "--stage", "slower_devices", "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


@pytest.mark.parametrize("name, edit, message", [
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_pair2_s1", "_pair2_slow2_s1") + f" --set {RANGE}=[10.0,30.0]",
     "is not a run of stage pair2_batchtime"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_pair2_s1", "_max128_s1"), "is not a run of stage pair2_batchtime"),
    ("pair2_batchtime_1A.txt", lambda s: s.replace("_pair2_s1", "_pair2_slow1.5_s1") + f" --set {RANGE}=[13.333333333333334,40.0]",
     "is not a run of stage pair2_batchtime"),
    ("slower_devices_1A.txt", lambda s: s.replace("_max128_slow2_", "_max128_slow1.5_").replace("[10.0,30.0]", "[13.333333333333334,40.0]"),
     "is not a run of stage slower_devices"),
    ("depthpair_tight_1A.txt", lambda s: s.replace("tail5_s1", "tail5_max128_s1").replace("max_batch_size=32", "max_batch_size=128"),
     "the word max128 is not allowed in stage depthpair_tight"),
    ("depthpair_tight_1A.txt", lambda s: s.replace("tail5_s1", "tail5_slow2_s1") + f" --set {RANGE}=[10.0,30.0]",
     "the word slow2 is not allowed in stage depthpair_tight"),
    ("pair2_agreement_1A.txt", lambda s: s.replace("train_pair2", "train_slow2"), "tag agreement_train_slow2 does not match --split train"),
])
def test_words_stay_in_their_stage(tmp_path, name, edit, message):
    lists = _lists_with(tmp_path, name, edit)
    r = run_preflight("--split-rows", "7473", "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_one_model_pair_per_stage():
    """The word pair2, its config file and its models are in every line of the stages pair2_* and in no other line."""
    for job in kc.read_stages():
        for name in filter(None, (job.list_a, job.list_b)):
            for line in kc.read_list(kc.LISTS_DIR / name):
                tag, second = kc.tag_of(kc.split_words(line)), job.stage.startswith("pair2_")
                llama = job.stage == "s11_llama_ra"
                assert ("pair2" in tag.split("_")) == second and (PAIR2_CONFIG.strip() in line) == second, tag
                assert ("llama" in tag.split("_")) == llama, tag
                if not llama:
                    assert "models.target=" not in line and "models.draft=" not in line, tag
                if job.mode != "agreement" and job.stage in kc.STAGE_TAGS:
                    models = _native_yaml(kc.split_words(line))["models"]
                    assert (models["target"], models["draft"]) == (SECOND_PAIR if (second or llama) else FIRST_PAIR), tag


def test_values_of_the_words():
    """Written out: the settings that a word of a tag stands for, at depth 4 and depth 8."""
    form = {"controller.lag_rule_depth_form.reaction": 0.3, "controller.lag_rule_depth_form.half_round": True}
    first, repair = {"controller.lag_rule_first_requests": True}, {"controller.stall_repair": True}
    shared = {"controller.lag_rule_shared_acceptance": True}
    profile = {"controller.lag_rule_price_profile.fixed_ms": 45.72, "controller.lag_rule_price_profile.per_request_ms": 0.0,
               "controller.lag_rule_price_profile.per_position_ms": 1.701}
    native = {"controller.lag_rule_price_profile.fixed_ms": 20.5, "controller.lag_rule_price_profile.per_request_ms": 3.86,
              "controller.lag_rule_price_profile.per_position_ms": 0.028}
    slow, fast = (form | {"controller.lag_rule_depth_form.reaction": reaction} for reaction in (0.15, 0.6))
    for depth, budget in ((4, 100), (8, 180)):
        assert {word: settings(depth) for word, settings in kc.VARIANTS.items()} == {
            "pair2": {"models.target": SECOND_PAIR[0], "models.draft": SECOND_PAIR[1],
                      "verification_batching.max_batch_size": 20, "verification_batching.verify_token_budget": budget},
            "max128": {"verification_batching.max_batch_size": 128},
            "slow1.5": {RANGE: [13.333333333333334, 40.0]},
            "slow2": {RANGE: [10.0, 30.0]},
            "waiton": {"verification_batching.wait_for_all_drafts": True},
            "waitoff": {"verification_batching.wait_for_all_drafts": False},
            "sync": {"verification_batching.wait_for_all_drafts": True},
            "leave0": {"simulation.membership_event": "leave_0"},
            "join0": {"simulation.membership_event": "join_0"},
            "holdalways": {"controller.lag_rule_hold_back_mode": "always"},
            "holdnever": {"controller.lag_rule_hold_back_mode": "never"},
            "agingonly": {"controller.lag_rule_aging_only": True},
            "dyn510": {"simulation.membership_event": "fanout_dyn_510s"},
            "dynsmoke": {"simulation.membership_event": "fanout_dyn_smoke"},
            "cap20": {"controller.lag_rule_surplus_cap": 20.0},
            "beta1e5": {
                "controller.beta_fair_scale": 100000.0,
                "controller.beta_fair_rate_window_ms": 10000.0,
                "controller.beta_fair_alpha_age": 1.0,
            },
            "betatuned": {
                "controller.beta_fair_scale": 600000.0,
                "controller.beta_fair_rate_window_ms": 60000.0,
                "controller.beta_fair_alpha_age": 0.1,
            },
            "natdyn510": {"simulation.membership_event": "native_dyn_510s"},
            "liftjoin": {"controller.lift_join_active_mean": True},
            "joinwarm3s": {"controller.beta_fair_join_warmup_ms": 3000.0},
            "gs600": {"controller.goodspeed_orig.budget_tokens": 600},
            "llama": {"models.target": SECOND_PAIR[0], "models.draft": SECOND_PAIR[1],
                      "verification_batching.max_batch_size": 20},
            "cyc": {"simulation.cycle_prompts": True},
            "max12": {"verification_batching.max_batch_size": 12},
            "max10": {"verification_batching.max_batch_size": 10},
            "max6": {"verification_batching.max_batch_size": 6},
            "gmax8": {"controller.gamma_choices": [0, 1, 2, 3, 4, 5, 6, 7, 8], "simulation.gamma_max": 8},
            "natural": {},   # test_natural_stages.py has its setting in each stage
            "cnn": {"dataset.name": "cnn_dailymail", "dataset.split": "test", "dataset.max_article_chars": 12000,
                    "dataset.max_new_tokens": 96, "dataset.streaming": False},
            "gsm8kset": {},
            "k0.3half": form, "first": first, "order": {"controller.lag_rule_first_requests": "order_only"}, "shared": shared, "stallfix": repair, "ratio": profile,
            "shorten": {"controller.lag_rule_shorten_to_fit": True}, "natratio": native, "k0.15half": slow, "k0.6half": fast, "drawn": {},
            "add-k0.15half-first-stallfix-ratio": slow | first | repair | profile, "add-k0.6half-first-stallfix-ratio": fast | first | repair | profile,
            "add-k0.3half-first-shared-stallfix-natratio": form | first | shared | repair | native,
            "beside": {},
            "betatuned4e5": {"controller.beta_fair_scale": 4e5, "controller.beta_fair_rate_window_ms": 60000.0, "controller.beta_fair_alpha_age": 0.1},
            "betatuned1.25e6": {"controller.beta_fair_scale": 1.25e6, "controller.beta_fair_rate_window_ms": 60000.0, "controller.beta_fair_alpha_age": 0.1},
            "add-k0.3half-first-stallfix-ratio": form | first | repair | profile,
            "add-k0.3half-stallfix-ratio": form | repair | profile,
            "add-k0.3half-first-shared-stallfix-ratio": form | first | shared | repair | profile,
            "add-k0.3half-first-shared-stallfix-ratio-shorten": form | first | shared | repair | profile | {"controller.lag_rule_shorten_to_fit": True},
            "mixed": {"clients.draft_speed_factors": [2.0, 0.5]},
            "rtt200": {"clients.rtt_ms_range": [200.0, 200.0]},
            "late20": {"simulation.stall_event.client": 20, "simulation.stall_event.start_ms": 30000, "simulation.stall_event.delay_ms": 20000},
            "stall20never": {"simulation.stall_event.client": 20, "simulation.stall_event.start_ms": 60000,
                             "simulation.stall_event.delay_ms": "never"},
            "betatuned1e6": {"controller.beta_fair_scale": 1e6, "controller.beta_fair_rate_window_ms": 60000.0,
                             "controller.beta_fair_alpha_age": 0.1},
            "betatuned3.5e5": {"controller.beta_fair_scale": 3.5e5, "controller.beta_fair_rate_window_ms": 60000.0,
                               "controller.beta_fair_alpha_age": 0.1},
            "long300": {"experiment.measurement_seconds": 270.0},
            "train": {"dataset.split": "train", "simulation.questions_per_client": 116, "simulation.population_n_max": 64},
            "long450": {"experiment.measurement_seconds": 420.0}}


@pytest.mark.parametrize("word, speeds, factor", [("slow1.5", "[13.333333333333334,40.0]", "1.5"), ("slow2", "[10.0,30.0]", "2")])
def test_slower_devices_with_the_second_pair(tmp_path, monkeypatch, capsys, word, speeds, factor):
    """The words for slower devices also work beside pair2, in a stage whose table allows the tag."""
    line = kc.read_list(kc.LISTS_DIR / "pair2_batchtime_1A.txt")[3]
    tag = kc.tag_of(kc.split_words(line)).replace("_pair2_", f"_pair2_{word}_")
    (tmp_path / "x_1A.txt").write_text(line.replace("_pair2_", f"_pair2_{word}_") + f" --set {RANGE}={speeds}\n", encoding="utf-8")
    (tmp_path / "stages.txt").write_text("made_up 1 native 01:00:00 go x_1A.txt -\n", encoding="utf-8")
    args = ["--split-rows", "7473", "--lists-dir", str(tmp_path), "--stages-file", str(tmp_path / "stages.txt"), "--stage", "made_up"]
    assert pf.main(args) == 1 and f"the word pair2 is not allowed in stage made_up" in capsys.readouterr().out
    monkeypatch.setitem(kc.STAGE_TAGS, "made_up", {tag})
    assert pf.main(args) == 0, capsys.readouterr().out
    cfg = _native_yaml(kc.split_words(kc.read_list(tmp_path / "x_1A.txt")[0]))
    sanity = pr.v2_sanity(_rounds(8), cfg, tag, lambda ds, count: PROMPTS, None)
    assert sanity["device_factor"] == factor and sanity["target_model"] == SECOND_PAIR[0] and sanity["static_depth"] == 8
    (tmp_path / "x_1A.txt").write_text(line.replace("_pair2_", f"_pair2_{word}_") + f" --set {RANGE}=[5.0,15.0]\n", encoding="utf-8")
    assert pf.main(args) == 1 and f"{RANGE} = [5.0, 15.0], the tag stands for" in capsys.readouterr().out


# --- stages of the second model pair with devices 1.5 times slower ------------------------

# written out, so that a change in the lists and in s8_common together still shows: rows of each job, (N, depth, seed)
# in slot A and in slot B, in order
PAIR2_SLOW_ROWS = {
    "pair2_depths": [((128, 4, 1), (128, 8, 1)), ((128, 8, 2), (128, 4, 2)), ((128, 4, 3), (128, 8, 3)),
                     ((16, 8, 1), (16, 4, 1)), ((16, 4, 2), (16, 8, 2)), ((16, 8, 3), (16, 4, 3))],
    "pair2_curve_n16": [((16, 2, 1), (16, 6, 1)), ((16, 6, 2), (16, 2, 2)), ((16, 2, 3), (16, 6, 3)),
                        ((16, 4, 1), (16, 4, 2))],
    "pair2_depths_n32": [((32, 8, 1), (32, 4, 1)), ((32, 4, 2), (32, 8, 2)), ((32, 8, 3), (32, 4, 3))],
    "pair2_curve_n32": [((32, 2, 1), (32, 6, 1)), ((32, 6, 2), (32, 2, 2)), ((32, 2, 3), (32, 6, 3))],
}
SLOW15 = "[13.333333333333334,40.0]"   # 20 / 1.5 and 60 / 1.5 at full precision, as the line writes it
PAIR2_SLOW_BY_LOAD = {16: (12.0, 116, 64), 32: (11.0, 116, 64), 128: (5.0, 58, 128)}   # N: x, questions per client, largest N
PAIR2_SLOW_BY_DEPTH = {2: (3, 60), 4: (5, 100), 6: (7, 140), 8: (9, 180)}              # depth: tail, token budget


def test_pair2_slow_slot_table():
    for stage, rows in PAIR2_SLOW_ROWS.items():
        assert [job.job for job in kc.read_stages() if job.stage == stage] == ["1"]
        for i, slot in enumerate("AB"):
            runs = _list_runs(f"{stage}_1{slot}.txt")
            assert [(r["n"], r["depth"], r["seed"]) for r in runs] == [row[i] for row in rows], (stage, slot)
            assert not any(r["repeat"] for r in runs)
        lines = [line for slot in "AB" for line in kc.read_list(kc.LISTS_DIR / f"{stage}_1{slot}.txt")]
        assert sorted(kc.tag_of(kc.split_words(line)) for line in lines) == sorted(kc.STAGE_TAGS[stage])
    assert [2 * len(rows) for rows in PAIR2_SLOW_ROWS.values()] == [12, 8, 6, 6]


def test_every_pair2_slow_line_has_the_range_the_word_the_tail_and_the_budget_of_its_depth():
    for stage, rows in PAIR2_SLOW_ROWS.items():
        for i, slot in enumerate("AB"):
            for (n, depth, seed), line in zip((row[i] for row in rows), kc.read_list(kc.LISTS_DIR / f"{stage}_1{slot}.txt")):
                tail, budget = PAIR2_SLOW_BY_DEPTH[depth]
                words = kc.split_words(line)
                assert kc.tag_of(words) == f"native_static_depth{depth}_n{n}_tail{tail}_pair2_slow1.5_s{seed}"
                assert kc.option_values(words, "--set").count(f"{RANGE}={SLOW15}") == 1, line
                for setting in (f"models.target_native_tail={tail}", f"verification_batching.verify_token_budget={budget}",
                                "verification_batching.max_batch_size=20", f"controller.fixed_gamma={depth}"):
                    assert kc.option_values(words, "--set").count(setting) == 1, (setting, line)
                assert kc.option_values(words, "--gamma-choices") == [",".join(map(str, range(depth + 1)))]
                assert kc.option_values(words, "--cells") == [f"{PAIR2_SLOW_BY_LOAD[n][0]}:{n}"]
                assert kc.option_values(words, "--seeds") == [str(seed)]
                assert "slow2" not in line and words[:2] == PAIR2_CONFIG.split()


def test_settings_of_every_pair2_slow_run():
    for stage in PAIR2_SLOW_ROWS:
        for tag, words in _stage_lines(stage).items():
            m = kc.TAG_RE.match(tag)
            x, questions, largest = PAIR2_SLOW_BY_LOAD[int(m["n"])]
            tail, budget = PAIR2_SLOW_BY_DEPTH[int(m["depth"])]
            want = {**PAIR2_SAME, RANGE: [13.333333333333334, 40.0], "simulation.num_clients": int(m["n"]),
                    "simulation.seed": int(m["seed"]), "simulation.min_interactivity_tps": x,
                    "controller.min_interactivity_tps": x, "simulation.questions_per_client": questions,
                    "simulation.population_n_max": largest, "controller.fixed_gamma": int(m["depth"]),
                    "controller.gamma_choices": list(range(int(m["depth"]) + 1)), "models.target_native_tail": tail,
                    "verification_batching.verify_token_budget": budget}
            flat = pf.flatten(_native_yaml(words))
            assert {key: flat.get(key) for key in want} == want, (stage, tag)
            assert [speed * 1.5 for speed in flat[RANGE]] == [20.0, 60.0]


@pytest.mark.parametrize("name, edit, message", [
    ("pair2_depths_1A.txt", lambda s: s.replace("_slow1.5_", "_slow2_").replace(SLOW15, "[10.0,30.0]"),
     "native_static_depth4_n128_tail5_pair2_slow2_s1 is not a run of stage pair2_depths"),
    ("pair2_depths_1A.txt", lambda s: s.replace("_slow1.5_", "_slow2_"), "is not a run of stage pair2_depths"),
    ("pair2_depths_1A.txt", lambda s: s.replace("_slow1.5_", "_"),
     "native_static_depth4_n128_tail5_pair2_s1 is not a run of stage pair2_depths"),
    ("pair2_depths_1A.txt", lambda s: s.replace("_slow1.5_", "_").replace(f" --set {RANGE}={SLOW15}", ""),
     "native_static_depth4_n128_tail5_pair2_s1 is not a run of stage pair2_depths"),
    ("pair2_depths_1A.txt", lambda s: s.replace(f" --set {RANGE}={SLOW15}", ""),
     f"{RANGE} = [20.0, 60.0], the tag stands for [13.333333333333334, 40.0]"),
    ("pair2_depths_1A.txt", lambda s: s.replace(SLOW15, "[10.0,30.0]"),
     f"{RANGE} = [10.0, 30.0], the tag stands for [13.333333333333334, 40.0]"),
    ("pair2_depths_1A.txt", lambda s: s.replace(SLOW15, "[13.33,40.0]"),
     f"{RANGE} = [13.33, 40.0], the tag stands for [13.333333333333334, 40.0]"),
    ("pair2_depths_1A.txt", lambda s: s.replace(SLOW15, "[13.333333333333332,40.0]"),
     f"{RANGE} = [13.333333333333332, 40.0], the tag stands for [13.333333333333334, 40.0]"),
    ("pair2_depths_1A.txt", lambda s: s.replace("native_tail=5", "native_tail=7").replace("_tail5_", "_tail7_"),
     "is not a run of stage pair2_depths"),
    ("pair2_depths_1A.txt", lambda s: s.replace("native_tail=5", "native_tail=7"), "target_native_tail 7, tag says 5"),
    ("pair2_depths_1A.txt", lambda s: s.replace("token_budget=100", "token_budget=140"),
     "verification_batching.verify_token_budget = 140, the tag stands for 100"),
    ("pair2_depths_1A.txt", lambda s: s.replace("--cells 5.0:128", "--cells 7.0:128"), "x = 7.0 at N = 128, layout says 5.0"),
    ("pair2_depths_1A.txt", lambda s: s.replace("questions_per_client=58", "questions_per_client=116"),
     "questions_per_client = 116 at N = 128, layout says 58"),
    ("pair2_depths_1A.txt", lambda s: s.replace(PAIR2_CONFIG, ""),
     f"models.target = 'Qwen/Qwen2.5-7B-Instruct', the tag stands for '{LLAMA_8B}'"),
    ("pair2_curve_n16_1A.txt", lambda s: s.replace("native_tail=3", "native_tail=5"), "target_native_tail 5, tag says 3"),
    ("pair2_curve_n16_1A.txt", lambda s: s.replace("native_tail=3", "native_tail=5").replace("_tail3_", "_tail5_"),
     "is not a run of stage pair2_curve_n16"),
    ("pair2_curve_n16_1A.txt", lambda s: s.replace("token_budget=60", "token_budget=100"),
     "verification_batching.verify_token_budget = 100, the tag stands for 60"),
    ("pair2_curve_n16_1B.txt", lambda s: s.replace("token_budget=140", "token_budget=180"),
     "verification_batching.verify_token_budget = 180, the tag stands for 140"),
    ("pair2_curve_n16_1B.txt", lambda s: s.replace(SLOW15, "[10.0,30.0]"), "the tag stands for [13.333333333333334, 40.0]"),
    ("pair2_depths_n32_1A.txt", lambda s: s.replace("_n32_", "_n16_").replace("--cells 11.0:32", "--cells 12.0:16"),
     "native_static_depth8_n16_tail9_pair2_slow1.5_s1 is not a run of stage pair2_depths_n32"),
    ("pair2_depths_n32_1A.txt", lambda s: s.replace("--cells 11.0:32", "--cells 12.0:32"), "x = 12.0 at N = 32, layout says 11.0"),
    ("pair2_curve_n32_1A.txt", lambda s: s.replace("_slow1.5_", "_slow2_").replace(SLOW15, "[10.0,30.0]"),
     "is not a run of stage pair2_curve_n32"),
    ("pair2_curve_n32_1A.txt", lambda s: s.replace(f" --set {RANGE}={SLOW15}", ""),
     f"{RANGE} = [20.0, 60.0], the tag stands for [13.333333333333334, 40.0]"),
])
def test_pair2_slow_settings_are_exact(tmp_path, name, edit, message):
    """A line with the word slow2, without the word slow1.5, or with another range, tail, budget or x is refused."""
    line = kc.read_list(kc.LISTS_DIR / name)[0]
    assert edit(line) != line
    lists = _lists_with(tmp_path, name, edit)
    r = run_preflight("--split-rows", "7473", "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(lists))
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout and message in r.stdout, r.stdout


def test_shift_runs_stay_in_their_stage(tmp_path, capsys):
    """The two runs of depth 4 at N = 16 with seeds 1 and 2 have the same tags in pair2_depths and pair2_curve_n16. Each
    stage packs its own run, and a run written for the other stage is reported as such."""
    tags = [f"native_static_depth4_n16_tail5_pair2_slow1.5_s{seed}" for seed in (1, 2)]
    stages = ("pair2_depths", "pair2_curve_n16")
    pop = tmp_path / "population.csv"   # the rounds have clients of 40 tokens/s: 60 tokens/s, 16.667 ms, on standard devices
    pd.DataFrame({"client_id": [0, 1], "rtt": [20.0, 21.0], "dfix": [10.0, 10.0], "tau_d": [16.667, 16.667]}).to_csv(pop, index=False)
    for stage in stages:
        assert set(tags) <= kc.STAGE_TAGS[stage] and set(tags) <= set(_stage_lines(stage))
        (tmp_path / stage).mkdir()
        _, _, outdir = _fake_stage(tmp_path / stage, stage, tags, _rounds(4))
        for tag in tags:
            cfg = _native_yaml(_stage_lines(stage)[tag])
            (outdir / "runs" / tag / "raw/label.yaml").write_text(yaml.safe_dump(_written_for(cfg, stage, tag)),
                                                                  encoding="utf-8")

    def package(stage, outdir_stage, dest):
        base = tmp_path / stage
        return pr.package_stage(stage, tmp_path / outdir_stage / "out", tmp_path / dest, pop,
                                stages_file=base / "stages.txt", lists_dir=base / "lists", catalog_fn=lambda ds, count: PROMPTS)

    assert [package(stage, stage, "packages") for stage in stages] == [0, 0]
    for stage in stages:
        members = _members(tmp_path / f"packages/s8_{stage}_all.tar.gz")
        assert sorted({name.split("/")[1] for name in members} - {"logs"}) == sorted(tags)
        for tag in tags:
            sanity = _sanity(members, tag, stage)
            assert {k: sanity[k] for k in ("stage", "tag", "problems", "device_range", "device_factor", "max_requests",
                                           "verify_token_budget", "target_x", "tail", "static_depth",
                                           "clients_param_mismatch")} == {
                "stage": stage, "tag": tag, "problems": "none", "device_range": "13.333333333333334,40.0",
                "device_factor": "1.5", "max_requests": "20", "verify_token_budget": "100", "target_x": "12.0", "tail": "5",
                "static_depth": "4", "clients_param_mismatch": "0"}
            reduced = pd.read_csv(gzip.open(io.BytesIO(members[f"s8_{stage}_all/{tag}/rounds_reduced.csv.gz"])))
            assert list(reduced.columns) == pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS
    capsys.readouterr()
    for stage, other in (stages, stages[::-1]):   # each stage given the output folder of the other
        assert package(stage, other, f"mixed_{stage}") == 1
        members = _members(tmp_path / f"mixed_{stage}/s8_{stage}_all.tar.gz")
        for tag in tags:
            assert _sanity(members, tag, stage)["problems"] == f"the run was not written for stage {stage}"


def test_readme_second_pair_slower_devices():
    """The commands, checks, time limits and tables of the section are those of stages.txt and of the lists."""
    text = _readme_section("## Second model pair, slower devices")
    stages = list(PAIR2_SLOW_ROWS)
    jobs = {job.stage: job for job in kc.read_stages() if job.stage in stages}
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    repack = [line.strip() for line in _readme_section("## Pack again, no run").splitlines()]
    new = next(line.split()[3] for line in repack if line.startswith("git worktree add "))   # the worktree of this branch
    assert [line for line in lines if line.startswith("export AUCSPEC_REPO=")] == [f"export AUCSPEC_REPO={new}"]
    assert re.findall(r"^bash scripts/s8/submit_s8.sh (\S+) go +# 1 job, (\d+) runs, time limit (\d+) h$", text, re.M) == [
        (stage, str(2 * len(PAIR2_SLOW_ROWS[stage])), str(int(jobs[stage].time.split(":")[0]))) for stage in stages]
    assert all(jobs[stage].time.endswith(":00:00") for stage in stages)
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["12", "8", "6", "6"]
    package = "bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py"
    assert [line for line in lines if line.startswith(package)] == [
        f"{package} {stage} --population <population file>" for stage in stages]
    shown = re.findall(r"^\| (\d+) \| `(\S+)` \| `(\S+)` \|$", text, re.M)
    rows = [row for stage in stages for row in zip(*([kc.tag_of(kc.split_words(line))
                                                       for line in kc.read_list(kc.LISTS_DIR / f"{stage}_1{slot}.txt")]
                                                      for slot in "AB"))]
    assert [(a, b) for _, a, b in shown] == rows
    assert [int(i) for i, _, _ in shown] == [i for rows in PAIR2_SLOW_ROWS.values() for i in range(1, len(rows) + 1)]
    assert "13.333333333333334 to 40.0 tokens/s" in text


def test_readme_mid_load():
    """The command, check, time limit, targets and tables of the section are those of stages.txt, of s8_common and of the
    lists."""
    text = _readme_section("## Fan-out at N = 24 to 56")
    jobs = [j for j in kc.read_stages() if j.stage == MID_LOAD]
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    repack = [line.strip() for line in _readme_section("## Pack again, no run").splitlines()]
    new = next(line.split()[3] for line in repack if line.startswith("git worktree add "))
    assert [line for line in lines if line.startswith("export AUCSPEC_REPO=")] == [f"export AUCSPEC_REPO={new}"]
    assert re.findall(r"^bash scripts/s8/submit_s8.sh (\S+) go +# (\d+) jobs, (\d+) runs, time limit (\d+) h each$", text, re.M) == [
        (MID_LOAD, str(len(jobs)), "36", "10")]
    assert {job.time for job in jobs} == {"10:00:00"}
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["36"]
    package = "bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py"
    assert [line for line in lines if line.startswith(package)] == [f"{package} {MID_LOAD} --population <population file>"]
    assert re.findall(r"^\| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", text, re.M) == [
        (str(n), f"{ROW_X['fanout'][n]:g}", MID_LOAD_LIFT_X[n], MID_LOAD_WISP_X[n]) for n in (56, 40, 32, 24)]
    shown = re.findall(r"^\| (\d+) \| `(\S+)` \| `(\S+)` \|$", text, re.M)
    rows = [row for job in ("1", "2") for row in zip(*([kc.tag_of(kc.split_words(line))
                                                        for line in kc.read_list(kc.LISTS_DIR / f"{MID_LOAD}_{job}{slot}.txt")]
                                                       for slot in "AB"), strict=True)]
    assert [(a, b) for _, a, b in shown] == rows
    assert [int(i) for i, _, _ in shown] == [*range(1, 10)] * 2


# --- tags of the two branches that this kit joins ------------------------------------

# TAG_RE and AGREEMENT_TAG_RE of s8-runs-5 and of s8-runs-4, written out. The joined TAG_RE must read every tag of their
# lists with the same groups as before.
PARENT_TAG_RES = {
    "s8-runs-5": re.compile(
        r"^(?P<mode>native|fanout)_(?:(?P<fixed>static|fcfs)_depth(?P<depth>\d+)|(?P<lift>lift)|(?P<wisp>wisp_stop|wisp_nostop))"
        r"_n(?P<n>\d+)(?:_tail(?P<tail>\d+))?(?:_x(?P<x>\d+(?:\.\d+)?))?_s(?P<seed>\d+)(?P<repeat>_repeat)?$"),
    "s8-runs-4": re.compile(
        r"^(?P<mode>native|fanout)_(?:static_depth(?P<depth>\d+)|(?P<lift>lift))"
        r"_n(?P<n>\d+)(?:_tail(?P<tail>\d+))?(?P<words>(?:_(?:pair2|max128|slow1\.5|slow2))*)"
        r"_s(?P<seed>\d+)(?P<repeat>_repeat)?$"),
}
PARENT_AGREEMENT_TAG_RES = {
    "s8-runs-5": re.compile(r"^agreement_(?P<split>train|test)$"),
    "s8-runs-4": re.compile(r"^agreement_(?P<split>train|test)(?:_(?P<word>pair2))?$"),
}
SHARED_STAGES = ("smoke", "agreement", "tailcheck", "loadsweep", "fanout_batchlog", "tailscan", "depthpair_tight",
                 "depthloads_tight")
PARENT_STAGES = {
    "s8-runs-5": (*SHARED_STAGES, "wisp_fanout_high_load", "wisp_native_n128", "wisp_fanout_grid", "wisp_native_rest"),
    "s8-runs-4": (*SHARED_STAGES, "pair2_agreement", "pair2_batchtime", "slower_devices"),
}
# The groups that the TAG_RE of a branch does not have, and what the joined TAG_RE reads for them in its tags.
ABSENT_GROUPS = {
    "s8-runs-5": lambda old: {"words": ""},
    "s8-runs-4": lambda old: {"fixed": "static" if old["depth"] is not None else None, "wisp": None, "x": None},
}


def test_joined_tag_re_reads_every_tag_of_both_branches_as_before():
    jobs = kc.read_stages()
    counts = {}
    for branch, stages in PARENT_STAGES.items():
        tags = [kc.tag_of(kc.split_words(line)) for job in jobs if job.stage in stages
                for name in (job.list_a, job.list_b) if name for line in kc.read_list(kc.LISTS_DIR / name)]
        assert {job.stage for job in jobs if job.stage in stages} == set(stages)
        for tag in tags:
            old, new = PARENT_TAG_RES[branch].match(tag), kc.TAG_RE.match(tag)
            if old is None:
                old_a, new_a = PARENT_AGREEMENT_TAG_RES[branch].match(tag), kc.AGREEMENT_TAG_RE.match(tag)
                assert old_a is not None and new_a is not None and new is None, tag
                assert new_a.groupdict() == {"word": None, **old_a.groupdict()}, tag
                continue
            assert new is not None, tag
            assert new.groupdict() == {
                "lag": None, "beta1": None, "goodspeed": None,
                **ABSENT_GROUPS[branch](old), **old.groupdict(),
            }, tag
            assert kc.tag_words(new) == [w for w in new["words"].split("_") if w]
        counts[branch] = len(tags)
    assert counts == {"s8-runs-5": 219, "s8-runs-4": 78}
    # the word and the second target rate stand in this order, and a tag with both reads both
    m = kc.TAG_RE.match("native_static_depth4_n16_tail5_max128_slow1.5_x9.5_s2")
    assert m and kc.tag_words(m) == ["max128", "slow1.5"] and m["x"] == "9.5" and m["fixed"] == "static"
    assert kc.TAG_RE.match("native_static_depth4_n16_tail5_x9.5_max128_s2") is None


# --- the depth set of a static arm ----------------------------------------------

def _load_legacy_test_module():
    path = REPO / "legacy/tests/test_native_tail_and_full_catalog.py"
    spec = importlib.util.spec_from_file_location("s8_simulator_stubs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_legacy = _load_legacy_test_module()
isolated_modules, _simulator = _legacy.isolated_modules, _legacy.sim  # fixtures: the GPU stack is stubbed


@pytest.fixture
def legacy_path(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "legacy/src"))
    monkeypatch.setenv("PYTHONPATH", str(REPO / "legacy/src"))  # target_client edits it at import; undone after the test


def _configs_of_two_sets(depth: int) -> tuple[dict, dict]:
    """Run YAMLs of one shipped line (N = 16, seed 1) with the depth set 0 to g and with 0 to 12."""
    name = "depthloads_tight_1A.txt" if depth == 4 else "depthloads_tight_1B.txt"
    words = kc.split_words(kc.read_list(kc.LISTS_DIR / name)[0])
    assert kc.TAG_RE.match(kc.tag_of(words))["depth"] == str(depth)
    wide = list(words)
    wide[wide.index("--gamma-choices") + 1] = ",".join(map(str, kc.DEPTHS_WIDE))
    common = pf.common_string("native").split()
    with tempfile.TemporaryDirectory(prefix=".s8-test-", dir=REPO / "results") as tmp:
        builder = pf.YamlBuilder(Path(tmp))
        return builder.build(common + words)[0], builder.build(common + wide)[0]


class _FakeTarget:
    """Verifier with a fixed cost per batch; the accepted length depends on the client and its context only."""
    vocab_size, verify_mode, enable_prefix_caching = 1000, "v1_native", True
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "")

    def __init__(self, **_):
        self.prefix = {}

    def build_context_token_ids(self, prompt, history):
        return [1] * 20 + list(history)

    def set_confirmed_prefix(self, client_id, ids):
        self.prefix[client_id] = hash(tuple(ids))

    def confirmed_prefix_hash(self, client_id):
        return self.prefix[client_id]

    def verify_batch_sync(self, payload):
        from edge_specsim.models import VerificationResult

        proposed = sum(len(draft.token_ids) for _, draft, _ in payload)
        wall_ms = 20.0 + 5.0 * len(payload) + 0.03 * proposed
        results = []
        for context, draft, remaining in payload:
            gamma = len(draft.token_ids)
            accepted = min(gamma, zlib.crc32(f"{draft.client_id} {len(context)}".encode()) % 11)
            results.append(VerificationResult(
                accepted_length=accepted, committed_token_ids=[7] * min(accepted + 1, remaining), committed_text="",
                target_latency_ms=wall_ms / len(payload),
                acceptance_probabilities=[1.0] * accepted + [0.0] * (accepted < gamma)))
        return results


class _FakeDraft:
    device = "cpu"

    def __init__(self, *_, **__):
        pass

    async def reset_client(self, client_id):
        pass

    async def confirmed_length(self, client_id):
        return None

    async def commit(self, client_id, ids):
        pass

    async def generate(self, request):
        from edge_specsim.models import DraftResult

        return DraftResult(request.client_id, [7] * request.gamma, [], "", 1.0, 0,
                           distribution_payload="delta_proposal")


WALL_CLOCK_COLUMNS = ["wall_clock_time_ms", "wall_round_latency_ms", "draft_measured_wall_latency_ms",
                      "draft_queue_wait_ms", "verification_batch_measured_service_ms",
                      "work_depth_ms", "work_depth_cpu_ms", "work_request_ms", "work_request_cpu_ms", "work_receipt_ms", "work_receipt_cpu_ms",
                      "work_batch_ms", "work_batch_cpu_ms", "work_batch_update_ms", "work_batch_update_cpu_ms"]


def _simulate(sim, monkeypatch, tmp_path: Path, cfg: dict, label: str, wall_clock: bool = False,
              write: bool = False) -> pd.DataFrame:
    """Rounds of the real simulator, controller, batcher and scheduler with a fake draft and a fake verifier. With write,
    the simulator also writes its output files, at simulation.output_csv."""
    import asyncio

    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(sim, "VLLMCandidateVerifier", _FakeTarget)
    monkeypatch.setattr(sim, "DraftWorker", _FakeDraft)
    from edge_specsim.models import PromptSample

    monkeypatch.setattr(sim, "load_samples", lambda ds: [
        PromptSample(f"gsm8k-train-{i}", "gsm8k", f"p{i}", ds["max_new_tokens"]) for i in range(ds["num_questions"])])
    if cfg["models"].get("target_verify_mode") == "v1_native":
        cfg["models"]["target_native_tail"] = 16  # the tail both sets may use
    cfg["experiment"].update(warmup_seconds=2.0, measurement_seconds=20.0)
    path = tmp_path / f"{label}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = sim.EdgeSpecSimulator(str(path))
    if not write:
        run._write_results = lambda: None
    asyncio.run(run.run())
    rounds = pd.DataFrame(run.records)
    return rounds if wall_clock else rounds.drop(columns=WALL_CLOCK_COLUMNS)


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("depth", [4, 8])
def test_depth_set_changes_nothing_else_for_a_static_arm(legacy_path, _simulator, monkeypatch, tmp_path, depth):
    """The tail must reach the largest depth of the set, so a static arm at a short tail needs the set 0 to g.
    The set 0 to g and the set 0 to 12 give the same rounds, batches and queues, value by value."""
    own, wide = _configs_of_two_sets(depth)
    assert pf.diff_keys(own, wide) == ["controller.gamma_choices", "simulation.gamma_max", "simulation.output_csv"]
    a = _simulate(_simulator, monkeypatch, tmp_path, own, "own")
    b = _simulate(_simulator, monkeypatch, tmp_path, wide, "wide")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert set(a["selected_gamma"]) == {depth}
    # the comparison is not empty: many rounds, batches of several sizes, accepted lengths from 0 to g
    assert len(a) > 500 and a["verification_batch_size"].nunique() > 3
    assert set(a["accepted_length"]) == set(range(depth + 1))


@pytest.mark.usefixtures("legacy_path")
def test_slower_devices_change_the_drafting_time_only(legacy_path, _simulator, monkeypatch, tmp_path):
    """The clients that the real simulator draws for two lines of the stage: same links, same fixed times, same
    questions, half the drafting speed. The packaging finds them equal to the population file once it divides by 2."""
    lines = _stage_lines("slower_devices")
    runs = {}
    for word in ("max128", "max128_slow2"):
        cfg = _native_yaml(lines[f"native_static_depth4_n16_tail5_{word}_s1"])
        factor = pr.device_settings(cfg)[1]
        runs[word] = _simulate(_simulator, monkeypatch, tmp_path, cfg, word), factor
    (standard, one), (slower, two) = runs["max128"], runs["max128_slow2"]
    assert (one, two) == (1.0, 2.0)
    per = [df.groupby("client_id").first() for df in (standard, slower)]
    assert len(per[0]) == 16 and per[0]["draft_tokens_per_second"].between(20.0, 60.0).all()
    assert list(per[0]["draft_tokens_per_second"] / 2) == list(per[1]["draft_tokens_per_second"])
    for column in ("rtt_ms", "draft_fixed_latency_ms", "population_fingerprint", "sample_id"):
        assert list(per[0][column]) == list(per[1][column]), column
    speed = per[0]["draft_tokens_per_second"]
    pop = pd.DataFrame({"client_id": per[0].index, "rtt": per[0]["rtt_ms"].round(3), "dfix": per[0]["draft_fixed_latency_ms"].round(3),
                        "tau_d": (1000.0 / speed).round(3)})
    for df, right, wrong in ((standard, one, two), (slower, two, one)):
        assert pr.population_check(df, pop, right) == {
            "clients_checked": 16, "clients_param_mismatch": 0, "clients_not_in_population_file": 0}
        assert pr.population_check(df, pop, wrong)["clients_param_mismatch"] == 16


def test_short_split_fails():
    r = run_preflight("--split-rows", "train=1319,test=1319", "--stage", "tailcheck")
    assert r.returncode == 1
    assert "catalog of 7424 prompts, split train has 1319" in r.stdout


def test_unknown_stage_fails():
    r = run_preflight("--split-rows", "7473", "--stage", "nosuchstage")
    assert r.returncode == 1


# --- shell scripts -----------------------------------------------------------

@pytest.mark.parametrize("name", SHELL_SCRIPTS)
def test_shell_syntax(name):
    r = subprocess.run(["bash", "-n", str(KIT / name)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_print_common_strips_the_out_dir():
    for mode in ("native", "fanout"):
        r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "--print-common", mode],
                           capture_output=True, text=True, check=True)
        common = r.stdout.strip()
        assert common.startswith("--config configs/") and "--out-dir" not in common and "$" not in common
        ref = kc.strip_out_dir(kc.read_reference()[f"common_{mode}"][0])
        assert common == ref  # today the public COMMON equals the 9 December one


FAKE_SMOKE = r"""#!/bin/bash
# stand-in for scripts/run_v2_smoke.sh: records its arguments, prints an outcome line, writes a summary
out=""; tag=""; prev=""
for a in "$@"; do [ "$prev" = --out-dir ] && out=$a; [ "$prev" = --tag ] && tag=$a; prev=$a; done
echo "ARGS $*"
echo "ENV VLLM_USE_V1=$VLLM_USE_V1 ROCR=$ROCR_VISIBLE_DEVICES"
echo "REPO $(printenv AUCSPEC_REPO)"
echo 'SMOKE {"min_rate_tps": 11.9, "goodput_tps": 760.0, "mean_batch": 21.0}'
code=0; case "$tag" in *fail*) code=3 ;; esac
mkdir -p "$out"; printf '[\n {\n  "exit": %s,\n  "goodput_tps": 760.0\n }\n]' "$code" > "$out/smoke_summary.json"
echo "=== V2_SMOKE_DONE exit=0 ==="
"""


def _fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts/s7").mkdir(parents=True)
    shutil.copy2(REPO / "scripts/s7/seq_slots_wt_native.sh", repo / "scripts/s7/")
    (repo / "scripts/run_v2_smoke.sh").write_text(FAKE_SMOKE, encoding="utf-8")
    (repo / "a.txt").write_text("--set x=1 --tag run_ok_s1\n--set x=2 --tag run_fail_s2\n", encoding="utf-8")
    (repo / "b.txt").write_text("--set x=3 --tag run_ok_s3\n--set y=[cuda:1] --tag run_noglob_s4\n", encoding="utf-8")
    (repo / "y=c").write_text("glob bait\n", encoding="utf-8")
    return repo


def _launch(repo: Path, *lists: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "AUCSPEC_REPO": str(repo), "SLURM_JOB_ID": "4242", "S8_TEST": "1", "S8_SLOT_STAGGER": "0"}
    return subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", *lists],
                          capture_output=True, text=True, env=env, check=False)


def test_launcher_prints_exit_codes_only(tmp_path):
    repo = _fake_repo(tmp_path)
    r = _launch(repo, "a.txt", "b.txt")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert lines[-1] == "=== SEQ_SLOTS_S8_DONE ==="
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+ exit=\d+", line) for line in lines[:-1]), lines
    assert sorted(lines[:-1]) == ["run_fail_s2 exit=3", "run_noglob_s4 exit=0", "run_ok_s1 exit=0", "run_ok_s3 exit=0"]
    assert "goodput" not in r.stdout + r.stderr and "SMOKE" not in r.stdout + r.stderr
    log = (repo / "out/runs/run_ok_s1.log").read_text(encoding="utf-8")
    assert "SMOKE" in log  # the outcome stays in the run log
    common = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "--print-common", "native"],
                            capture_output=True, text=True, check=True).stdout.strip()
    assert f"ARGS {common} --set x=1 --tag run_ok_s1 --out-dir out/runs/run_ok_s1" in log
    assert "ENV VLLM_USE_V1=1 ROCR=0,1,2,3" in log
    assert "--set y=[cuda:1]" in (repo / "out/runs/run_noglob_s4.log").read_text(encoding="utf-8")
    assert "ROCR=4,5,6,7" in (repo / "out/runs/run_ok_s3.log").read_text(encoding="utf-8")
    meta = pr.read_keyvalues(repo / "out/runs/run_fail_s2.meta")
    assert meta["exit"] == "3" and meta["slot"] == "A" and meta["job"] == "4242"
    slot = (repo / "out/logs/run_meta_4242_B.txt").read_text(encoding="utf-8")
    assert "other_tags=run_ok_s1 run_fail_s2" in slot and "commit=" in slot


def test_launcher_never_overwrites_a_run(tmp_path):
    repo = _fake_repo(tmp_path)
    assert _launch(repo, "a.txt").returncode == 0
    r = _launch(repo, "a.txt")
    assert sorted(r.stdout.strip().splitlines()[:-1]) == ["run_fail_s2 exit=97", "run_ok_s1 exit=97"]


def test_launcher_rejects_an_absolute_outdir(tmp_path):
    repo = _fake_repo(tmp_path)
    env = {**os.environ, "AUCSPEC_REPO": str(repo)}
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", str(tmp_path / "out"), "a.txt"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 2


def test_launcher_without_aucspec_repo_uses_the_submit_folder(tmp_path):
    """A job that lost AUCSPEC_REPO runs the worktree it was submitted from, and so does every run it starts."""
    repo = _fake_repo(tmp_path)
    env = {k: v for k, v in os.environ.items() if k not in ("AUCSPEC_REPO", "SLURM_SUBMIT_DIR")}
    env.update({"SLURM_JOB_ID": "4242", "S8_TEST": "1", "S8_SLOT_STAGGER": "0"})
    command = ["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", "a.txt"]
    r = subprocess.run(command, capture_output=True, text=True, env=env, cwd=str(tmp_path), check=False)
    assert r.returncode == 2 and "set AUCSPEC_REPO" in r.stderr
    r = subprocess.run(command, capture_output=True, text=True, env={**env, "SLURM_SUBMIT_DIR": str(repo)},
                       cwd=str(tmp_path), check=False)
    assert r.returncode == 0, r.stderr
    assert "run_ok_s1 exit=0" in r.stdout
    assert f"REPO {repo}\n" in (repo / "out/runs/run_ok_s1.log").read_text(encoding="utf-8")


def test_job_uses_the_submit_folder_when_the_environment_names_another_worktree(tmp_path):
    """A login file on the cluster may set AUCSPEC_REPO to the other worktree; the job must not follow it."""
    repo, other = _fake_repo(tmp_path), tmp_path / "other"
    other.mkdir()
    env = {**os.environ, "AUCSPEC_REPO": str(other), "SLURM_SUBMIT_DIR": str(repo), "SLURM_JOB_ID": "4242",
           "S8_TEST": "1", "S8_SLOT_STAGGER": "0"}
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", "a.txt"], capture_output=True,
                       text=True, env=env, cwd=str(tmp_path), check=False)
    assert r.returncode == 0, r.stderr
    assert f"REPO {repo}\n" in (repo / "out/runs/run_ok_s1.log").read_text(encoding="utf-8")
    assert not any(other.iterdir())


def _submit_repo(tmp_path: Path) -> tuple[Path, dict]:
    """Copy of the kit and of what preflight reads, with a stand-in for sbatch that records its arguments."""
    repo = tmp_path / "repo"
    for name in ("scripts", "configs", "legacy/src"):
        shutil.copytree(REPO / name, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "results").mkdir()
    (repo / "scripts/s8/python_env_s8.sh").write_text(
        f'#!/bin/bash\nexec "{sys.executable}" "$@" --split-rows 7473\n', encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text('#!/bin/bash\necho "$PWD $*" >> "$SBATCH_LOG"; echo 1\n', encoding="utf-8")
    (bin_dir / "sbatch").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("AUCSPEC_REPO", "S8_PARTITION", "S8_ACCOUNT")}
    env.update({"PATH": f"{bin_dir}:{env['PATH']}", "SBATCH_LOG": str(tmp_path / "sbatch.log")})
    return repo, env


def _submit(repo: Path, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(repo / "scripts/s8/submit_s8.sh"), *args], capture_output=True, text=True,
                          env=env, cwd=str(repo), check=False)


def test_submit_new_stages(tmp_path):
    repo, env = _submit_repo(tmp_path)
    log = tmp_path / "sbatch.log"
    env["AUCSPEC_REPO"] = str(repo)
    expected = {"tailscan": [("1", "05:00:00")], "depthpair_tight": [("1", "08:00:00")],
                "depthloads_tight": [("1", "04:00:00"), ("2", "09:00:00")]}
    for stage, jobs in expected.items():
        r = _submit(repo, env, stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr and not log.exists()
        r = _submit(repo, env, stage, "go")
        assert r.returncode == 0, r.stdout + r.stderr
        assert log.read_text(encoding="utf-8").splitlines() == [
            f"{repo.resolve()} --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --dependency=singleton --time={time} "
            f"--job-name=s8_{stage}_{job} --output=results/s8/{stage}/jobs/{stage}_{job}_%j.out "
            f"scripts/s8/seq_slots_s8.sh native results/s8/{stage} "
            f"scripts/s8/lists/{stage}_{job}A.txt scripts/s8/lists/{stage}_{job}B.txt" for job, time in jobs]
        log.unlink()
    for stage, mode, time, lists in (
            ("pair2_agreement", "agreement", "01:00:00", "scripts/s8/lists/pair2_agreement_1A.txt"),
            ("pair2_batchtime", "native", "06:00:00",
             "scripts/s8/lists/pair2_batchtime_1A.txt scripts/s8/lists/pair2_batchtime_1B.txt"),
            ("slower_devices", "native", "10:00:00",
             "scripts/s8/lists/slower_devices_1A.txt scripts/s8/lists/slower_devices_1B.txt"),
            *((stage, "native", time, f"scripts/s8/lists/{stage}_1A.txt scripts/s8/lists/{stage}_1B.txt")
              for stage, time in (("pair2_depths", "12:00:00"), ("pair2_curve_n16", "06:00:00"),
                                  ("pair2_depths_n32", "05:00:00"), ("pair2_curve_n32", "05:00:00")))):
        r = _submit(repo, env, stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr and not log.exists()
        r = _submit(repo, env, stage, "go")
        assert r.returncode == 0, r.stdout + r.stderr
        assert log.read_text(encoding="utf-8").splitlines() == [
            f"{repo.resolve()} --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --dependency=singleton --time={time} "
            f"--job-name=s8_{stage}_1 --output=results/s8/{stage}/jobs/{stage}_1_%j.out "
            f"scripts/s8/seq_slots_s8.sh {mode} results/s8/{stage} {lists}"]
        log.unlink()
    for stage in ("depthpair", "depthgrid"):  # replaced by the tight stages
        r = _submit(repo, env, stage, "go")
        assert r.returncode == 2 and f"unknown stage {stage}" in r.stderr and not log.exists()


def test_submit_paper_stages(tmp_path):
    repo, env = _submit_repo(tmp_path)
    log = tmp_path / "sbatch.log"
    env["AUCSPEC_REPO"] = str(repo)
    expected = {"wisp_fanout_high_load": ("fanout", [("1", "08:00:00"), ("2", "08:00:00")]),
                "wisp_native_n128": ("native", [("1", "16:00:00")]),
                "wisp_fanout_mid_load": ("fanout", [("1", "10:00:00"), ("2", "10:00:00")]),
                "wisp_fanout_wait": ("fanout", [("1", "08:00:00"), ("2", "08:00:00")])}
    # the other two are refused, see the next test
    assert sorted((*expected, *PACKED_AGAIN)) == sorted(kc.PAPER_STAGES) and len(kc.PAPER_STAGES) == 6
    for stage, (mode, jobs) in expected.items():
        r = _submit(repo, env, stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr and not log.exists()
        r = _submit(repo, env, stage, "go")
        assert r.returncode == 0, r.stdout + r.stderr
        assert log.read_text(encoding="utf-8").splitlines() == [
            f"{repo.resolve()} --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --dependency=singleton --time={time} "
            f"--job-name=s8_{stage}_{job} --output=results/s8/{stage}/jobs/{stage}_{job}_%j.out "
            f"scripts/s8/seq_slots_s8.sh {mode} results/s8/{stage} "
            f"scripts/s8/lists/{stage}_{job}A.txt scripts/s8/lists/{stage}_{job}B.txt" for job, time in jobs]
        log.unlink()


@pytest.mark.parametrize("stage", PACKED_AGAIN)
def test_submit_refuses_a_stage_that_is_only_packed_again(tmp_path, stage):
    """Whatever the word after the stage, nothing reaches sbatch, and preflight is not even started."""
    repo, env = _submit_repo(tmp_path)
    env["AUCSPEC_REPO"] = str(repo)
    for word in ([], ["go"], ["repack"], ["now"]):
        r = _submit(repo, env, stage, *word)
        assert r.returncode == 2, (word, r.stdout + r.stderr)
        assert r.stderr.splitlines() == [f"!! stage {stage} is only packed again, from the worktree where it ran: "
                                         f"nothing was submitted (README, Pack again, no run)"]
        assert r.stdout == "" and not (tmp_path / "sbatch.log").exists()


def test_preflight_refuses_a_stage_that_is_only_packed_again():
    for stages in (["wisp_fanout_grid"], ["wisp_native_rest"], ["wisp_native_n128", "wisp_native_rest"]):
        r = run_preflight("--split-rows", "train=7473,test=1319", *(w for s in stages for w in ("--stage", s)))
        assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout, r.stdout
        assert f"!! stages: stage {stages[-1]} is only packed again, from the worktree where it ran; " \
               "it is never run" in r.stdout.splitlines()


def test_gate_repack_is_read_and_other_words_are_not(tmp_path):
    path = tmp_path / "stages.txt"
    path.write_text("a 1 native 01:00:00 repack a_1A.txt -\n", encoding="utf-8")
    assert kc.read_stages(path)[0].gate == "repack"
    path.write_text("a 1 native 01:00:00 rerun a_1A.txt -\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gate must be open, go, closed or repack, got 'rerun'"):
        kc.read_stages(path)


def _python_env_repo(root: Path) -> Path:
    """A worktree with python_env_s8.sh and environment lines that run anywhere."""
    (root / "scripts/s8").mkdir(parents=True)
    shutil.copy2(KIT / "python_env_s8.sh", root / "scripts/s8/python_env_s8.sh")
    (root / "scripts/run_v2_smoke.sh").write_text(
        "module load nothing-here 2>/dev/null\nexport S8_ENV_TEST=1\nsource scripts/setonix_vllm_env.sh\n", encoding="utf-8")
    (root / "scripts/setonix_vllm_env.sh").write_text("module() { :; }\n", encoding="utf-8")
    return root


def test_python_env_runs_only_in_its_own_worktree(tmp_path):
    """A shell that still exports another worktree cannot run the scripts of that worktree from this one."""
    own, other = _python_env_repo(tmp_path / "own"), _python_env_repo(tmp_path / "other")
    marker = tmp_path / "ran.txt"
    script = tmp_path / "mark.py"
    script.write_text(f"import os, pathlib\npathlib.Path({str(marker)!r}).write_text(os.getcwd())\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "AUCSPEC_REPO"}

    def run(repo: Path | None) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(own / "scripts/s8/python_env_s8.sh"), str(script)], capture_output=True,
                              text=True, env={**env, **({"AUCSPEC_REPO": str(repo)} if repo else {})}, cwd=str(tmp_path),
                              check=False)

    for repo, message in ((other, f"!! AUCSPEC_REPO is {other} but this script is in "),
                          (None, "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=")):
        r = run(repo)
        assert r.returncode == 2 and not marker.exists(), r.stdout + r.stderr
        assert len(r.stderr.splitlines()) == 1 and r.stderr.startswith(message)
        assert r.stderr.rstrip().endswith(f"run: export AUCSPEC_REPO={own.resolve()}")
    r = run(own)
    assert r.returncode == 0, r.stdout + r.stderr
    assert Path(marker.read_text()) == own.resolve()


def test_every_job_has_its_own_name():
    """submit_s8.sh lets a job wait for earlier jobs of its name, so two different jobs may not share a name."""
    names = [f"s8_{job.stage}_{job.job}" for job in kc.read_stages()]
    assert len(set(names)) == len(names)


def test_readme_commands_name_every_paper_stage():
    """A stage that is only packed again has its packing command and no submit line."""
    text = (KIT / "README.md").read_text(encoding="utf-8")
    for stage in kc.PAPER_STAGES:
        if stage in PACKED_AGAIN:
            assert f"submit_s8.sh {stage}" not in text
            assert f"bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py {stage} --outdir " in text
        else:
            assert f"bash scripts/s8/submit_s8.sh {stage} go" in text
            assert f"bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py {stage} --population <population file>" in text
    assert re.findall(r"must end with: PREFLIGHT OK \((\d+) runs\)", text) == ["251", "215", "219", "51"]


def _readme_section(heading: str) -> str:
    """The text of the section that starts with this heading, up to the next heading of the same level."""
    level = heading.split()[0]
    found = re.findall(rf"^{re.escape(heading)}\n(.*?)(?=^{level} |\Z)", (KIT / "README.md").read_text(encoding="utf-8"),
                       flags=re.M | re.S)
    assert len(found) == 1, heading
    return found[0]


def test_readme_check_of_s8_runs_6():
    """The count of the branch s8-runs-6 is checked from its own worktree, and Part 1 keeps the count of the worktree it sets up. Part 1
    asks that its two stages with gate go are not submitted from the worktree of this branch, and gives no cut of a stage
    that is only packed again."""
    repack = [line.strip() for line in _readme_section("## Pack again, no run").splitlines()]
    new = next(line.split()[3] for line in repack if line.startswith("git worktree add "))
    check = [line.strip() for line in _readme_section("## Check of `s8-runs-6`, once").splitlines()]
    assert [line for line in check if line.startswith(("export AUCSPEC_REPO=", "cd ", "bash "))] == [
        f"export AUCSPEC_REPO={new}", 'cd "$AUCSPEC_REPO"',
        "bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py     # must end with: PREFLIGHT OK (215 runs)"]
    part1 = _readme_part(1)
    old = next(line.split()[3] for line in part1.splitlines() if line.startswith("git worktree add "))
    assert old != new and re.findall(r"must end with: PREFLIGHT OK \((\d+) runs\)", part1) == ["219"]
    assert "Please do not submit `wisp_fanout_high_load` or `wisp_native_n128` from `wt_s8f`." in " ".join(part1.split())
    assert [job.gate for job in kc.read_stages() if job.stage in ("wisp_fanout_high_load", "wisp_native_n128")] == ["go"] * 3
    assert "leave out" not in part1 and "Run only the four" not in part1


def test_readme_packs_two_stages_again_from_the_worktree_where_they_ran():
    """First the export of the new worktree, so that its packager runs; then one command per stage that reads the runs of
    the old worktree and writes the tarballs into the new one."""
    lines = [line.split("#")[0].strip() for line in _readme_section("## Pack again, no run").splitlines()]
    new = next(line.split()[3] for line in lines if line.startswith("git worktree add "))
    assert next(line for line in lines if line.startswith("git worktree add ")).endswith(" origin/s8-runs-6")
    old = next(line.split()[3] for line in _readme_part(1).splitlines() if line.startswith("git worktree add "))
    assert new != old and new.rsplit("/", 1)[0] == old.rsplit("/", 1)[0]
    commands = [line for line in lines if line.startswith(("export AUCSPEC_REPO=", "bash scripts/s8/"))]
    assert commands == [f"export AUCSPEC_REPO={new}"] + [
        f"bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py {stage} --outdir {old}/results/s8/{stage} "
        f"--dest results/s8/packages_repack --population <population file>" for stage in PACKED_AGAIN]
    assert "results/s8/packages_repack/s8_<stage>_all.tar.gz" in "\n".join(lines)
    stages = re.findall(r"\| `(\S+)` \| packed again only", (KIT / "README.md").read_text(encoding="utf-8"))
    assert tuple(stages) == PACKED_AGAIN


def test_submit_needs_its_own_worktree(tmp_path):
    repo, env = _submit_repo(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    for value, message in ((None, "AUCSPEC_REPO is not set"), (str(other), f"AUCSPEC_REPO is {other} but")):
        r = _submit(repo, {**env, **({"AUCSPEC_REPO": value} if value else {})}, "tailscan", "go")
        assert r.returncode == 2 and message in r.stderr
        assert f"run: export AUCSPEC_REPO={repo.resolve()}" in r.stderr
        assert not (tmp_path / "sbatch.log").exists()


def _readme_part(number: int) -> str:
    """The text of part <number> of the README, from its heading to the next part."""
    parts = re.split(r"^(?=## Part \d+:)", (KIT / "README.md").read_text(encoding="utf-8"), flags=re.M)
    found = [part for part in parts if part.startswith(f"## Part {number}:")]
    assert len(found) == 1, f"README part {number}"
    return found[0]


def test_readme_rerun_command_leaves_the_repeat_run(tmp_path):
    """The rerun command of the README moves the run <tag>, not the run <tag>_repeat beside it."""
    commands = [line.strip() for line in (KIT / "README.md").read_text(encoding="utf-8").splitlines()
                if line.strip().startswith("D=results/s8/<stage>/set_aside/<jobid>")]
    assert len(commands) == 2 and len(set(commands)) == 1    # parts 2 and 3 give the same command
    tag = "native_static_depth4_n64_tail5_s1"
    runs = tmp_path / "results/s8/tailscan/runs"
    for name in (tag, f"{tag}_repeat"):
        (runs / name).mkdir(parents=True)
        (runs / f"{name}.log").write_text(name, encoding="utf-8")
        (runs / f"{name}.meta").write_text(name, encoding="utf-8")
    command = commands[0].replace("<stage>", "tailscan").replace("<jobid>", "4242").replace("<tag>", tag)
    subprocess.run(["bash", "-c", command], cwd=str(tmp_path), check=True)
    assert sorted(p.name for p in runs.iterdir()) == [f"{tag}_repeat", f"{tag}_repeat.log", f"{tag}_repeat.meta"]
    aside = tmp_path / "results/s8/tailscan/set_aside/4242"
    assert sorted(p.name for p in aside.iterdir()) == [tag, f"{tag}.log", f"{tag}.meta"]


def test_readme_commands():
    """The submit lines hold the word go, the package lines the population file, and the folder that is exported is the
    one of the new worktree."""
    lines = [line.split("#")[0].strip() for line in _readme_part(3).splitlines()]
    assert [line for line in lines if line.startswith("bash scripts/s8/submit_s8.sh")] == [
        "bash scripts/s8/submit_s8.sh pair2_agreement go", "bash scripts/s8/submit_s8.sh pair2_batchtime go",
        "bash scripts/s8/submit_s8.sh slower_devices go"]
    package = "bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py"
    assert [line for line in lines if line.startswith(package)] == [
        f"{package} pair2_agreement", f"{package} pair2_batchtime --population <population file>",
        f"{package} slower_devices --population <population file>",
        f"{package} <stage> --population <population file> --dest results/s8/packages_repeat"]
    folder = next(line.split()[3] for line in lines if line.startswith("git worktree add "))
    assert [line for line in lines if line.startswith("export AUCSPEC_REPO=")] == [f"export AUCSPEC_REPO={folder}"]


def test_readme_tables_are_the_lists():
    """The tables of runs and the counts of the check in the README are those of the lists."""
    text = _readme_part(3)
    shown = re.findall(r"^\| (\d+) \| `(\S+)` \| `(\S+)` \|$", text, re.M)
    rows = [row for stage in ("pair2_batchtime", "slower_devices")
            for row in zip(*([kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{stage}_1{slot}.txt")]
                             for slot in "AB"))]
    assert [(a, b) for _, a, b in shown] == rows
    assert [int(i) for i, _, _ in shown] == [*range(1, 5), *range(1, 10)]
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["1", "8", "18"]
    assert re.findall(r"submit_s8.sh (\S+) go +# 1 job, (\d+) runs?,", text) == [
        ("pair2_agreement", "1"), ("pair2_batchtime", "8"), ("slower_devices", "18")]


def test_submit_refuses_a_go_stage_without_go(tmp_path):
    env = {**os.environ, "AUCSPEC_REPO": str(REPO)}
    r = subprocess.run(["bash", str(KIT / "submit_s8.sh"), "loadsweep"], capture_output=True, text=True,
                       env=env, check=False)
    assert r.returncode == 2 and "go message" in r.stderr


# --- packaging ---------------------------------------------------------------

PROMPTS = [f"prompt {i}" for i in range(12)]
QPC, N = 3, 2


def _rounds(tag_depth: int = 4) -> pd.DataFrame:
    """Two clients, each three questions of 10 tokens, depth 4 with the last-round cut."""
    rows = []
    for cid in range(N):
        t = 30000.0 + cid
        for q in range(QPC):
            idx = cid * QPC + q
            generated, rid = 0, 0
            while generated < 10:
                gamma = min(tag_depth, 10 - generated - 1)
                useful = min(gamma + 1, 10 - generated)
                generated += useful
                t += 1000.0
                rows.append({
                    "client_id": cid, "sample_id": f"gsm8k-train-{idx}", "prompt": PROMPTS[idx], "round_id": rid,
                    "population_fingerprint": "fp1", "verification_batch_id": len(rows),
                    "verification_batch_size": 2, "verification_batch_token_cost": 10,
                    "verification_batch_service_ms": 100.0, "verification_batch_measured_service_ms": 100.0,
                    "selected_gamma": tag_depth, "gamma": gamma, "accepted_length": gamma,
                    "acceptance_right_censored": False, "useful_tokens": useful,
                    "generated_for_sample": generated, "max_new_tokens": 10, "reached_eos": False,
                    "draft_latency_ms": 1.0, "upload_ms": 1.0, "download_ms": 1.0, "server_arrival_ms": t - 5,
                    "batch_ready_ms": t - 4, "batch_start_ms": t - 3, "verify_finish_ms": t - 2,
                    "client_receive_ms": t, "wall_clock_time_ms": t, "rtt_ms": 20.0 + cid,
                    "draft_tokens_per_second": 40.0, "draft_fixed_latency_ms": 10.0,
                    "experiment_warmup_end_ms": 30000.0, "experiment_measurement_end_ms": 150000.0,
                    "in_measurement_window": True, "committed_token_ids": "[1, 2]",
                    "proposed_token_ids": "[1]", "committed_text": "x", "goodput_like_extra": 1,
                    "controller_policy": "fixed_gamma", "verification_scheduler": "fcfs",
                })
                rid += 1
    return pd.DataFrame(rows)


def _fake_stage(tmp_path: Path, stage: str, tags: list[str], df: pd.DataFrame | None = None) -> tuple[Path, Path, Path]:
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "x_1A.txt").write_text("".join(f"--tag {t}\n" for t in tags), encoding="utf-8")
    stages = tmp_path / "stages.txt"
    stages.write_text(f"{stage} 1 native 01:00:00 open x_1A.txt -\n", encoding="utf-8")
    outdir = tmp_path / "out"
    (outdir / "logs").mkdir(parents=True)
    (outdir / "logs/run_meta_7_A.txt").write_text(
        "commit=abc\njob=7\nslot=A\nstatus_rc=0\nstatus_short_begin\nstatus_short_end\n", encoding="utf-8")
    for i, tag in enumerate(tags):
        _write_raw(outdir / "runs" / tag, tag, df)
        (outdir / "runs" / tag / "smoke_summary.json").write_text('[{"exit": 0}]', encoding="utf-8")
        (outdir / "runs" / f"{tag}.log").write_text("SMOKE goodput\n", encoding="utf-8")
        (outdir / "runs" / f"{tag}.meta").write_text(
            f"tag={tag}\njob=7\nslot=A\nnode=n1\nstart_epoch={100 * i}\nend_epoch={100 * i + 50}\nexit=0\n",
            encoding="utf-8")
    return stages, lists, outdir


def _write_raw(run_dir: Path, tag: str, df: pd.DataFrame | None = None) -> None:
    """The files a v2_smoke run leaves in its out-dir: rounds CSV, run YAML, summary."""
    m = kc.TAG_RE.match(tag)
    raw = run_dir / "raw"
    raw.mkdir(parents=True)
    cfg = {"simulation": {"num_clients": N, "seed": 1, "questions_per_client": QPC, "population_n_max": N,
                          "require_full_catalog": True},
           "dataset": {"name": "gsm8k", "split": "train"},
           "models": {"target_verify_mode": "v1_native",
                      "target_native_tail": int(m["tail"]) if m and m["tail"] else 8},
           "controller": {"policy": "fixed_gamma", "fixed_gamma": int((m and m["depth"]) or 4)}}
    (raw / "label.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (df if df is not None else _rounds()).to_csv(raw / "label.csv", index=False)
    (raw / "label_artifacts").mkdir()
    (raw / "label_artifacts/summary.json").write_text('{"goodput": 1}', encoding="utf-8")


def _package(tmp_path, stage, tags, df=None, population=None):
    stages, lists, outdir = _fake_stage(tmp_path, stage, tags, df)
    dest = tmp_path / "packages"
    status = pr.package_stage(stage, outdir, dest, population, stages_file=stages, lists_dir=lists,
                              catalog_fn=lambda ds, count: PROMPTS[:count])
    return status, dest


def _members(tarball: Path) -> dict[str, bytes]:
    with tarfile.open(tarball) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def _sanity(members: dict[str, bytes], tag: str, stage: str, group: str = "all") -> dict[str, str]:
    text = members[f"s8_{stage}_{group}/{tag}/sanity.txt"].decode()
    return dict(line.split("=", 1) for line in text.splitlines())


def test_package_reduces_and_seals(tmp_path, capsys):
    tag = "native_static_depth4_n64_tail8_s1"
    status, dest = _package(tmp_path, "tailcheck", [tag])
    assert status == 0
    tarball = dest / "s8_tailcheck_all.tar.gz"
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    assert (dest / "s8_tailcheck_all.tar.gz.sha256").read_text().split()[0] == digest
    members = _members(tarball)
    prefix = f"s8_tailcheck_all/{tag}/"
    for name in ("rounds_reduced.csv.gz", "sanity.txt", "run.log", "run.meta", "run.yaml",
                 "summary.json", "smoke_summary.json"):
        assert prefix + name in members
    assert "s8_tailcheck_all/logs/run_meta_7_A.txt" in members
    reduced = pd.read_csv(gzip.open(io.BytesIO(members[prefix + "rounds_reduced.csv.gz"])))
    assert list(reduced.columns) == pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS
    assert set(reduced["N"]) == {N} and set(reduced["seed"]) == {1}
    out = capsys.readouterr().out.strip().splitlines()
    assert out[0] == f"{tag} packaged exit=0"
    assert out[1].startswith(f"wrote {tarball} sha256=")
    assert len(out) == 2


def _questions(finished: int, rounds_of_the_next: int) -> pd.DataFrame:
    """The rounds of one client: `finished` questions of 5 rounds each, with 96 tokens at the end, and the first rounds of the next one. As in the
    program, round_id begins at 0 again with each question. The rows are not in the order of time."""
    rows, t = [], 0.0
    for question in range(finished + (rounds_of_the_next > 0)):
        for k in range(5 if question < finished else rounds_of_the_next):
            t += 100.0
            rows.append({"client_id": 0, "sample_id": f"q{question}", "round_id": k, "generated_for_sample": 96 if k == 4 else 20 * (k + 1), "max_new_tokens": 96,
                         "reached_eos": False, "client_receive_ms": t, "in_measurement_window": True, "experiment_measurement_end_ms": 5000.0})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=1)


@pytest.mark.parametrize("finished, rounds_of_the_next, ran_out", [(3, 0, 1), (2, 1, 0), (2, 4, 0), (2, 0, 0), (1, 3, 0)])
def test_a_client_ran_out_only_after_the_end_of_its_last_question(finished, rounds_of_the_next, ran_out):
    """Of three questions. A client that is still at the last one has work, also when an earlier question had more rounds."""
    assert pr.run_out_counts(_questions(finished, rounds_of_the_next), 1, 3) == (ran_out, 0)


def test_a_last_question_that_ends_early_counts_as_finished():
    df = _questions(2, 2)
    df.loc[(df["sample_id"] == "q2") & (df["round_id"] == 1), "reached_eos"] = True
    assert pr.run_out_counts(df, 1, 3) == (1, 0)


def test_sanity_is_layout_only(tmp_path):
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag])
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    for key in sanity:
        assert not any(word in key for word in OUTCOME_WORDS), key
    assert sanity["prompt_catalog_sha256"] == kc.prompt_catalog_sha256(PROMPTS[:N * QPC])
    assert sanity["rows_prompt_not_in_catalog"] == "0"
    assert sanity["static_rounds_not_fixed_depth_or_last_round_cut"] == "0"
    assert sanity["clients_catalog_ran_out"] == str(N)  # the synthetic clients finish their 3 questions
    assert sanity["clients_last_receive_over_5s_before_window_end"] == str(N)
    assert sanity["tail"] == "8" and sanity["split"] == "train" and sanity["tree_clean"] == "yes"
    assert sanity["commit"] == "abc" and sanity["population_fingerprint"] == "fp1"
    assert sanity["problems"] == "none"


def test_sanity_counts_a_wrong_depth(tmp_path):
    df = _rounds()
    df.loc[0, "gamma"] = 3
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag], df=df)
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    assert sanity["static_rounds_not_fixed_depth_or_last_round_cut"] == "1"


def test_sanity_counts_a_prompt_from_another_catalog(tmp_path):
    df = _rounds()
    df.loc[df["sample_id"] == "gsm8k-train-0", "prompt"] = "another prompt"
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag], df=df)
    assert _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")["rows_prompt_not_in_catalog"] == "1"


def test_population_check(tmp_path):
    pop = tmp_path / "population.csv"
    pd.DataFrame({"client_id": [0, 1], "rtt": [20.0, 99.0], "dfix": [10.0, 10.0], "tau_d": [25.0, 25.0]}).to_csv(pop, index=False)
    tag = "native_static_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "tailcheck", [tag], population=pop)
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    assert sanity["clients_checked"] == "2" and sanity["clients_param_mismatch"] == "1"
    assert sanity["clients_not_in_population_file"] == "0"


def _clients(factor: float, n: int = 128) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    """(rounds, population file, range): clients drawn as the simulator draws them, uniform over the range. The file
    holds the standard devices with three decimals, the rounds the devices slower by the factor."""
    speeds = [20.0 / factor, 60.0 / factor]
    draws = {f: random.Random(3) for f in (1.0, factor)}
    standard = [draws[1.0].uniform(20.0, 60.0) for _ in range(n)]
    slower = standard if factor == 1.0 else [draws[factor].uniform(*speeds) for _ in range(n)]
    rounds = pd.DataFrame({"client_id": range(n), "rtt_ms": 20.0, "draft_fixed_latency_ms": 10.0,
                           "draft_tokens_per_second": slower})
    pop = pd.DataFrame({"client_id": range(n), "rtt": 20.0, "dfix": 10.0, "tau_d": [round(1000.0 / v, 3) for v in standard]})
    return rounds, pop, speeds


@pytest.mark.parametrize("factor", [1.0, 1.25, 3.0])
def test_population_check_with_slower_devices(factor):
    rounds, pop, speeds = _clients(factor)
    device_range, found = pr.device_settings({"clients": {"draft_tokens_per_second_range": speeds}})
    assert device_range == tuple(speeds) and found == factor
    assert pr.population_check(rounds, pop, found) == {
        "clients_checked": 128, "clients_param_mismatch": 0, "clients_not_in_population_file": 0}
    for other in {1.0, 1.25, 3.0} - {factor}:                       # another factor than that of the run
        assert pr.population_check(rounds, pop, other)["clients_param_mismatch"] == 128
    rounds.loc[5, "draft_tokens_per_second"] *= 1.001               # one wrong client
    assert pr.population_check(rounds, pop, found)["clients_param_mismatch"] == 1


def test_device_factor_needs_both_ends():
    rounds, pop, _ = _clients(1.0)  # clients that agree with the file: the range alone makes them count as different
    for ends in ([6.67, 20.0], [16.0, 60.0], [0.0, 60.0]):
        _, found = pr.device_settings({"clients": {"draft_tokens_per_second_range": ends}})
        assert found is None
        assert pr.population_check(rounds, pop, found)["clients_param_mismatch"] == 128
    assert pr.device_settings({}) == ((20.0, 60.0), 1.0)             # the simulator's default


def test_pair2_package_records_the_settings(tmp_path):
    """sanity.txt of a batch-time run names the models, the limits, x and the devices, read from the run YAML."""
    tag = "native_static_depth8_n96_tail9_pair2_s1"
    words = next(w for w in map(kc.split_words, kc.read_list(kc.LISTS_DIR / "pair2_batchtime_1A.txt")) if kc.tag_of(w) == tag)
    with tempfile.TemporaryDirectory(prefix=".s8-test-", dir=REPO / "results") as tmp:
        cfg = pf.YamlBuilder(Path(tmp)).build(pf.common_string("native").split() + words)[0]
    stages, lists, outdir = _fake_stage(tmp_path, "pair2_batchtime", [tag], _rounds(8))
    (outdir / "runs" / tag / "raw/label.yaml").write_text(yaml.safe_dump(_written_for(cfg, "pair2_batchtime", tag)),
                                                          encoding="utf-8")
    pop = tmp_path / "population.csv"
    pd.DataFrame({"client_id": [0, 1], "rtt": [20.0, 21.0], "dfix": [10.0, 10.0], "tau_d": [25.0, 25.0]}).to_csv(pop, index=False)
    dest = tmp_path / "packages"
    assert pr.package_stage("pair2_batchtime", outdir, dest, pop, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS) == 0
    members = _members(dest / "s8_pair2_batchtime_all.tar.gz")
    sanity = _sanity(members, tag, "pair2_batchtime")
    assert {k: sanity[k] for k in ("target_model", "draft_model", "max_requests", "verify_token_budget", "target_x",
                                   "device_range", "device_factor", "tail", "static_depth", "clients_param_mismatch")} == {
        "target_model": LLAMA_8B, "draft_model": LLAMA_1B,
        "max_requests": "20", "verify_token_budget": "180", "target_x": "7.0", "device_range": "20.0,60.0",
        "device_factor": "1", "tail": "9", "static_depth": "8", "clients_param_mismatch": "0"}
    assert not any(word in key for key in sanity for word in OUTCOME_WORDS)
    reduced = pd.read_csv(gzip.open(io.BytesIO(members[f"s8_pair2_batchtime_all/{tag}/rounds_reduced.csv.gz"])))
    assert list(reduced.columns) == pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS


@pytest.mark.parametrize("n, words, speeds, factor, other_factor, tau_d", [
    (16, "max128", "20.0,60.0", "1", "2", 25.0), (16, "max128_slow2", "10.0,30.0", "2", "1", 12.5),
    (128, "max128_slow2", "10.0,30.0", "2", "1", 12.5)])
def test_slower_devices_package_records_the_settings(tmp_path, n, words, speeds, factor, other_factor, tau_d):
    """As for pair2. The rounds have clients of 40 tokens/s, so the file of the standard devices has 25 ms per token for a
    run with factor 1, and 12.5 ms for a run with factor 2."""
    tag = f"native_static_depth8_n{n}_tail9_{words}_s2"
    x, questions, largest = SLOWER_BY_LOAD[n]
    cfg = _native_yaml(_stage_lines("slower_devices")[tag])
    stages, lists, outdir = _fake_stage(tmp_path, "slower_devices", [tag], _rounds(8))
    raw, pop = outdir / "runs" / tag / "raw/label.yaml", tmp_path / "population.csv"
    raw.write_text(yaml.safe_dump(_written_for(cfg, "slower_devices", tag)), encoding="utf-8")
    pd.DataFrame({"client_id": [0, 1], "rtt": [20.0, 21.0], "dfix": [10.0, 10.0], "tau_d": [tau_d, tau_d]}).to_csv(pop, index=False)

    def package(name: str) -> dict[str, bytes]:
        assert pr.package_stage("slower_devices", outdir, tmp_path / name, pop, stages_file=stages, lists_dir=lists,
                                catalog_fn=lambda ds, count: PROMPTS) == 0
        return _members(tmp_path / name / "s8_slower_devices_all.tar.gz")

    members = package("packages")
    sanity = _sanity(members, tag, "slower_devices")
    want = {"target_model": "Qwen/Qwen2.5-7B-Instruct", "draft_model": "Qwen/Qwen2.5-1.5B-Instruct", "max_requests": "128",
            "verify_token_budget": "100", "target_x": str(x), "num_clients": str(n), "questions_per_client": str(questions),
            "population_n_max": str(largest), "seed": "2", "split": "train", "verify_mode": "v1_native", "device_range": speeds,
            "device_factor": factor, "tail": "9", "static_depth": "8", "clients_checked": "2", "clients_param_mismatch": "0",
            "clients_not_in_population_file": "0"}
    assert {k: sanity[k] for k in want} == want
    assert not any(word in key for key in sanity for word in OUTCOME_WORDS)
    reduced = pd.read_csv(gzip.open(io.BytesIO(members[f"s8_slower_devices_all/{tag}/rounds_reduced.csv.gz"])))
    assert list(reduced.columns) == pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS
    cfg["clients"]["draft_tokens_per_second_range"] = [20.0 / float(other_factor), 60.0 / float(other_factor)]
    raw.write_text(yaml.safe_dump(cfg), encoding="utf-8")   # the devices of the YAML and not those of the tag
    sanity = _sanity(package("packages of another range"), tag, "slower_devices")
    assert sanity["device_factor"] == other_factor and sanity["clients_param_mismatch"] == "2"


def test_pair2_sanity_reads_the_run_yaml_and_not_the_tag(tmp_path):
    """Every setting in sanity.txt is the one in the YAML of the run, also when the tag stands for another value."""
    tag = "native_static_depth8_n96_tail9_pair2_s1"
    words = next(w for w in map(kc.split_words, kc.read_list(kc.LISTS_DIR / "pair2_batchtime_1A.txt")) if kc.tag_of(w) == tag)
    cfg = _native_yaml(words)
    cfg["models"].update(target="other/target", draft="other/draft", target_native_tail=16, target_verify_mode="other")
    cfg["verification_batching"].update(max_batch_size=32, verify_token_budget=77)
    cfg["simulation"].update(num_clients=48, seed=3, min_interactivity_tps=6.5, questions_per_client=3, population_n_max=2)
    cfg["dataset"]["split"] = "test"
    cfg["clients"]["draft_tokens_per_second_range"] = [5.0, 15.0]
    stages, lists, outdir = _fake_stage(tmp_path, "pair2_batchtime", [tag], _rounds(8))
    (outdir / "runs" / tag / "raw/label.yaml").write_text(yaml.safe_dump(_written_for(cfg, "pair2_batchtime", tag)),
                                                          encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage("pair2_batchtime", outdir, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS) == 0
    sanity = _sanity(_members(dest / "s8_pair2_batchtime_all.tar.gz"), tag, "pair2_batchtime")
    want = {"target_model": "other/target", "draft_model": "other/draft", "tail": "16", "verify_mode": "other",
            "max_requests": "32", "verify_token_budget": "77", "num_clients": "48", "seed": "3", "target_x": "6.5",
            "questions_per_client": "3", "population_n_max": "2", "split": "test", "device_range": "5.0,15.0", "device_factor": "4"}
    assert {key: sanity[key] for key in want} == want


def test_package_keeps_every_token_column_by_name():
    """Written out, so that a column that leaves the list of the kit shows before a run and not after it."""
    assert pr.TOKEN_COLUMNS == ["committed_token_ids", "proposed_token_ids"]
    assert {"N", "seed", "client_id", "sample_id", "round_id", "population_fingerprint", "verification_batch_id",
            "verification_batch_size", "verification_batch_token_cost", "verification_batch_service_ms",
            "verification_batch_measured_service_ms", "selected_gamma", "gamma", "accepted_length",
            "acceptance_right_censored", "useful_tokens", "generated_for_sample", "max_new_tokens", "reached_eos",
            "draft_latency_ms", "upload_ms", "download_ms", "server_arrival_ms", "batch_ready_ms", "batch_start_ms",
            "verify_finish_ms", "client_receive_ms", "wall_clock_time_ms", "rtt_ms", "draft_tokens_per_second",
            "draft_fixed_latency_ms", "experiment_warmup_end_ms", "experiment_measurement_end_ms",
            "in_measurement_window"} == set(pr.REDUCED_COLUMNS)


def test_loadsweep_repeat_run_is_packed_alone(tmp_path):
    tags = ["native_static_depth4_n16_tail8_s1_repeat", "native_static_depth4_n8_tail8_s1"]
    status, dest = _package(tmp_path, "loadsweep", tags)
    assert status == 0
    repeat = _members(dest / "s8_loadsweep_repeat.tar.gz")
    main = _members(dest / "s8_loadsweep_main.tar.gz")
    assert any(tags[0] in name for name in repeat) and not any(tags[1] in name for name in repeat)
    assert any(tags[1] in name for name in main) and not any(tags[0] in name for name in main)
    reduced = pd.read_csv(gzip.open(io.BytesIO(
        main[f"s8_loadsweep_main/{tags[1]}/rounds_reduced.csv.gz"])))
    assert "committed_token_ids" not in reduced.columns  # token ids only for the deeper-depth stages


def test_tailscan_package_keeps_tokens_and_both_runs_of_a_setting(tmp_path):
    tags = ["native_static_depth4_n64_tail5_s1", "native_static_depth4_n64_tail5_s1_repeat"]
    status, dest = _package(tmp_path, "tailscan", tags)
    assert status == 0 and [p.name for p in sorted(dest.iterdir())] == [
        "s8_tailscan_all.tar.gz", "s8_tailscan_all.tar.gz.sha256"]
    members = _members(dest / "s8_tailscan_all.tar.gz")
    for tag in tags:
        reduced = pd.read_csv(gzip.open(io.BytesIO(members[f"s8_tailscan_all/{tag}/rounds_reduced.csv.gz"])))
        assert list(reduced.columns) == pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS
        sanity = _sanity(members, tag, "tailscan")
        assert sanity["tag"] == tag and sanity["tail"] == "5" and sanity["static_depth"] == "4"


def _wisp_stage(tmp_path: Path, df: pd.DataFrame, log: str | None) -> tuple[str, Path, Path, Path]:
    """One wisp run of a fan-out stage with these rounds and this decision log text (None: no log)."""
    tag = "fanout_wisp_stop_n64_s1"
    stages, lists, outdir = _fake_stage(tmp_path, "wisp_fanout_high_load", [tag], df)
    stages.write_text(stages.read_text().replace(" native ", " fanout "), encoding="utf-8")
    raw = outdir / "runs" / tag / "raw"
    cfg = yaml.safe_load((raw / "label.yaml").read_text(encoding="utf-8"))
    cfg["dataset"]["split"] = "test"
    cfg["verification_batching"] = {"scheduler": "wisp"}
    (raw / "label.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    if log is not None:
        (raw / "label_artifacts/wisp_decisions.csv").write_text(log, encoding="utf-8")
    return tag, stages, lists, outdir


def _package_wisp(tmp_path, log_rows: int | None):
    """Package one wisp run whose decision log has log_rows rows (None: no log)."""
    df = _rounds()
    log = None if log_rows is None else pd.DataFrame({"batch_id": range(log_rows), "client_id": 0}).to_csv(index=False)
    tag, stages, lists, outdir = _wisp_stage(tmp_path, df, log)
    splits = []

    def catalog(ds, count):
        splits.append(ds["split"])
        return PROMPTS[:count]

    status = pr.package_stage("wisp_fanout_high_load", outdir, tmp_path / "packages", stages_file=stages, lists_dir=lists,
                              catalog_fn=catalog)
    assert splits == ["test"]   # the catalog comes from the split of the run, not from the split of the other stages
    members = _members(tmp_path / "packages/s8_wisp_fanout_high_load_all.tar.gz")
    return status, members, _sanity(members, tag, "wisp_fanout_high_load"), f"s8_wisp_fanout_high_load_all/{tag}/", len(df)


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("arm, scheduler", [("static_depth4", "capacity_knapsack"), ("fcfs_depth4", "fcfs"),
                                            ("lift", "capacity_knapsack")])
def test_fanout_package_has_one_line_per_round_with_the_client(_simulator, monkeypatch, tmp_path, arm, scheduler):
    """Rounds of the real simulator for a shipped fan-out line: the package keeps all of them, with the client, the
    batch, the window flag, the policy and the batch order, so that the rounds of each client can be counted."""
    tag = f"fanout_{arm}_n48_s1"
    cfg = crc.config_of_line(*crc.line_of_tag(tag)[1:])
    df = _simulate(_simulator, monkeypatch, tmp_path, cfg, "run", wall_clock=True)
    df["prompt"] = "p"
    status, dest = _package(tmp_path, "wisp_fanout_high_load", [tag], df=df)
    assert status == 0   # no column of the package is missing in the rounds of the simulator
    members = _members(dest / "s8_wisp_fanout_high_load_all.tar.gz")
    packed = pd.read_csv(gzip.open(io.BytesIO(members[f"s8_wisp_fanout_high_load_all/{tag}/rounds_reduced.csv.gz"])))
    assert list(packed.columns) == pr.REDUCED_COLUMNS + pr.PAPER_COLUMNS
    assert len(packed) == len(df) > 500 and not packed.duplicated(["client_id", "sample_id", "round_id"]).any()
    assert set(packed["client_id"]) == set(range(48)) and not packed["client_id"].isna().any()
    inside = df[df["in_measurement_window"]].groupby("client_id").size()
    assert packed[packed["in_measurement_window"]].groupby("client_id").size().to_dict() == inside.to_dict()
    assert packed.groupby("verification_batch_id").size().eq(packed.groupby("verification_batch_id")["verification_batch_size"].first()).all()
    assert set(packed["verification_scheduler"]) == {scheduler}
    assert set(packed["controller_policy"]) == {"capacity_dpp" if arm == "lift" else "fixed_gamma"}


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("stage", kc.PAPER_STAGES)
def test_the_simulator_runs_the_wisp_lines_of_every_stage(_simulator, monkeypatch, tmp_path, stage):
    """Both wisp arms of the first load of each stage, with the YAML of the shipped list line."""
    job = next(j for j in kc.read_stages() if j.stage == stage)
    for name in (job.list_a, job.list_b):
        line = next(line for line in kc.read_list(kc.LISTS_DIR / name) if "--policies wisp" in line)
        cfg = crc.config_of_line(job.mode, line)
        df = _simulate(_simulator, monkeypatch, tmp_path, cfg, "run")
        assert len(df) > 100 and set(df["controller_policy"]) == set(df["verification_scheduler"]) == {"wisp"}
        assert set(df["client_id"]) == set(range(cfg["simulation"]["num_clients"]))
        assert df["verification_batch_token_cost"].max() <= cfg["verification_batching"]["verify_token_budget"]


def test_package_holds_the_decision_log(tmp_path, capsys):
    rows = len(_rounds())
    status, members, sanity, prefix, rounds = _package_wisp(tmp_path, rows)
    assert status == 0 and "problems" not in capsys.readouterr().out
    log = pd.read_csv(gzip.open(io.BytesIO(members[prefix + "wisp_decisions.csv.gz"])))
    assert len(log) == rows == rounds
    assert sanity["decision_rows"] == sanity["served_requests"] == str(rows) and sanity["problems"] == "none"
    assert sanity["split"] == "test" and sanity["rows_prompt_not_in_catalog"] == "0" and sanity["static_depth"] == "n/a"
    for key in sanity:
        assert not any(word in key for word in OUTCOME_WORDS), key


@pytest.mark.parametrize("rows, problem", [(None, "wisp_decisions.csv missing"), (3, "wisp_decisions.csv has 3 rows for")])
def test_package_reports_a_bad_decision_log(tmp_path, capsys, rows, problem):
    status, members, sanity, prefix, _ = _package_wisp(tmp_path, rows)
    assert status == 1 and "packaged exit=0 problems" in capsys.readouterr().out
    assert problem in sanity["problems"]
    assert sanity["decision_rows"] == ("missing" if rows is None else str(rows))


def test_sanity_reads_the_run_yaml_and_not_the_tag(tmp_path):
    stage, tag = "wisp_native_n128", "native_static_depth4_n128_tail8_s1"
    stages, lists, outdir = _fake_stage(tmp_path, stage, [tag])
    path = outdir / "runs" / tag / "raw/label.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["models"]["target_native_tail"], cfg["simulation"]["seed"], cfg["dataset"]["split"] = 5, 7, "test"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    pr.package_stage(stage, outdir, tmp_path / "packages", stages_file=stages, lists_dir=lists,
                     catalog_fn=lambda ds, count: PROMPTS[:count])
    sanity = _sanity(_members(tmp_path / f"packages/s8_{stage}_all.tar.gz"), tag, stage)
    assert (sanity["tail"], sanity["seed"], sanity["split"], sanity["num_clients"]) == ("5", "7", "test", str(N))


def test_package_keeps_every_column_by_name():
    """Written out, so that a column dropped from the lists of package_runs.py shows before a run is packed."""
    assert pr.PAPER_COLUMNS == ["controller_policy", "verification_scheduler"]
    assert pr.REDUCED_COLUMNS == [
        "N", "seed", "client_id", "sample_id", "round_id", "population_fingerprint", "verification_batch_id",
        "verification_batch_size", "verification_batch_token_cost", "verification_batch_service_ms",
        "verification_batch_measured_service_ms", "selected_gamma", "gamma", "accepted_length", "acceptance_right_censored",
        "useful_tokens", "generated_for_sample", "max_new_tokens", "reached_eos", "draft_latency_ms", "upload_ms", "download_ms",
        "server_arrival_ms", "batch_ready_ms", "batch_start_ms", "verify_finish_ms", "client_receive_ms", "wall_clock_time_ms",
        "rtt_ms", "draft_tokens_per_second", "draft_fixed_latency_ms", "experiment_warmup_end_ms", "experiment_measurement_end_ms",
        "in_measurement_window"]


def test_package_checks_the_depth_of_the_fcfs_arm(tmp_path):
    tag = "native_fcfs_depth4_n64_tail8_s1"
    _, dest = _package(tmp_path, "wisp_native_n128", [tag])
    sanity = _sanity(_members(dest / "s8_wisp_native_n128_all.tar.gz"), tag, "wisp_native_n128")
    assert sanity["static_depth"] == "4" and sanity["static_rounds_not_fixed_depth_or_last_round_cut"] == "0"
    assert "decision_rows" not in sanity


def test_stages_with_the_same_tag_stay_apart(tmp_path, capsys):
    """Every stage has its own output folder and tarball, and a run of another stage with the same tag is reported."""
    tag, stages = "fanout_static_depth4_n64_s1", ("fanout_batchlog", "wisp_fanout_high_load")
    for stage in stages:
        (tmp_path / stage).mkdir()
        stages_file, lists, outdir = _fake_stage(tmp_path / stage, stage, [tag])
        stages_file.write_text(stages_file.read_text().replace(" native ", " fanout "), encoding="utf-8")
        path = outdir / "runs" / tag / "raw/label.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["simulation"]["output_csv"] = f"results/s8/{stage}/runs/{tag}/raw/label.csv"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def package(stage, outdir_stage, dest):
        base = tmp_path / stage
        return pr.package_stage(stage, tmp_path / outdir_stage / "out", tmp_path / dest, stages_file=base / "stages.txt",
                                lists_dir=base / "lists", catalog_fn=lambda ds, count: PROMPTS[:count])

    assert [package(stage, stage, "packages") for stage in stages] == [0, 0]   # two tarballs side by side in one folder
    for stage in stages:
        sanity = _sanity(_members(tmp_path / f"packages/s8_{stage}_all.tar.gz"), tag, stage)
        assert (sanity["stage"], sanity["tag"], sanity["problems"]) == (stage, tag, "none")
    capsys.readouterr()
    assert package(stages[1], stages[0], "mixed") == 1   # the output folder of the other stage
    assert capsys.readouterr().out.startswith(f"{tag} packaged exit=0 problems")
    sanity = _sanity(_members(tmp_path / f"mixed/s8_{stages[1]}_all.tar.gz"), tag, stages[1])
    assert sanity["problems"] == f"the run was not written for stage {stages[1]}"


def test_missing_run_and_existing_tarball(tmp_path, capsys):
    stages, lists, outdir = _fake_stage(tmp_path, "tailcheck", ["native_static_depth4_n64_tail8_s1"])
    (lists / "x_1A.txt").write_text("--tag native_static_depth4_n64_tail8_s1\n--tag native_static_depth4_n64_tail16_s1\n")
    dest = tmp_path / "packages"
    status = pr.package_stage("tailcheck", outdir, dest, stages_file=stages, lists_dir=lists,
                              catalog_fn=lambda ds, count: PROMPTS[:count])
    assert status == 3
    assert "native_static_depth4_n64_tail16_s1 missing" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not overwritten"):
        pr.package_stage("tailcheck", outdir, dest, stages_file=stages, lists_dir=lists,
                         catalog_fn=lambda ds, count: PROMPTS[:count])


def test_missing_column_is_reported(tmp_path):
    df = _rounds().drop(columns=["batch_ready_ms"])
    status, dest = _package(tmp_path, "tailcheck", ["native_static_depth4_n64_tail8_s1"], df=df)
    assert status == 1
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), "native_static_depth4_n64_tail8_s1", "tailcheck")
    assert sanity["missing_columns"] == "batch_ready_ms"


# --- the numbers of the rounds file as written -------------------------------------

EXACT = "483.96800585324917"   # a time as the simulator wrote it; the default parser of pandas 2 reads it one ULP higher


def _exact_rounds() -> pd.DataFrame:
    """Rounds whose first request found the verifier idle: it arrived, was ready and was served at the one time EXACT."""
    df = _rounds()
    df.loc[0, ["server_arrival_ms", "batch_ready_ms", "batch_start_ms"]] = float(EXACT)
    return df


def _log_for(df: pd.DataFrame) -> str:
    """A decision log with one row per round; the first request was decided at EXACT."""
    return "batch_id,client_id,decision_ms\n" + "".join(f"{i},0,{EXACT if i == 0 else '1000.5'}\n" for i in range(len(df)))


def _csv_rows(gz: bytes) -> list[dict[str, str]]:
    """Rows of a gzipped CSV as text, read with the csv module and not with pandas."""
    return list(csv.DictReader(io.StringIO(gzip.decompress(gz).decode("utf-8"), newline="")))


def _pack_exact(tmp_path: Path) -> tuple[str, int, Path]:
    df = _exact_rounds()
    tag, stages, lists, outdir = _wisp_stage(tmp_path, df, _log_for(df))
    with (outdir / "runs" / tag / "raw/label.csv").open(newline="", encoding="utf-8") as handle:
        assert next(csv.DictReader(handle))["batch_start_ms"] == EXACT   # the raw file holds the text
    dest = tmp_path / "packages"
    status = pr.package_stage("wisp_fanout_high_load", outdir, dest, stages_file=stages, lists_dir=lists,
                              catalog_fn=lambda ds, count: PROMPTS[:count])
    return tag, status, dest


def test_package_keeps_the_numbers_as_written(tmp_path):
    tag, status, dest = _pack_exact(tmp_path)
    assert status == 0
    members = _members(dest / "s8_wisp_fanout_high_load_all.tar.gz")
    prefix = f"s8_wisp_fanout_high_load_all/{tag}/"
    first = _csv_rows(members[prefix + "rounds_reduced.csv.gz"])[0]
    decided = _csv_rows(members[prefix + "wisp_decisions.csv.gz"])[0]["decision_ms"]
    assert first["server_arrival_ms"] == first["batch_ready_ms"] == first["batch_start_ms"] == decided == EXACT
    assert float(first["server_arrival_ms"]) == float(decided)   # arrived at the time of the decision, not after it


def _no_tarball(dest: Path) -> bool:
    return not [p.name for p in dest.glob("*") if ".tar.gz" in p.name]


def test_package_refuses_a_raw_read_one_ulp_off(tmp_path, monkeypatch, capsys):
    """A reader that moves one number by one ULP, as the default parser of pandas 2 did: no tarball, and the message names
    the run and the column and no value."""
    read_csv = pd.read_csv

    def one_ulp_off(path, *args, **kwargs):
        df = read_csv(path, *args, **kwargs)
        if Path(path).name == "label.csv":
            df.loc[0, "batch_start_ms"] = math.nextafter(float(df.loc[0, "batch_start_ms"]), math.inf)
        return df

    monkeypatch.setattr(pd, "read_csv", one_ulp_off)
    tag, status, dest = _pack_exact(tmp_path)
    out = capsys.readouterr().out
    assert status == 4 and _no_tarball(dest), out
    assert f"{tag} differs from its raw rounds file in: batch_start_ms" in out.splitlines()
    assert "483.968" not in out and "1000.5" not in out


@pytest.mark.parametrize("column, change", [
    ("batch_start_ms", lambda v: math.nextafter(float(v), math.inf)),   # one ULP up
    ("server_arrival_ms", lambda v: math.nextafter(float(v), -math.inf)),   # one ULP down
    ("N", lambda v: int(v) + 1),   # not in the raw file: filled from the run YAML
    ("verification_batch_size", lambda v: int(v) + 1),
    ("reached_eos", lambda v: not v),
    ("sample_id", lambda v: v + "0"),
    ("upload_ms", lambda v: float("nan")),   # an empty cell where the raw file has a number
])
def test_package_refuses_a_written_file_that_differs(tmp_path, monkeypatch, capsys, column, change):
    to_csv = pd.DataFrame.to_csv

    def changed(self, *args, **kwargs):
        if "prompt" not in self.columns and column in self.columns:   # the reduced rounds, as the packager writes them
            self = self.copy()
            self[column] = self[column].astype(object)
            self.loc[self.index[0], column] = change(self.loc[self.index[0], column])
        return to_csv(self, *args, **kwargs)

    df = _exact_rounds()
    tag, stages, lists, outdir = _wisp_stage(tmp_path, df, _log_for(df))
    monkeypatch.setattr(pd.DataFrame, "to_csv", changed)
    dest = tmp_path / "packages"
    status = pr.package_stage("wisp_fanout_high_load", outdir, dest, stages_file=stages, lists_dir=lists,
                              catalog_fn=lambda ds, count: PROMPTS[:count])
    out = capsys.readouterr().out
    assert status == 4 and _no_tarball(dest), out
    assert f"{tag} differs from its raw rounds file in: {column}" in out.splitlines()


def test_package_keeps_empty_cells_and_every_kind_of_column(tmp_path):
    """Empty cells stay empty, integers stay integers, booleans and token ids keep their text, in a native stage with tokens."""
    df = _rounds()
    df["verification_batch_measured_service_ms"] = df["verification_batch_measured_service_ms"].astype(object)
    df.loc[1, ["verification_batch_measured_service_ms", "population_fingerprint", "committed_token_ids"]] = None
    df.loc[2, "reached_eos"] = True
    tag = "native_static_depth4_n64_tail8_s1"
    status, dest = _package(tmp_path, "tailcheck", [tag], df=df)
    assert status == 0
    with (tmp_path / "out/runs" / tag / "raw/label.csv").open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    packed = _csv_rows(_members(dest / "s8_tailcheck_all.tar.gz")[f"s8_tailcheck_all/{tag}/rounds_reduced.csv.gz"])
    assert len(packed) == len(raw)
    kept = [c for c in pr.REDUCED_COLUMNS + pr.TOKEN_COLUMNS if c not in ("N", "seed")]
    assert [{c: row[c] for c in kept} for row in packed] == [{c: row[c] for c in kept} for row in raw]
    assert packed[1]["verification_batch_measured_service_ms"] == packed[1]["committed_token_ids"] == ""
    assert packed[2]["reached_eos"] == "True" and packed[0]["committed_token_ids"] == "[1, 2]"
    assert {row["N"] for row in packed} == {str(N)} and {row["seed"] for row in packed} == {"1"}


OLD_SANITY_KEYS = {   # the keys of sanity.txt as the scripts that read packages know them, in this order
    "native": ["tag", "stage", "mode", "exit", "commit", "tree_clean", "job", "slot", "node", "companion_runs",
               "missing_columns", "verify_mode", "tail", "split", "require_full_catalog", "num_clients", "questions_per_client",
               "population_n_max", "seed", "target_model", "draft_model", "max_requests", "verify_token_budget", "target_x",
               "device_range", "device_factor", "catalog_prompts", "prompt_catalog_sha256", "rows_prompt_not_in_catalog",
               "population_fingerprint", "clients_checked", "clients_param_mismatch", "clients_not_in_population_file",
               "clients_catalog_ran_out", "clients_last_receive_over_5s_before_window_end", "static_depth",
               "static_rounds_not_fixed_depth_or_last_round_cut", "problems"],
    "wisp": ["tag", "stage", "mode", "exit", "commit", "tree_clean", "job", "slot", "node", "companion_runs",
             "missing_columns", "verify_mode", "tail", "split", "require_full_catalog", "num_clients", "questions_per_client",
             "population_n_max", "seed", "target_model", "draft_model", "max_requests", "verify_token_budget", "target_x",
             "device_range", "device_factor", "catalog_prompts", "prompt_catalog_sha256", "rows_prompt_not_in_catalog",
             "population_fingerprint", "clients_catalog_ran_out", "clients_last_receive_over_5s_before_window_end",
             "static_depth", "decision_rows", "served_requests", "problems"],
    "agreement": ["tag", "stage", "mode", "exit", "commit", "tree_clean", "job", "slot", "node", "companion_runs", "split",
                  "num_prompts", "prompt_catalog_sha256", "max_tokens", "problems"],
}


def _sanity_lines(members: dict[str, bytes], tag: str, stage: str) -> list[tuple[str, str]]:
    return [tuple(line.split("=", 1)) for line in members[f"s8_{stage}_all/{tag}/sanity.txt"].decode().splitlines()]


def test_sanity_names_the_pandas_version_and_the_packager(tmp_path):
    """Two keys after every key of the old format: the pandas that read the rounds and the sha256 of package_runs.py."""
    tag = "native_static_depth4_n64_tail8_s1"
    pop = tmp_path / "population.csv"
    pd.DataFrame({"client_id": [0, 1], "rtt": [20.0, 21.0], "dfix": [10.0, 10.0], "tau_d": [25.0, 25.0]}).to_csv(pop, index=False)
    for kind in OLD_SANITY_KEYS:
        (tmp_path / kind).mkdir()
    _, dest = _package(tmp_path / "native", "tailcheck", [tag], population=pop)
    found = {"native": _sanity_lines(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")}
    _, members, _, _, _ = _package_wisp(tmp_path / "wisp", len(_rounds()))
    found["wisp"] = _sanity_lines(members, "fanout_wisp_stop_n64_s1", "wisp_fanout_high_load")
    _, dest = _package_agreement(tmp_path / "agreement")
    found["agreement"] = _sanity_lines(_members(dest / "s8_agreement_all.tar.gz"), "agreement_train", "agreement")
    packager = hashlib.sha256((KIT / "package_runs.py").read_bytes()).hexdigest()
    for kind, lines in found.items():
        assert [key for key, _ in lines] == OLD_SANITY_KEYS[kind] + ["pandas_version", "packager_sha256"], kind
        assert lines[-2:] == [("pandas_version", pd.__version__), ("packager_sha256", packager)], kind


def test_run_meta_is_copied_byte_for_byte(tmp_path):
    """The scripts that read the packages know a run by the bytes of run.meta, so a second packing keeps them."""
    tag = "native_static_depth4_n64_tail8_s1"
    stages, lists, outdir = _fake_stage(tmp_path, "tailcheck", [tag])
    meta = outdir / "runs" / f"{tag}.meta"
    meta.write_bytes(meta.read_bytes() + b"note= two  spaces\t\r\nlast line without end")
    dest = tmp_path / "packages"
    assert pr.package_stage("tailcheck", outdir, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS[:count]) == 0
    assert _members(dest / "s8_tailcheck_all.tar.gz")[f"s8_tailcheck_all/{tag}/run.meta"] == meta.read_bytes()


def _listing(folder: Path) -> dict[str, str]:
    """sha256 of every file under folder, and every folder, by path."""
    return {str(p.relative_to(folder)): "folder" if p.is_dir() else hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*"))}


def test_packing_again_changes_nothing_where_the_stage_ran(tmp_path, capsys):
    """A stage with gate repack is packed from the output folder of another worktree into a folder of this one."""
    (tmp_path / "ran").mkdir()
    df = _exact_rounds()
    tag, stages, lists, outdir = _wisp_stage(tmp_path / "ran", df, _log_for(df))
    stages.write_text(stages.read_text().replace(" open ", " repack "), encoding="utf-8")
    assert [job.gate for job in kc.read_stages(stages)] == ["repack"]
    before = _listing(tmp_path / "ran")
    dest = tmp_path / "new worktree/results/s8/packages_repack"
    assert pr.package_stage("wisp_fanout_high_load", outdir, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS[:count]) == 0
    assert _listing(tmp_path / "ran") == before
    assert sorted(p.name for p in dest.iterdir()) == ["s8_wisp_fanout_high_load_all.tar.gz",
                                                      "s8_wisp_fanout_high_load_all.tar.gz.sha256"]
    with pytest.raises(SystemExit, match="not overwritten"):   # a second packing into the same folder
        pr.package_stage("wisp_fanout_high_load", outdir, dest, stages_file=stages, lists_dir=lists,
                         catalog_fn=lambda ds, count: PROMPTS[:count])
    assert _listing(tmp_path / "ran") == before


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("stage, tag", [("wisp_fanout_grid", "fanout_wisp_stop_n1_s1"),
                                        ("wisp_native_rest", "native_wisp_stop_n16_tail8_s1")])
def test_package_of_the_files_the_simulator_writes(_simulator, monkeypatch, tmp_path, stage, tag):
    """The rounds CSV and the decision log written by the simulator itself, for a shipped wisp line at a light load, where
    many requests find the verifier idle: the package passes, every kept cell has the text of the raw file, and in the
    package no request is served before it arrived."""
    mode, line = crc.line_of_tag(tag)[1:]
    stages, lists, outdir = _fake_stage(tmp_path, stage, [tag])
    stages.write_text(stages.read_text().replace(" native ", f" {mode} "), encoding="utf-8")
    raw = outdir / "runs" / tag / "raw"
    cfg = crc.config_of_line(mode, line)
    cfg["simulation"]["output_csv"] = str(raw / "label.csv")
    _simulate(_simulator, monkeypatch, tmp_path, cfg, "run", wall_clock=True, write=True)
    (raw / "label.yaml").write_text(yaml.safe_dump(_written_for(cfg, stage, tag)), encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage(stage, outdir, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: [f"p{i}" for i in range(count)]) == 0
    members = _members(dest / f"s8_{stage}_all.tar.gz")
    packed = _csv_rows(members[f"s8_{stage}_all/{tag}/rounds_reduced.csv.gz"])
    with (raw / "label.csv").open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    kept = [c for c in pr.REDUCED_COLUMNS + pr.PAPER_COLUMNS if c not in ("N", "seed")]
    assert [{c: row[c] for c in kept} for row in packed] == [{c: row[c] for c in kept} for row in written]
    arrival = {(row["verification_batch_id"], row["client_id"]): float(row["server_arrival_ms"]) for row in packed}
    decisions = _csv_rows(members[f"s8_{stage}_all/{tag}/wisp_decisions.csv.gz"])
    assert len(decisions) == len(packed) >= 80
    at_decision = [arrival[d["batch_id"], d["client_id"]] == float(d["decision_ms"]) for d in decisions]
    assert all(arrival[d["batch_id"], d["client_id"]] <= float(d["decision_ms"]) for d in decisions)
    assert sum(at_decision) >= 20, sum(at_decision)   # the case that matters: served at the moment of arrival


# --- shared definitions and agreement ------------------------------------------------

def test_prompt_catalog_hash_definition():
    assert kc.prompt_catalog_sha256(["a", "é"]) == hashlib.sha256('["a","é"]'.encode()).hexdigest()


def test_catalog_index():
    assert kc.catalog_index("gsm8k-train-7423") == 7423
    with pytest.raises(ValueError):
        kc.catalog_index("gsm8k-train-x")


def test_layout_by_load():
    assert kc.layout_for_n(64) == {"questions_per_client": 116, "population_n_max": 64}
    assert kc.layout_for_n(96) == {"questions_per_client": 58, "population_n_max": 128}
    assert 116 * 64 == 58 * 128 == 7424 <= 7473


def test_draft_argmax_alignment():
    """The draft token at continuation position p is the argmax after context + continuation[:p]."""
    torch = pytest.importorskip("torch")
    from agreement_by_position import draft_argmax

    class NextIsPlusOne:
        def __call__(self, input_ids, use_cache, return_dict):
            vocab = 64
            logits = torch.full((1, input_ids.shape[1], vocab), -1.0)
            for i, t in enumerate(input_ids[0].tolist()):
                logits[0, i, (t + 1) % vocab] = 1.0
            return type("Out", (), {"logits": logits})()

    context, continuation = [5, 6, 7], [8, 9, 30, 31]
    assert draft_argmax(NextIsPlusOne(), "cpu", context, continuation) == [8, 9, 10, 31]
    assert draft_argmax(NextIsPlusOne(), "cpu", context, []) == []


def _package_agreement(tmp_path: Path) -> tuple[int, Path]:
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "a_1A.txt").write_text("--split train --num-prompts 7424 --tag agreement_train\n", encoding="utf-8")
    stages = tmp_path / "stages.txt"
    stages.write_text("agreement 1 agreement 01:00:00 open a_1A.txt -\n", encoding="utf-8")
    outdir = tmp_path / "out"
    run = outdir / "runs" / "agreement_train"
    run.mkdir(parents=True)
    (run / "gsm8k_train_agreement_by_position.csv.gz").write_bytes(gzip.compress(b"split,pos\ntrain,0\n"))
    (run / "meta.json").write_text('{"split": "train", "num_prompts": 7424, "prompt_catalog_sha256": "h", '
                                   '"max_tokens": 192, "tree_clean": true}', encoding="utf-8")
    (outdir / "runs/agreement_train.log").write_text("wrote x\n", encoding="utf-8")
    (outdir / "runs/agreement_train.meta").write_text("tag=agreement_train\njob=1\nslot=A\nexit=0\n", encoding="utf-8")
    dest = tmp_path / "packages"
    return pr.package_stage("agreement", outdir, dest, stages_file=stages, lists_dir=lists), dest


def test_package_agreement_stage(tmp_path, capsys):
    status, dest = _package_agreement(tmp_path)
    assert status == 0
    members = _members(dest / "s8_agreement_all.tar.gz")
    assert "s8_agreement_all/agreement_train/gsm8k_train_agreement_by_position.csv.gz" in members
    sanity = _sanity(members, "agreement_train", "agreement")
    assert sanity["num_prompts"] == "7424" and sanity["exit"] == "0" and sanity["problems"] == "none"


# --- clean-tree field in a real git repository ---------------------------------

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@invalid", "-c", "commit.gpgsign=false"]


def _git_repo(path: Path) -> Path:
    subprocess.run(GIT + ["init", "-q", str(path)], check=True)
    subprocess.run(GIT + ["add", "-A"], cwd=path, check=True)
    subprocess.run(GIT + ["commit", "-q", "-m", "base"], cwd=path, check=True)
    return path


def test_status_pathspec_is_the_same_in_bash_and_python():
    assert kc.STATUS_PATHSPEC == ("--", ".", ":(exclude)results/s8")
    text = (KIT / "seq_slots_s8.sh").read_text(encoding="utf-8")
    assert "git status --short -- . ':(exclude)results/s8'" in text
    assert "results/s8" == kc.RESULTS_DIR


def test_tree_clean_ignores_only_the_kit_output(tmp_path):
    repo = tmp_path / "repo"
    (repo / "legacy/src").mkdir(parents=True)
    (repo / "legacy/src/mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "results").mkdir()
    (repo / "results/old.txt").write_text("tracked result\n", encoding="utf-8")
    _git_repo(repo)
    assert kc.git_tree_clean(repo) is True
    (repo / "results/s8/smoke/jobs").mkdir(parents=True)
    (repo / "results/s8/smoke/jobs/smoke_1_123.out").write_text("smoke exit=0\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is True                   # the kit's own output
    (repo / "legacy/src/stray.py").write_text("y = 2\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is False                  # an untracked module still shows
    (repo / "legacy/src/stray.py").unlink()
    (repo / "results/s8_other.txt").write_text("z\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is False                  # only results/s8 itself is left out
    (repo / "results/s8_other.txt").unlink()
    (repo / "legacy/src/mod.py").write_text("x = 3\n", encoding="utf-8")
    assert kc.git_tree_clean(repo) is False                  # a changed tracked file shows
    plain = tmp_path / "plain"
    plain.mkdir()
    assert kc.git_tree_clean(plain) == "unknown"            # not a repository: never reported clean


def test_tree_stays_clean_while_a_stage_is_checked(tmp_path):
    """A job may start while submit_s8.sh checks the next stage in the same worktree: at every line that the check or
    compare_run_config.py builds, the tree must read clean."""
    repo, _ = _submit_repo(tmp_path)
    (repo / "results/old.txt").write_text("tracked result\n", encoding="utf-8")
    shutil.copy2(REPO / ".gitignore", repo)
    _git_repo(repo)
    script = '''
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "scripts/s8")
import compare_run_config as crc, preflight as pf, s8_common as kc
build, seen = pf.YamlBuilder.build, []
def watched(self, words):
    out = build(self, words)
    seen.append((kc.git_tree_clean(kc.REPO_ROOT), len(list(self.scratch.rglob("*.json"))) > 0))
    return out
pf.YamlBuilder.build = watched
assert pf.main(["--split-rows", "7473", "--stage", "wisp_native_n128"]) == 0
checked = len(seen)
crc.config_of_line(*crc.line_of_tag("native_lift_n128_tail8_s1")[1:])
print(checked >= 15, len(seen) - checked, set(seen))
'''
    r = subprocess.run([sys.executable, "-c", script], cwd=str(repo), capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == "True 1 {(True, True)}"
    assert not list((repo / "results").rglob(".s8-*"))


def test_tree_stays_clean_while_a_second_pair_stage_is_checked(tmp_path):
    """A job may start while submit_s8.sh checks the next stage in the same worktree: at every line that the check
    builds, the tree must read clean, in the shell and in Python."""
    repo, _ = _submit_repo(tmp_path)
    (repo / "results/old.txt").write_text("tracked result\n", encoding="utf-8")
    shutil.copy2(REPO / ".gitignore", repo)
    _git_repo(repo)
    script = '''
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "scripts/s8")
import preflight as pf, s8_common as kc
build, seen = pf.YamlBuilder.build, []
def watched(self, words):
    out = build(self, words)
    seen.append((kc.git_tree_clean(kc.REPO_ROOT), len(list(self.scratch.rglob("*.json"))) > 0))
    return out
pf.YamlBuilder.build = watched
assert pf.main(["--split-rows", "7473", "--stage", "pair2_batchtime"]) == 0
print(len(seen), set(seen))
'''
    r = subprocess.run([sys.executable, "-c", script], cwd=str(repo), capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == "16 {(True, True)}"   # two builds for each of the 8 lines
    assert not list((repo / "results").rglob(".s8-preflight-*"))


@pytest.mark.parametrize("stray", [False, True])
def test_tree_clean_reaches_sanity_from_a_real_launch(tmp_path, stray):
    """Slurm creates results/s8/<stage>/jobs/<job>.out before the launcher runs: the run must still
    read tree_clean=yes in sanity.txt, and a stray file elsewhere must read no."""
    repo = _git_repo(_fake_repo(tmp_path))
    out = "results/s8/tailcheck"
    (repo / out / "jobs").mkdir(parents=True)
    (repo / out / "jobs/tailcheck_1_4242.out").write_text("", encoding="utf-8")
    tag = "native_static_depth4_n64_tail8_s1"
    (repo / "c.txt").write_text(f"--set x=1 --tag {tag}\n", encoding="utf-8")
    subprocess.run(GIT + ["add", "c.txt"], cwd=repo, check=True)
    subprocess.run(GIT + ["commit", "-q", "-m", "list"], cwd=repo, check=True)
    if stray:
        (repo / "legacy").mkdir()
        (repo / "legacy/stray.py").write_text("y = 2\n", encoding="utf-8")
    env = {**os.environ, "AUCSPEC_REPO": str(repo), "SLURM_JOB_ID": "4242", "S8_TEST": "1", "S8_SLOT_STAGGER": "0"}
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", out, "c.txt"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.stdout.splitlines()[0] == f"{tag} exit=0", r.stdout + r.stderr
    _write_raw(repo / out / "runs" / tag, tag)
    lists = tmp_path / "lists"
    lists.mkdir()
    shutil.copy2(repo / "c.txt", lists / "c_1A.txt")
    stages = tmp_path / "stages.txt"
    stages.write_text("tailcheck 1 native 01:00:00 open c_1A.txt -\n", encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage("tailcheck", repo / out, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS[:count]) == 0
    sanity = _sanity(_members(dest / "s8_tailcheck_all.tar.gz"), tag, "tailcheck")
    assert sanity["tree_clean"] == ("no" if stray else "yes")
    assert len(sanity["commit"]) == 40


@pytest.mark.parametrize("text, expected", [
    ("status_rc=0\nstatus_short_begin\nstatus_short_end\n", "yes"),
    ("status_rc=0\nstatus_short_begin\n?? stray.py\nstatus_short_end\n", "no"),
    ("status_rc=128\nstatus_short_begin\nfatal: not a git repository\nstatus_short_end\n", "unknown"),
    ("status_short_begin\nstatus_short_end\n", "unknown"),  # no exit code recorded
])
def test_slot_meta_tree_clean(tmp_path, text, expected):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/run_meta_7_A.txt").write_text("job=7\nslot=A\n" + text, encoding="utf-8")
    assert pr.slot_meta(tmp_path, "7", "A")["tree_clean"] == expected


def test_launcher_records_unknown_when_git_fails(tmp_path):
    """Outside a git repository the shell side must give what git_tree_clean gives: unknown."""
    repo = _fake_repo(tmp_path)
    env = {**os.environ, "AUCSPEC_REPO": str(repo), "SLURM_JOB_ID": "4242", "S8_TEST": "1",
           "S8_SLOT_STAGGER": "0", "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", "a.txt"],
                       capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0, r.stderr
    meta = pr.slot_meta(repo / "out", "4242", "A")
    assert meta["status_rc"] != "0"
    assert meta["tree_clean"] == "unknown" == kc.git_tree_clean(repo)


def test_test_hooks_need_s8_test(tmp_path):
    repo = _fake_repo(tmp_path)
    for var in ("S8_NATIVE_LAUNCHER", "S8_FANOUT_LAUNCHER", "S8_SLOT_STAGGER"):
        env = {k: v for k, v in os.environ.items() if k != "S8_TEST"}
        env.update({"AUCSPEC_REPO": str(repo), var: "x"})
        r = subprocess.run(["bash", str(KIT / "seq_slots_s8.sh"), "native", "out", "a.txt"],
                           capture_output=True, text=True, env=env, check=False)
        assert r.returncode == 2 and "test-only" in r.stderr, var
        assert not (repo / "out").exists()


def test_launcher_exports_match_9_december():
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck")
    assert r.returncode == 0
    assert pf.launcher_exports("native") == {"export VLLM_USE_V1=1", "export VLLM_ENABLE_V1_MULTIPROCESSING=0"}
    assert pf.launcher_exports("fanout") == set()


def test_dropped_export_fails(tmp_path):
    src = (REPO / "scripts/s7/seq_slots_wt_native.sh").read_text(encoding="utf-8")
    doctored = tmp_path / "launcher.sh"
    doctored.write_text(src.replace("export VLLM_ENABLE_V1_MULTIPROCESSING=0\n", ""), encoding="utf-8")
    r = run_preflight("--split-rows", "7473", "--stage", "tailcheck",
                      env={"S8_TEST": "1", "S8_NATIVE_LAUNCHER": str(doctored)})
    assert r.returncode == 1
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" in r.stdout


# --- request limits under the native verifier, fixed depths under the fan-out verifier -------------------

LIMITS, DEPTHS = "s12_limits_native64", "s12_depths_fanout"
S12_ROWS = ("--split-rows", "train=7473,test=1319")
S12_JOB_SEEDS = {(LIMITS, "1"): (3701,), (LIMITS, "2"): (3702,), (LIMITS, "3"): (3703,),
                 (DEPTHS, "1"): (3751, 3752, 3753), (DEPTHS, "2"): (3754, 3755)}
# Target rate of fixed depth 2 and of fixed depth 3 at N = 40 and at N = 64
X40_2, X40_3, X64_2, X64_3 = 12.6, 5.04, 7.65, 5.61
# Written out, not computed. By tag without the seed: policy, largest depth of the set, tail, request limit, target rate x, fixed depth.
# The rules of the lag arms use no target rate; their x is the one of the earlier runs of the same arm and load.
S12_SETTINGS = {
    LIMITS: {
        "native_lag_n64_tail8_sync_cap20": ("capacity_dpp", 4, 8, 32, 9.0, None),
        "native_lag_n64_tail8_sync_cap20_max12": ("capacity_dpp", 4, 8, 12, 9.0, None),
        "native_lag_n64_tail8_sync_cap20_max10": ("capacity_dpp", 4, 8, 10, 9.0, None),
        "native_wisp_stop_n64_tail8_sync_x10.8": ("wisp", 4, 8, 32, 10.8, None),
        "native_lag_n64_tail9_sync_cap20_gmax8": ("capacity_dpp", 8, 9, 32, 9.0, None),
        "native_lag_n64_tail9_sync_cap20_gmax8_max6": ("capacity_dpp", 8, 9, 6, 9.0, None),
        "native_static_depth8_n64_tail9_sync_x15": ("fixed_gamma", 8, 9, 32, 15.0, 8),
        "native_wisp_stop_n64_tail9_sync_gmax8_x12.6": ("wisp", 8, 9, 32, 12.6, None),
    },
    DEPTHS: {
        "fanout_lag_n40_sync_cap20": ("capacity_dpp", 4, None, 32, 6.3, None),
        f"fanout_static_depth2_n40_sync_x{X40_2}": ("fixed_gamma", 4, None, 32, X40_2, 2),
        f"fanout_static_depth3_n40_sync_x{X40_3}": ("fixed_gamma", 4, None, 32, X40_3, 3),
        "fanout_lag_n64_sync_cap20": ("capacity_dpp", 4, None, 32, 5.1, None),
        f"fanout_static_depth2_n64_sync_x{X64_2}": ("fixed_gamma", 4, None, 32, X64_2, 2),
        f"fanout_static_depth3_n64_sync_x{X64_3}": ("fixed_gamma", 4, None, 32, X64_3, 3),
    },
}


def _s12_jobs() -> dict[tuple[str, str], tuple[list[str], list[str]]]:
    """(stage, job) -> the list lines of slot A and of slot B."""
    return {(job.stage, job.job): tuple(kc.read_list(kc.LISTS_DIR / name) for name in (job.list_a, job.list_b))
            for job in kc.read_stages() if job.stage in S12_SETTINGS}


def _s12_tag(line: str) -> str:
    return kc.tag_of(kc.split_words(line))


def test_s12_lists_are_those_of_the_generator():
    lists = s12_lists.all_lists()
    assert sorted(lists) == sorted(path.name for path in kc.LISTS_DIR.glob("s12_*.txt")) and len(lists) == 10
    for name, text in lists.items():
        assert (kc.LISTS_DIR / name).read_bytes() == text.encode("utf-8"), name


def test_s12_jobs_seeds_and_order():
    """54 runs. Every arm of a seed is in the one job of the seed, and two runs of the same arm never start together."""
    jobs = _s12_jobs()
    assert list(jobs) == [(DEPTHS, "1"), (DEPTHS, "2"), (LIMITS, "1"), (LIMITS, "2"), (LIMITS, "3")]
    seen = []
    for (stage, job), slots in jobs.items():
        tags = [[_s12_tag(line) for line in slot] for slot in slots]
        assert sorted(tags[0] + tags[1]) == sorted(f"{arm}_s{seed}" for arm in S12_SETTINGS[stage] for seed in S12_JOB_SEEDS[stage, job])
        assert len(tags[0]) == len(tags[1])
        for one, two in zip(*tags):
            a, b = (re.sub(r"_n\d+|_s\d+$|_x[\d.]+", "", tag) for tag in (one, two))
            assert a != b, (one, two)
        for slot in tags:
            if stage == LIMITS:      # equal wall time in the two slots
                assert sorted("_tail9_" in tag for tag in slot) == [False, False, True, True]
            else:                     # the runs of a seed one after the other, every arm once in each slot
                for k, seed in enumerate(S12_JOB_SEEDS[stage, job]):
                    three = slot[3 * k:3 * k + 3]
                    assert all(tag.endswith(f"_s{seed}") for tag in three)
                    assert sorted(re.search(r"lag|depth\d", tag)[0] for tag in three) == ["depth2", "depth3", "lag"]
        seen += tags[0] + tags[1]
    assert len(seen) == len(set(seen)) == 54


def test_s12_arms_change_slot_and_place():
    for stage, arms in S12_SETTINGS.items():
        for arm in arms:
            where = [(slot, place % (4 if stage == LIMITS else 3)) for slots in (v for (s, _), v in _s12_jobs().items() if s == stage)
                     for slot, lines in zip("AB", slots) for place, line in enumerate(lines) if _s12_tag(line).rsplit("_s", 1)[0] == arm]
            assert {slot for slot, _ in where} == {"A", "B"} and len({place for _, place in where}) == 3, arm


def test_s12_rows_of_the_stage_table():
    """The jobs have names, lists and output folders of their own: submit_s8.sh makes all three from the stage and the job number."""
    rows = [(j.stage, j.job, j.mode, j.time, j.gate, j.list_a, j.list_b) for j in kc.read_stages() if j.stage.startswith("s12_")]
    assert rows == [(stage, job, mode, "07:00:00", "go", f"{stage}_{job}A.txt", f"{stage}_{job}B.txt")
                    for stage, mode, count in ((DEPTHS, "fanout", 2), (LIMITS, "native", 3)) for job in map(str, range(1, count + 1))]


@pytest.mark.parametrize("stage", [LIMITS, DEPTHS])
def test_s12_settings_of_every_run(stage):
    native = stage == LIMITS
    lines = {_s12_tag(line): line for (s, _), slots in _s12_jobs().items() if s == stage for slot in slots for line in slot}
    absent = "<absent>"
    for tag, line in lines.items():
        arm, seed = tag.rsplit("_s", 1)
        policy, largest, tail, limit, x, depth = S12_SETTINGS[stage][arm]
        lag = "_lag_" in tag
        have = pf.flatten(crc.config_of_line("native" if native else "fanout", line))
        wisp = policy == "wisp"
        expected = {
            "controller.policy": policy, "verification_batching.scheduler": "wisp" if wisp else "capacity_knapsack",
            "controller.gamma_choices": list(range(largest + 1)), "simulation.gamma_max": largest,
            "models.target_native_tail": tail or absent, "verification_batching.max_batch_size": limit,
            "simulation.min_interactivity_tps": x, "controller.min_interactivity_tps": x,
            "controller.fixed_gamma": depth or 4, "simulation.seed": int(seed),
            "simulation.num_clients": int(re.search(r"_n(\d+)_", tag)[1]),
            "controller.lag_rule": True if lag else absent, "controller.lag_rule_surplus_cap": 20.0 if lag else absent,
            "controller.beta_fair_ra": absent, "controller.lag_rule_hold_back_mode": absent, "controller.lag_rule_aging_only": absent,
            "controller.lift_join_active_mean": absent, "simulation.membership_event": absent, "simulation.cycle_prompts": absent,
            "verification_batching.verify_token_budget": 100, "verification_batching.wait_for_all_drafts": True,
            "verification_batching.wisp_stop": True if wisp else absent,
            "verification_batching.wisp_service_ms": 148 if wisp else absent,
            "verification_batching.wisp_batch_time_ms": [20.0, 3.86, 0.03] if wisp else absent,
            "controller.capacity_dpp.z_weight": 500 if lag else 50,
            "dataset.name": "gsm8k", "dataset.split": "train" if native else "test", "dataset.max_new_tokens": 96,
            "simulation.questions_per_client": 116 if native else 20, "simulation.population_n_max": 64,
            "simulation.require_full_catalog": True, "experiment.warmup_seconds": 30.0, "experiment.measurement_seconds": 120.0,
        }
        assert {key: have.get(key, absent) for key in expected} == expected, tag


@pytest.mark.parametrize("new, stage, old", [
    ("native_lag_n64_tail8_sync_cap20_s3701", "s11_core_native64", "native_lag_n64_tail8_sync_cap20_s3301"),
    ("native_wisp_stop_n64_tail8_sync_x10.8_s3701", "s11_core_native64", "native_wisp_stop_n64_tail8_sync_x10.8_s3301"),
    ("fanout_lag_n40_sync_cap20_s3751", "s11_g1_fanout40", "fanout_lag_n40_sync_cap20_s3401"),
    ("fanout_lag_n64_sync_cap20_s3751", "s11_g2_fanout64", "fanout_lag_n64_sync_cap20_s3401"),
])
def test_s12_arms_that_ran_before_differ_in_the_seed_only(new, stage, old):
    line = crc.line_of_tag(old, stage)[2]
    assert crc.line_of_tag(new)[2] == line.replace(old.rsplit("_s", 1)[1], new.rsplit("_s", 1)[1])


@pytest.mark.parametrize("tag, base, keys", [
    ("native_lag_n64_tail8_sync_cap20_max12_s3701", "native_lag_n64_tail8_sync_cap20_s3701", ["verification_batching.max_batch_size"]),
    ("native_lag_n64_tail8_sync_cap20_max10_s3701", "native_lag_n64_tail8_sync_cap20_s3701", ["verification_batching.max_batch_size"]),
    ("native_lag_n64_tail9_sync_cap20_gmax8_s3701", "native_lag_n64_tail8_sync_cap20_s3701",
     ["controller.gamma_choices", "models.target_native_tail", "simulation.gamma_max"]),
    ("native_lag_n64_tail9_sync_cap20_gmax8_max6_s3701", "native_lag_n64_tail9_sync_cap20_gmax8_s3701",
     ["verification_batching.max_batch_size"]),
])
def test_s12_a_word_changes_its_settings_and_nothing_else(tag, base, keys):
    one, two = (_native_yaml(kc.split_words(crc.line_of_tag(name)[2])) for name in (tag, base))
    assert [key for key in pf.diff_keys(one, two) if key != "simulation.output_csv"] == keys


@pytest.mark.parametrize("stage, runs", [(LIMITS, 24), (DEPTHS, 30)])
def test_s12_preflight_accepts_the_stage(stage, runs):
    r = run_preflight(*S12_ROWS, "--stage", stage)
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == f"PREFLIGHT OK ({runs} runs)", r.stdout + r.stderr


EIGHT = "--gamma-choices 0,1,2,3,4,5,6,7,8 "
L12, L8, L86 = (f"native_lag_n64_{arm}_s3701" for arm in ("tail8_sync_cap20_max12", "tail9_sync_cap20_gmax8", "tail9_sync_cap20_gmax8_max6"))
W4, W8, S8 = "native_wisp_stop_n64_tail8_sync_x10.8_s3701", "native_wisp_stop_n64_tail9_sync_gmax8_x12.6_s3701", "native_static_depth8_n64_tail9_sync_x15_s3701"
F2 = f"fanout_static_depth2_n40_sync_x{X40_2}_s3751"
LAG40 = "fanout_lag_n40_sync_cap20_s3751"


@pytest.mark.parametrize("stage, tag, edits, message", [
    # the request limit
    (LIMITS, L12, [("max_batch_size=12", "max_batch_size=32")], "verification_batching.max_batch_size = 32, expected 12"),
    (LIMITS, L86, [("max_batch_size=6", "max_batch_size=32")], "verification_batching.max_batch_size = 32, expected 6"),
    (LIMITS, L8, [("--tag ", "--set verification_batching.max_batch_size=6 --tag ")], "verification_batching.max_batch_size = 6, expected 32"),
    (LIMITS, W4, [("max_batch_size=32", "max_batch_size=12")], "verification_batching.max_batch_size = 12, expected 32"),
    (LIMITS, W4, [("max_batch_size=32", "max_batch_size=12"), ("_sync_x", "_sync_max12_x")], f"is not a run of stage {LIMITS}"),
    (LIMITS, S8, [("max_batch_size=32", "max_batch_size=12")], "verification_batching.max_batch_size = 12, expected 32"),
    (DEPTHS, F2, [("max_batch_size=32", "max_batch_size=12")], "verification_batching.max_batch_size = 12, expected 32"),
    # the depth and the tail
    (LIMITS, L8, [("target_native_tail=9", "target_native_tail=8")], "models.target_native_tail = 8, expected 9"),
    (LIMITS, L8, [("target_native_tail=9", "target_native_tail=8"), ("_tail9_", "_tail8_")], f"is not a run of stage {LIMITS}"),
    (LIMITS, S8, [("target_native_tail=9", "target_native_tail=8")], "models.target_native_tail = 8, expected 9"),
    (LIMITS, W4, [("target_native_tail=8", "target_native_tail=9")], "models.target_native_tail = 9, expected 8"),
    (LIMITS, L8, [(EIGHT, "")], "controller.gamma_choices = [0, 1, 2, 3, 4], expected"),
    (LIMITS, W8, [(EIGHT, "")], "simulation.gamma_max = 4, expected 8"),
    (LIMITS, L12, [("--tag ", f"{EIGHT}--tag ")], "simulation.gamma_max = 8, expected 4"),
    (LIMITS, S8, [("fixed_gamma=8", "fixed_gamma=6")], "controller.fixed_gamma = 6, expected 8"),
    (DEPTHS, LAG40, [("--tag ", f"{EIGHT}--tag ")], "simulation.gamma_max = 8, expected 4"),
    (DEPTHS, F2, [("--tag ", f"{EIGHT}--tag ")], "simulation.gamma_max = 8, expected 4"),
    (DEPTHS, F2, [("--tag ", f"{EIGHT}--tag "), ("fixed_gamma=2", "fixed_gamma=8"), ("_depth2_", "_depth8_")], f"is not a run of stage {DEPTHS}"),
    (DEPTHS, F2, [("fixed_gamma=2", "fixed_gamma=3")], "controller.fixed_gamma = 3, expected 2"),
    # the target rate
    (LIMITS, W4, [("--cells 10.8:", "--cells 12.6:")], "simulation.min_interactivity_tps = 12.6, expected 10.8"),
    (LIMITS, W8, [("--cells 12.6:", "--cells 10.8:"), ("_x12.6_", "_x10.8_")], f"is not a run of stage {LIMITS}"),
    (LIMITS, S8, [("--cells 15.0:", "--cells 9.0:")], "simulation.min_interactivity_tps = 9.0, expected 15.0"),
    (DEPTHS, F2, [(f"--cells {X40_2}:", "--cells 5.0:")], f"simulation.min_interactivity_tps = 5.0, expected {X40_2}"),
    (DEPTHS, F2, [(f"_x{X40_2}_", "_x5_"), (f"--cells {X40_2}:", "--cells 5.0:")], f"is not a run of stage {DEPTHS}"),
    # the rest of a run
    (LIMITS, L12, [("surplus_cap=20.0", "surplus_cap=40.0")], "controller.lag_rule_surplus_cap = 40.0, expected 20.0"),
    (DEPTHS, F2, [("wait_for_all_drafts=true", "wait_for_all_drafts=false")], "verification_batching.wait_for_all_drafts = False, expected True"),
    (DEPTHS, F2, [("--tag ", "--set dataset.split=train --tag ")], "dataset.split = 'train', "),
    (DEPTHS, F2, [("--tag ", "--measurement-seconds 60 --tag ")], "experiment.measurement_seconds = 60.0, expected 120.0"),
    (LIMITS, L12, [("3701", "3704")], f"_s3704 is not a run of stage {LIMITS}"),
])
def test_s12_preflight_refuses_a_wrong_line(tmp_path, stage, tag, edits, message):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    path, = (p for p in lists.glob(f"{stage}_*.txt") if f"--tag {tag} " in p.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    at, = (i for i, line in enumerate(lines) if f"--tag {tag} " in line)
    for old, new in edits:
        assert old in lines[at], old
        lines[at] = lines[at].replace(old, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = run_preflight(*S12_ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


@pytest.mark.parametrize("stage, source, target", [(LIMITS, "1A", "2A"), (DEPTHS, "1B", "2B")])
def test_s12_preflight_refuses_a_seed_in_two_jobs(tmp_path, stage, source, target):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    one, two = lists / f"{stage}_{source}.txt", lists / f"{stage}_{target}.txt"
    first, rest = one.read_text(encoding="utf-8").split("\n", 1)
    one.write_text(rest, encoding="utf-8")
    two.write_text(two.read_text(encoding="utf-8") + first + "\n", encoding="utf-8")
    r = run_preflight(*S12_ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and f"tag {_s12_tag(first)} is in job 2, all runs of its seed belong to job 1" in r.stdout, r.stdout
    two.write_text((kc.LISTS_DIR / two.name).read_text(encoding="utf-8"), encoding="utf-8")   # now the run is in no job
    r = run_preflight(*S12_ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and f"tag {_s12_tag(first)} is in no job, all runs of its seed belong to job 1" in r.stdout, r.stdout


@pytest.mark.parametrize("name, edits, message", [
    ("s11_gs_native128_1A.txt", [("_cap20_", "_cap20_max12_"), ("max_batch_size=32", "max_batch_size=12")], "is not a run of stage s11_gs_native128"),
    ("s11_gs_native128_1A.txt", [("_cap20_", "_cap20_gmax8_"), ("--tag ", f"{EIGHT}--tag ")], "is not a run of stage s11_gs_native128"),
    ("s11_g3_dynfair_1A.txt", [("_cap20_", "_cap20_max10_"), ("max_batch_size=32", "max_batch_size=10")], "is not a run of stage s11_g3_dynfair"),
    ("wisp_fanout_mid_load_1A.txt", [("_n56_", "_n56_max6_"), ("max_batch_size=32", "max_batch_size=6")],
     "the word max6 is not allowed in stage wisp_fanout_mid_load"),
    # without the word the settings of an old stage are as fixed as before
    ("s11_gs_native128_1A.txt", [("--tag ", f"{EIGHT}--tag ")], "controller.gamma_choices = [0, 1, 2, 3, 4, 5, 6, 7, 8], row of the paper"),
    ("s11_gs_native128_1A.txt", [("max_batch_size=32", "max_batch_size=12")], "verification_batching.max_batch_size = 12, expected 32"),
    ("s11_gs_native128_1A.txt", [("target_native_tail=8", "target_native_tail=9")], "models.target_native_tail = 9, expected 8"),
])
def test_s12_words_and_settings_stay_out_of_the_other_stages(tmp_path, name, edits, message):
    def edit(line):
        for old, new in edits:
            assert old in line, old
            line = line.replace(old, new)
        return line
    r = run_preflight(*S12_ROWS, "--stage", name.rsplit("_", 1)[0], "--lists-dir", str(_lists_with(tmp_path, name, edit)))
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_s12_submit_and_the_tools_after_the_runs(tmp_path):
    repo, env = _submit_repo(tmp_path)
    env["AUCSPEC_REPO"] = str(repo)
    for stage, runs in ((DEPTHS, 30), (LIMITS, 24)):
        r = _submit(repo, env, stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr
        r = _submit(repo, env, stage, "go")
        assert r.returncode == 0 and f"PREFLIGHT OK ({runs} runs)" in r.stdout, r.stdout + r.stderr
        (tmp_path / stage / "runs").mkdir(parents=True)
        for script, code, word, args in (("check_draft_overlap.py", 2, "absent", ["--stage", stage, str(tmp_path / stage / "runs")]),
                                         ("package_runs.py", 3, "missing", [stage, "--outdir", str(tmp_path / stage), "--dest", str(tmp_path / "p")])):
            r = subprocess.run([sys.executable, str(repo / "scripts/s8" / script), *args], capture_output=True, text=True, cwd=str(repo), check=False)
            assert r.returncode == code and len([line for line in r.stdout.splitlines() if line.endswith(word)]) == runs, r.stdout + r.stderr
    # singleton holds a job back only behind an earlier job of the same name
    assert (tmp_path / "sbatch.log").read_text(encoding="utf-8").splitlines() == [
        f"{repo.resolve()} --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --dependency=singleton --time=07:00:00 "
        f"--job-name=s8_{stage}_{job} --output=results/s8/{stage}/jobs/{stage}_{job}_%j.out scripts/s8/seq_slots_s8.sh {mode} "
        f"results/s8/{stage} scripts/s8/lists/{stage}_{job}A.txt scripts/s8/lists/{stage}_{job}B.txt"
        for stage, mode, jobs in ((DEPTHS, "fanout", (1, 2)), (LIMITS, "native", (1, 2, 3))) for job in jobs]


def test_s12_package_keeps_the_columns_of_the_lag_rule(tmp_path, capsys):
    """The packager treats these stages as the earlier stages with the same arms: it names the columns of the queue and of the policy."""
    tag = "native_static_depth8_n64_tail9_sync_x15_s3701"
    status, dest = _package(tmp_path, LIMITS, [tag], df=_rounds(8))
    sanity = _sanity(_members(dest / f"s8_{LIMITS}_all.tar.gz"), tag, LIMITS)
    assert sanity["surplus_cap"] == "none" and sanity["static_depth"] == "8" and sanity["tail"] == "9"
    assert sanity["missing_columns"] == ",".join(pr.WAIT_COLUMNS)   # asked for, and not in the made-up rounds


def _s12_client():
    from edge_specsim.models import ClientProfile, PromptSample
    return ClientProfile(
        client_id=0, prompt_queue=deque([PromptSample("s", "gsm8k", "q", 96)]), draft_model_id="d", draft_device_class="default",
        draft_tokens_per_second=40.0, draft_fixed_latency_ms=10.0, rtt_ms=50.0, uplink_mbps=25.0, downlink_mbps=50.0,
        uplink_base_snr_db=12.0, downlink_base_snr_db=15.0, uplink_snr_jitter_db=0.0, downlink_snr_jitter_db=0.0,
        snr_period_ms=1000.0, snr_phase_rad=0.0, wireless_weight=1.0, packet_loss=0.0)


@pytest.mark.parametrize("largest, limit, k0", [(4, 32, 20), (4, 12, 12), (4, 10, 10), (8, 32, 11), (8, 6, 6)])
def test_s12_the_program_takes_each_depth_and_limit(monkeypatch, largest, limit, k0):
    """Single decisions, no run: a client whose tokens are all accepted gets the largest depth of the set from every policy."""
    monkeypatch.syspath_prepend(str(REPO / "legacy" / "src"))
    from edge_specsim.controller import OnlineController
    from edge_specsim.lag_rule import LagRuleState

    client = _s12_client()
    for _ in range(200):
        client.observe_acceptance_feedback(proposed_tokens=largest, accepted_length=largest, inspected_tokens=largest)
    client.refresh_learning_stats(200)
    rule = LagRuleState(client_ids=[0, 1], theta=0.03, gmax=largest, budget=100, bmax=limit, surplus_cap=20.0,
                        client_draft_profiles={0: (10.0, 25.0), 1: (10.0, 25.0)})
    assert rule.k0 == k0
    for policy in ("capacity_dpp", "wisp", "fixed_gamma"):
        controller = OnlineController(list(range(largest + 1)), V=1100.0, min_tps=9.0, server_price_scale=0.02, policy=policy, fixed_gamma=largest)
        if policy == "capacity_dpp":
            controller.lag_rule = rule
        assert controller.choose_gamma(client, 1) == largest, policy


def test_s12_readme():
    """Both stages are submitted one after the other, the fixed depths first; the counts and the tags are those of the kit."""
    text = _readme_section("## Request limits at native N = 64, fixed depths at fan-out N = 40 and 64")
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    submits = [k for k, line in enumerate(lines) if line.startswith("bash scripts/s8/submit_s8.sh ")]
    assert [lines[k] for k in submits] == [f"bash scripts/s8/submit_s8.sh {stage} go" for stage in (DEPTHS, LIMITS)] and submits[1] == submits[0] + 1
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["720", "30", "24"]
    assert set(re.findall(r"^\| `(\S+)` \|", text, re.M)) == {arm for arms in S12_SETTINGS.values() for arm in arms}


def _s12_readme_block(start: str) -> str:
    """The commands of the block that starts with these words in the section of the new stages."""
    blocks = _readme_section("## Request limits at native N = 64, fixed depths at fan-out N = 40 and 64").split("```")[1::2]
    block, = (b.removeprefix("bash\n") for b in blocks if b.removeprefix("bash\n").lstrip().startswith(start))
    return block


def test_s12_readme_sets_aside_every_run_of_a_dead_job(tmp_path):
    """The commands as they stand in the README: every file of the job is kept and packed, and the runs of the other job stay."""
    stage = DEPTHS
    shutil.copytree(kc.LISTS_DIR, tmp_path / "scripts/s8/lists")
    out = tmp_path / "results/s8" / stage
    for name in ("runs", "jobs", "logs"):
        (out / name).mkdir(parents=True)
    tags = {job: [_s12_tag(line) for slot in slots for line in slot] for (s, job), slots in _s12_jobs().items() if s == stage}
    started, stopped = tags["1"][:-1], tags["1"][-2]        # the last run had not started, the one before was stopped: no .meta file
    for tag in started + tags["2"]:
        (out / "runs" / tag / "raw").mkdir(parents=True)
        (out / "runs" / f"{tag}.log").write_text(tag, encoding="utf-8")
        if tag != stopped:
            (out / "runs" / f"{tag}.meta").write_text(tag, encoding="utf-8")
    kept = [f"{stage}_1_77.out", "run_meta_77_A.txt", "run_meta_77_B.txt"]
    for folder, name in zip(("jobs", "logs", "logs"), kept):
        (out / folder / name).write_text(name, encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("sacct", 'echo "$*"'), ("sha256sum", 'echo "hash  $1"')):
        (bin_dir / name).write_text(f"#!/bin/bash\n{text}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    block = _s12_readme_block("st=<stage>;").replace("<stage>", stage).replace("<jobid>", "77").replace("<job>", "1")
    r = subprocess.run(["bash", "-e", "-c", block], capture_output=True, text=True, cwd=str(tmp_path), check=False,
                       env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "COPYFILE_DISABLE": "1"})   # no ._ files from tar on macOS
    assert r.returncode == 0 and r.stderr == "", r.stderr
    files ={name for tag in started for name in (tag, f"{tag}.log", f"{tag}.meta")} - {f"{stopped}.meta"}
    aside = {path.name for path in (out / "set_aside/77").iterdir()}
    assert aside == files | {"sacct.txt", *kept}
    assert {path.name for path in (out / "runs").iterdir()} == {name for tag in tags["2"] for name in (tag, f"{tag}.log", f"{tag}.meta")}
    assert (out / "set_aside/77/sacct.txt").read_text(encoding="utf-8").startswith("-j 77 --format=JobID")
    archive = tmp_path / f"results/s8/packages/s8_{stage}_set_aside_77.tar.gz"
    with tarfile.open(archive) as tar:
        assert {name.split("/")[1] for name in tar.getnames() if "/" in name} == aside
    assert archive.with_name(archive.name + ".sha256").read_text(encoding="utf-8") == f"hash  {archive.name}\n"


@pytest.mark.parametrize("stage", [DEPTHS, LIMITS])
def test_s12_readme_checks_and_packs_one_stage(tmp_path, stage):
    """The output of the overlap check is a file beside the archive, with one line per run of this stage and nothing else."""
    repo, env = _submit_repo(tmp_path)
    (repo / "scripts/s8/python_env_s8.sh").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    tag = min(kc.STAGE_TAGS[stage])
    _write_raw(repo / "results/s8" / stage / "runs" / tag, tag)
    block = _s12_readme_block(f"st={DEPTHS} ")
    block = block.replace(f"st={DEPTHS} ", f"st={stage} ", 1).replace(" --population <population file>", "")
    r = subprocess.run(["bash", "-c", block], capture_output=True, text=True, cwd=str(repo), env=env, check=False)
    assert "overlap exit=2" in r.stdout and f"{tag} packaged" in r.stdout, r.stdout + r.stderr   # the other runs are absent
    packages = repo / "results/s8/packages"
    assert sorted(path.name for path in packages.iterdir()) == [f"s8_{stage}_all.tar.gz", f"s8_{stage}_all.tar.gz.sha256", f"s8_{stage}_overlap.txt"]
    lines = (packages / f"s8_{stage}_overlap.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(line.partition(": ")[0] for line in lines) == sorted(kc.STAGE_TAGS[stage])
