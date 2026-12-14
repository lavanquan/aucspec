"""CPU tests of the s8 run kit: preflight, launcher, packaging, agreement alignment.

  uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))

import package_runs as pr  # noqa: E402
import preflight as pf  # noqa: E402
import s8_common as kc  # noqa: E402

PREFLIGHT = [sys.executable, str(KIT / "preflight.py")]
SHELL_SCRIPTS = ["seq_slots_s8.sh", "submit_s8.sh", "python_env_s8.sh"]
# words that must never appear as a field of sanity.txt (red line: layout only)
OUTCOME_WORDS = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted", "questions_done",
                 "questions_completed", "tokens_per", "throughput", "latency")


def run_preflight(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(PREFLIGHT + list(args), capture_output=True, text=True, cwd=str(REPO),
                          env={**os.environ, **(env or {})}, check=False)


# --- preflight ---------------------------------------------------------------

def test_preflight_passes_on_every_shipped_list():
    r = run_preflight("--split-rows", "7473")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "PREFLIGHT OK (78 runs)"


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
        "slower_devices": 18}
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
    assert [g.gate for g in jobs if g.stage in ("smoke", "agreement", "tailcheck")] == ["open"] * 3
    assert all(g.gate == "go" for g in jobs if g.stage not in ("smoke", "agreement", "tailcheck"))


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
    ("tailscan_1A.txt", lambda s: s.replace("target_native_tail=5", "target_native_tail=7").replace("tail5", "tail7"),
     "target_native_tail 7: (5, 8, 9, 16) only"),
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
    assert set(kc.STAGE_TAGS) == {s for s in stages if s.startswith("pair2")} | {"slower_devices"}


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
                assert ("pair2" in tag.split("_")) == second and (PAIR2_CONFIG.strip() in line) == second, tag
                assert "models.target=" not in line and "models.draft=" not in line, tag
                if job.mode != "agreement" and job.stage in kc.STAGE_TAGS:
                    models = _native_yaml(kc.split_words(line))["models"]
                    assert (models["target"], models["draft"]) == (SECOND_PAIR if second else FIRST_PAIR), tag


def test_values_of_the_words():
    """Written out: the settings that a word of a tag stands for, at depth 4 and depth 8."""
    for depth, budget in ((4, 100), (8, 180)):
        assert {word: settings(depth) for word, settings in kc.VARIANTS.items()} == {
            "pair2": {"models.target": SECOND_PAIR[0], "models.draft": SECOND_PAIR[1],
                      "verification_batching.max_batch_size": 20, "verification_batching.verify_token_budget": budget},
            "max128": {"verification_batching.max_batch_size": 128},
            "slow1.5": {RANGE: [13.333333333333334, 40.0]},
            "slow2": {RANGE: [10.0, 30.0]}}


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
                      "draft_queue_wait_ms", "verification_batch_measured_service_ms"]


def _simulate(sim, monkeypatch, tmp_path: Path, cfg: dict, label: str) -> pd.DataFrame:
    """Rounds of the real simulator, controller, batcher and scheduler with a fake draft and a fake verifier."""
    import asyncio

    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(sim, "VLLMCandidateVerifier", _FakeTarget)
    monkeypatch.setattr(sim, "DraftWorker", _FakeDraft)
    from edge_specsim.models import PromptSample

    monkeypatch.setattr(sim, "load_samples", lambda ds: [
        PromptSample(f"gsm8k-train-{i}", "gsm8k", f"p{i}", ds["max_new_tokens"]) for i in range(ds["num_questions"])])
    cfg["models"]["target_native_tail"] = 16  # the tail both sets may use
    cfg["experiment"].update(warmup_seconds=2.0, measurement_seconds=20.0)
    path = tmp_path / f"{label}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = sim.EdgeSpecSimulator(str(path))
    run._write_results = lambda: None
    asyncio.run(run.run())
    return pd.DataFrame(run.records).drop(columns=WALL_CLOCK_COLUMNS)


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
             "scripts/s8/lists/slower_devices_1A.txt scripts/s8/lists/slower_devices_1B.txt")):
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


def test_every_job_has_its_own_name():
    """submit_s8.sh lets a job wait for earlier jobs of its name, so two different jobs may not share a name."""
    names = [f"s8_{job.stage}_{job.job}" for job in kc.read_stages()]
    assert len(set(names)) == len(names)


def test_submit_needs_its_own_worktree(tmp_path):
    repo, env = _submit_repo(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    for value, message in ((None, "AUCSPEC_REPO is not set"), (str(other), f"AUCSPEC_REPO is {other} but")):
        r = _submit(repo, {**env, **({"AUCSPEC_REPO": value} if value else {})}, "tailscan", "go")
        assert r.returncode == 2 and message in r.stderr
        assert f"run: export AUCSPEC_REPO={repo.resolve()}" in r.stderr
        assert not (tmp_path / "sbatch.log").exists()


def test_readme_rerun_command_leaves_the_repeat_run(tmp_path):
    """The rerun command of the README moves the run <tag>, not the run <tag>_repeat beside it."""
    commands = [line.strip() for line in (KIT / "README.md").read_text(encoding="utf-8").splitlines()
                if line.strip().startswith("D=results/s8/<stage>/set_aside/<jobid>")]
    assert len(commands) == 1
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
    lines = [line.split("#")[0].strip() for line in (KIT / "README.md").read_text(encoding="utf-8").splitlines()]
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
    text = (KIT / "README.md").read_text(encoding="utf-8")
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
           "controller": {"policy": "fixed_gamma", "fixed_gamma": int(m["depth"]) if m else 4}}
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
    (outdir / "runs" / tag / "raw/label.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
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
    raw.write_text(yaml.safe_dump(cfg), encoding="utf-8")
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
    (outdir / "runs" / tag / "raw/label.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    dest = tmp_path / "packages"
    assert pr.package_stage("pair2_batchtime", outdir, dest, stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: PROMPTS) == 0
    sanity = _sanity(_members(dest / "s8_pair2_batchtime_all.tar.gz"), tag, "pair2_batchtime")
    want = {"target_model": "other/target", "draft_model": "other/draft", "tail": "16", "verify_mode": "other",
            "max_requests": "32", "verify_token_budget": "77", "num_clients": "48", "seed": "3", "target_x": "6.5",
            "questions_per_client": "3", "population_n_max": "2", "split": "test", "device_range": "5.0,15.0", "device_factor": "4"}
    assert {key: sanity[key] for key in want} == want


def test_package_keeps_every_column_by_name():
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


def test_package_agreement_stage(tmp_path, capsys):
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
    assert pr.package_stage("agreement", outdir, dest, stages_file=stages, lists_dir=lists) == 0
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
