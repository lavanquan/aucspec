"""Tests for the Stage 3 paired GPU evaluation stages (s10-ra-eval)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))

import check_draft_overlap as cdo  # noqa: E402
import package_runs as pr  # noqa: E402
import ra_eval_lists as rl  # noqa: E402
import s8_common as kc  # noqa: E402

OUTCOME_WORDS = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted",
                 "questions_done", "questions_completed", "tokens_per", "throughput", "latency")


def _run_preflight(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(KIT / "preflight.py"), *args],
        capture_output=True, text=True, cwd=str(REPO), env=dict(os.environ), check=False,
    )


def test_ra_lists_match_generator_counts_and_naming():
    generated = rl.all_lists()
    assert len(generated) == 23
    total = 0
    for name, expected in generated.items():
        actual = (kc.LISTS_DIR / name).read_text(encoding="utf-8")
        assert actual == expected, name
        lines = kc.read_list(kc.LISTS_DIR / name)
        total += len(lines)
        for line in lines:
            tag = kc.tag_of(kc.split_words(line))
            if not name.startswith("ra_wisp_diag_"):
                assert "wait" not in tag, tag
    assert total == 154

    expected_slot_counts = {
        "ra_fanout_smoke_1A.txt": 1, "ra_fanout_smoke_1B.txt": 1,
        "ra_native_smoke_1A.txt": 1,
        "ra_core_fanout_1A.txt": 9, "ra_core_fanout_1B.txt": 9,
        "ra_core_fanout_2A.txt": 6, "ra_core_fanout_2B.txt": 6,
        "ra_core_fanout_3A.txt": 12, "ra_core_fanout_3B.txt": 12,
        "ra_core_fanout_4A.txt": 6, "ra_core_fanout_4B.txt": 6,
        "ra_core_native_1A.txt": 12, "ra_core_native_1B.txt": 12,
        "ra_core_native_2A.txt": 5, "ra_core_native_2B.txt": 5,
        "ra_core_native_3A.txt": 9, "ra_core_native_3B.txt": 9,
        "ra_core_native_4A.txt": 6, "ra_core_native_4B.txt": 6,
        "ra_wisp_diag_1A.txt": 6, "ra_wisp_diag_1B.txt": 6,
        "ra_fanout_dyn_1A.txt": 5, "ra_fanout_dyn_1B.txt": 4,
    }
    for fname, count in expected_slot_counts.items():
        assert len(kc.read_list(kc.LISTS_DIR / fname)) == count, fname

    # ra_fanout_dyn, ra_native_smoke, and ra_core_native use gsm8k/train + layout_for_n
    # (LAYOUT_SMALL: 116 qpc x 64 = 7424 for N=64; LAYOUT_LARGE: 58 qpc x 128 = 7424 for N=128);
    # ra_core_fanout, ra_wisp_diag, and ra_fanout_smoke stay on gsm8k/test + paper_layout_for_n.
    for fname in (
        "ra_fanout_dyn_1A.txt", "ra_fanout_dyn_1B.txt",
        "ra_native_smoke_1A.txt",
        "ra_core_native_1A.txt", "ra_core_native_1B.txt",
        "ra_core_native_2A.txt", "ra_core_native_2B.txt",
    ):
        for line in kc.read_list(kc.LISTS_DIR / fname):
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=116" in line, line
            assert "--set simulation.population_n_max=64" in line, line
    for fname in (
        "ra_core_native_3A.txt", "ra_core_native_3B.txt",
        "ra_core_native_4A.txt", "ra_core_native_4B.txt",
    ):
        for line in kc.read_list(kc.LISTS_DIR / fname):
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=58" in line, line
            assert "--set simulation.population_n_max=128" in line, line
    for fname in ("ra_fanout_smoke_1A.txt", "ra_fanout_smoke_1B.txt", "ra_core_fanout_1A.txt", "ra_core_fanout_3A.txt", "ra_wisp_diag_1A.txt"):
        for line in kc.read_list(kc.LISTS_DIR / fname):
            assert "--set dataset.split=train" not in line, line
            assert "--set simulation.questions_per_client=20" in line, line


def test_ra_seed_scoping_enforced(tmp_path):
    # Reject seed 3101 in ra_core_fanout
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    p = lists / "ra_core_fanout_1A.txt"
    p.write_text(p.read_text().replace("_s3201", "_s3101").replace("--seeds 3201", "--seeds 3101"), encoding="utf-8")
    r = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "ra_core_fanout", "--lists-dir", str(lists))
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout

    # Reject seed 3204 in ra_fanout_dyn (only 3201..3203 allowed)
    lists2 = tmp_path / "lists2"
    shutil.copytree(kc.LISTS_DIR, lists2)
    p2 = lists2 / "ra_fanout_dyn_1A.txt"
    p2.write_text(p2.read_text().replace("_s3201", "_s3204").replace("--seeds 3201", "--seeds 3204"), encoding="utf-8")
    r2 = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "ra_fanout_dyn", "--lists-dir", str(lists2))
    assert r2.returncode == 1 and "PREFLIGHT FAILED" in r2.stdout


def test_check_draft_overlap_supports_ra_stages(tmp_path):
    for stage, tag, wait_val in (
        ("ra_fanout_smoke", "fanout_beta1_n40_sync_s3200", True),
        ("ra_native_smoke", "native_lag_n64_tail8_sync_holdalways_s3200", True),
        ("ra_wisp_diag", "fanout_wisp_stop_n64_waitoff_s3201", False),
        ("ra_fanout_dyn", "fanout_lag_n64_sync_dyn510_s3201", True),
    ):
        run_dir = tmp_path / stage / tag
        raw = run_dir / "raw"
        art = raw / f"{tag}_artifacts"
        art.mkdir(parents=True)
        sched = "wisp" if "wisp_stop" in tag else "capacity_knapsack"
        cfg = {"verification_batching": {"scheduler": sched, "wait_for_all_drafts": wait_val}}
        (raw / f"{tag}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        (art / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        df = pd.DataFrame([{
            "verification_batch_id": 0, "verification_batch_size": 1,
            "verification_batch_measured_service_ms": 10.0, "server_arrival_ms": 5.0,
            "batch_start_ms": 5.0, "wall_clock_time_ms": 20.0,
            "verification_batch_eligible": 1, "verification_batch_clients_drafting": 0,
        }])
        df.to_csv(raw / f"{tag}.csv", index=False)
        if sched == "wisp":
            pd.DataFrame([{"batch_id": 0, "eligible": 1}]).to_csv(art / "wisp_decisions.csv", index=False)
        assert cdo.main(["--stage", stage, str(run_dir)]) == 0


def test_package_runs_ra_sanity_keys_and_lag_columns():
    all_cols = set(pr.REDUCED_COLUMNS) | set(pr.PAPER_COLUMNS) | set(pr.WAIT_COLUMNS) | set(pr.LAG_COLUMNS)
    df = pd.DataFrame([{c: 1 for c in sorted(all_cols)}])
    cfg = {"simulation": {"num_clients": 64, "seed": 3201}}
    red_lag, miss_lag = pr.reduce_rounds(df, cfg, with_tokens=False, paper_stage=True, wait_stage=True, lag_run=True)
    assert miss_lag == []
    assert set(pr.LAG_COLUMNS) <= set(red_lag.columns)

    for key in ("lag_rule_enabled", "beta_fair_ra_enabled", "hold_back_mode", "aging_only", "membership_event"):
        assert not any(w in key for w in OUTCOME_WORDS), key
