"""Tests for the lag rule evaluation stages (Option A compact + co-scheduled Stage 3)."""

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
import lag_lists as ll  # noqa: E402
import package_runs as pr  # noqa: E402
import s8_common as kc  # noqa: E402

OUTCOME_WORDS = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted",
                 "questions_done", "questions_completed", "tokens_per", "throughput", "latency")


def _run_preflight(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(KIT / "preflight.py"), *args],
        capture_output=True, text=True, cwd=str(REPO), env=dict(os.environ), check=False,
    )


def test_lag_lists_match_generator_and_counts():
    generated = ll.all_lists()
    assert len(generated) == 16
    total = 0
    for name, expected in generated.items():
        actual = (kc.LISTS_DIR / name).read_text(encoding="utf-8")
        assert actual == expected, name
        lines = kc.read_list(kc.LISTS_DIR / name)
        total += len(lines)
        for line in lines:
            tag = kc.tag_of(kc.split_words(line))
            assert "wait" not in tag, tag
    assert total == 89

    # Job 4 fanout/48 has 18 runs (12 Stage 2 + 6 Stage 3 leave0/join0)
    j4 = kc.read_list(kc.LISTS_DIR / "lag_fanout_eval_4A.txt") + kc.read_list(kc.LISTS_DIR / "lag_fanout_eval_4B.txt")
    assert len(j4) == 18
    j4_tags = {kc.tag_of(kc.split_words(line)) for line in j4}
    assert sum("_leave0_" in t for t in j4_tags) == 3
    assert sum("_join0_" in t for t in j4_tags) == 3

    # native/64 deduplicated (9 runs: 5A + 4B)
    n64_a = kc.read_list(kc.LISTS_DIR / "lag_native_eval_1A.txt")
    n64_b = kc.read_list(kc.LISTS_DIR / "lag_native_eval_1B.txt")
    assert (len(n64_a), len(n64_b)) == (5, 4)


def test_lag_seed_scoping_enforced(tmp_path):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)

    # Reject seed 1 in lag_fanout_eval
    p = lists / "lag_fanout_eval_1A.txt"
    p.write_text(p.read_text().replace("_s3101", "_s1").replace("--seeds 3101", "--seeds 1"), encoding="utf-8")
    r = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "lag_fanout_eval", "--lists-dir", str(lists))
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout

    # Reject seed 3101 in existing wisp_fanout_wait
    lists2 = tmp_path / "lists2"
    shutil.copytree(kc.LISTS_DIR, lists2)
    p2 = lists2 / "wisp_fanout_wait_1A.txt"
    p2.write_text(p2.read_text().replace("_s1", "_s3101").replace("--seeds 1", "--seeds 3101"), encoding="utf-8")
    r2 = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "wisp_fanout_wait", "--lists-dir", str(lists2))
    assert r2.returncode == 1 and "PREFLIGHT FAILED" in r2.stdout


def test_check_draft_overlap_supports_lag_stage(tmp_path):
    tag = "fanout_lag_n24_sync_s3100"
    stage_dir = tmp_path / "runs"
    run_dir = stage_dir / tag
    raw = run_dir / "raw"
    art = raw / f"{tag}_artifacts"
    art.mkdir(parents=True)
    cfg = {"verification_batching": {"scheduler": "capacity_knapsack", "wait_for_all_drafts": True}}
    (raw / f"{tag}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (art / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    df = pd.DataFrame([{
        "verification_batch_id": 0, "verification_batch_size": 1,
        "verification_batch_measured_service_ms": 10.0, "server_arrival_ms": 5.0,
        "batch_start_ms": 5.0, "wall_clock_time_ms": 20.0,
        "verification_batch_eligible": 1, "verification_batch_clients_drafting": 0,
    }])
    df.to_csv(raw / f"{tag}.csv", index=False)

    assert cdo.main(["--stage", "lag_fanout_smoke", str(stage_dir)]) == 0
    assert cdo.main(["--stage", "no_such_stage", str(stage_dir)]) == 2


def test_package_runs_retains_lag_columns_only_for_lag_runs():
    all_cols = set(pr.REDUCED_COLUMNS) | set(pr.PAPER_COLUMNS) | set(pr.WAIT_COLUMNS) | set(pr.LAG_COLUMNS)
    df = pd.DataFrame([{c: 1 for c in sorted(all_cols)}])
    cfg = {"simulation": {"num_clients": 16, "seed": 3101}}
    red_lag, miss_lag = pr.reduce_rounds(df, cfg, with_tokens=False, paper_stage=True, wait_stage=True, lag_run=True)
    assert miss_lag == []
    assert set(pr.LAG_COLUMNS) <= set(red_lag.columns)

    red_other, miss_other = pr.reduce_rounds(df, cfg, with_tokens=False, paper_stage=True, wait_stage=True, lag_run=False)
    assert miss_other == []
    assert not any(c.startswith("lag_") for c in red_other.columns)

    for key in ("lag_rule_enabled", "membership_event", "stage3_enabled", "stage3_mode"):
        assert not any(w in key for w in OUTCOME_WORDS), key
