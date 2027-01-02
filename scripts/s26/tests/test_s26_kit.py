"""Unit and dry-run tests for the s26 UltraChat run kit."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts" / "s26"), str(ROOT / "scripts" / "s24")]

import s26_common as s26  # noqa: E402
import ultrachat_loop as ul  # noqa: E402


def test_lists_and_workload_sha256() -> None:
    assert s26.WORKLOAD_FILE.exists()
    assert s26.sha256_file(s26.WORKLOAD_FILE) == s26.WORKLOAD_SHA256
    pool = ul.load_ultrachat_pool()
    assert len(pool) == 3000
    assert len({sid for sid, _ in pool}) == 3000

    first = s26.stage_lines("s26_first")
    main = s26.stage_lines("s26_main")
    assert len(first) == 1
    assert len(main) == 15
    tags = [l.tag for l in first + main]
    assert len(tags) == len(set(tags)) == 16


def test_dry_run_pilot_and_main_n8_n128(tmp_path: Path) -> None:
    for n, arms, seed in [(128, "pilot", 5200), (8, "low", 5201), (128, "high", 5201)]:
        out = tmp_path / f"uc_7b_n{n}_{arms}"
        cmd = [
            sys.executable, str(ROOT / "scripts/s26/ultrachat_loop.py"),
            "--target", "7b", "--clients", str(n), "--seed", str(seed),
            "--arms", arms, "--out-dir", str(out), "--dry-run",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"failed: {res.stderr}\n{res.stdout}"
        assert (out / "check.txt").read_text().startswith("OK")
        meta = json.loads((out / "meta.json").read_text())
        assert meta["workload_sha256"] == s26.WORKLOAD_SHA256
        expected_arms = {"pilot": s26.PILOT_ARMS, "low": s26.LOW_ARMS, "high": s26.HIGH_ARMS}[arms]
        assert list(meta["arms"].keys()) == list(expected_arms)
        for arm in expected_arms:
            assert (out / arm / "tokens.csv.gz").exists()


def test_submit_dry_run_and_fast_head_env() -> None:
    env = {**os.environ, "AUCSPEC_REPO": str(ROOT)}
    res = subprocess.run(
        ["bash", str(ROOT / "scripts/s26/submit_s26.sh"), "--dry-run"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    lines = [l for l in res.stdout.splitlines() if l.startswith("DRY:")]
    assert len(lines) == 3
    assert "--gpus-per-node=1" in lines[0]
    assert "--gpus-per-node=8" in lines[1]
    assert "--gpus-per-node=7" in lines[2]

    # Verify fast_head honors FAST_HEAD_MAX_PREFIX_TOKENS=256 and FAST_HEAD_MAX_PREFIX_BLOCKS=32768
    code = (
        "import sys; sys.path.insert(0, 'scripts/s24'); import fast_head as fh; "
        "assert fh.MAX_PREFIX_TOKENS == 256 and fh.MAX_PREFIX_BLOCKS == 32768"
    )
    env2 = {**os.environ, "FAST_HEAD_MAX_PREFIX_TOKENS": "256", "FAST_HEAD_MAX_PREFIX_BLOCKS": "32768"}
    res2 = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env2, capture_output=True, text=True)
    assert res2.returncode == 0, res2.stderr
