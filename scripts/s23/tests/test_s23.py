"""Unit and dry-run integration tests for s23 (Direction B M1 EAGLE-3 closed-loop kit)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = KIT_DIR.parents[1]
sys.path[:0] = [str(KIT_DIR)]
import s23_common as s23  # noqa: E402


def test_lists_match_definition():
    lists = s23.job_lists()
    assert len(lists["first.txt"]) == 2
    assert sum(len(lists[f"loop_{i}.txt"]) for i in range(1, 6)) == 40
    for name, lines in lists.items():
        path = s23.LISTS_DIR / name
        assert path.exists(), f"missing {path}"
        actual = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert actual == [ln.text() for ln in lines]


def test_dry_run_pilot_and_gate(tmp_path):
    out_dir = tmp_path / "pilot_7b_n8_s5201"
    res = subprocess.run(
        [sys.executable, str(KIT_DIR / "head_loop.py"),
         "--target", "7b", "--clients", "8", "--seed", "5201",
         "--arms", "pilot", "--out-dir", str(out_dir), "--dry-run"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (out_dir / "check.txt").read_text(encoding="utf-8").startswith("OK")
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert set(meta["arms"].keys()) == {"none", "clients12", "head4"}
    for arm, info in meta["arms"].items():
        assert info["floor_tok_s"] > 0.0
        assert (out_dir / arm / "tokens.csv.gz").exists()


def test_gate_must_fail_when_pilot_missing(tmp_path):
    res = subprocess.run(
        [sys.executable, str(KIT_DIR / "preflight_s23.py"), "--gate", "--base", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode != 0
    assert "GATE CLOSED" in res.stderr
