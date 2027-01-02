#!/usr/bin/env python3
"""Preflight and gate checks for s26 (UltraChat 7B closed-loop validation)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(KIT_DIR), str(KIT_DIR.parent / "s22")]
import s22_common as s22  # noqa: E402
import s26_common as s26  # noqa: E402


def preflight() -> int:
    problems = []
    if not s26.WORKLOAD_FILE.exists():
        problems.append(f"missing workload {s26.WORKLOAD_FILE}")
    else:
        got = s26.sha256_file(s26.WORKLOAD_FILE)
        if got != s26.WORKLOAD_SHA256:
            problems.append(f"workload sha256 mismatch: {got} != {s26.WORKLOAD_SHA256}")
    folder = s22.heads_dir() / "7b_a"
    if p := s22.head_problem("7b_a", folder):
        problems.append(f"head 7b_a: {p}")
    for stage in s26.STAGES.values():
        for name in stage.lists:
            if not (s26.LISTS_DIR / name).exists():
                problems.append(f"missing list {s26.LISTS_DIR / name}")
    if problems:
        for p in problems:
            print("PREFLIGHT PROBLEM:", p, file=sys.stderr)
        return 1
    print("PREFLIGHT OK")
    return 0


def gate(base_dir: Path) -> int:
    first_dir = base_dir / "s26_first"
    bad = []
    for line in s26.stage_lines("s26_first"):
        st = s26.run_state(first_dir, line.tag)
        if st != s26.GOOD:
            bad.append(f"{line.tag}: {st}")
    if bad:
        print("GATE CLOSED:", "; ".join(bad), file=sys.stderr)
        return 1
    print("GATE OPEN")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gate", action="store_true")
    p.add_argument("--base", type=Path, default=Path(s26.RESULTS_DIR))
    args = p.parse_args()
    raise SystemExit(gate(args.base) if args.gate else preflight())
