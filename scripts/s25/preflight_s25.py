#!/usr/bin/env python3
"""Preflight and gate checks for s25 (isolated 32B N=128 + M3 Cell D)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(KIT_DIR), str(KIT_DIR.parent / "s22")]
import s22_common as s22  # noqa: E402
import s25_common as s25  # noqa: E402


def preflight() -> int:
    problems = []
    # Isolated 32B N=128 needs the 32b_a head
    folder = s22.heads_dir() / "32b_a"
    if p := s22.head_problem("32b_a", folder):
        problems.append(f"head 32b_a: {p}")
    for stage in s25.STAGES.values():
        for name in stage.lists:
            if not (s25.LISTS_DIR / name).exists():
                problems.append(f"missing list {s25.LISTS_DIR / name}")
    if problems:
        for p in problems:
            print("PREFLIGHT PROBLEM:", p, file=sys.stderr)
        return 1
    print("PREFLIGHT OK")
    return 0


def gate(base_dir: Path) -> int:
    first_dir = base_dir / "s25_first"
    bad = []
    for line in s25.stage_lines("s25_first"):
        st = s25.run_state(first_dir, line.tag)
        if st != s25.GOOD:
            bad.append(f"{line.tag}: {st}")
    if bad:
        print("GATE CLOSED:", "; ".join(bad), file=sys.stderr)
        return 1
    print("GATE OPEN")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gate", action="store_true")
    p.add_argument("--base", type=Path, default=Path(s25.RESULTS_DIR))
    args = p.parse_args()
    raise SystemExit(gate(args.base) if args.gate else preflight())
