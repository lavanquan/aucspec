#!/usr/bin/env python3
"""Preflight and gate checks for s24 (M1 clean v2 + M2 N=128 on 7B & 32B)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(KIT_DIR), str(KIT_DIR.parent / "s22")]
import s22_common as s22  # noqa: E402
import s24_common as s24  # noqa: E402


def preflight() -> int:
    problems = []
    for head in s24.HEAD_FOR_TARGET.values():
        folder = s22.heads_dir() / head
        if p := s22.head_problem(head, folder):
            problems.append(f"head {head}: {p}")
    for stage in s24.STAGES.values():
        for name in stage.lists:
            if not (s24.LISTS_DIR / name).exists():
                problems.append(f"missing list {s24.LISTS_DIR / name}")
    if problems:
        for p in problems:
            print("PREFLIGHT PROBLEM:", p, file=sys.stderr)
        return 1
    print("PREFLIGHT OK")
    return 0


def gate(base_dir: Path) -> int:
    first_dir = base_dir / "s24_first"
    bad = []
    for line in s24.stage_lines("s24_first"):
        st = s24.run_state(first_dir, line.tag)
        if st != s24.GOOD:
            bad.append(f"{line.tag}: {st}")
    if bad:
        print("GATE CLOSED:", "; ".join(bad), file=sys.stderr)
        return 1
    print("GATE OPEN")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gate", action="store_true")
    p.add_argument("--base", type=Path, default=Path(s24.RESULTS_DIR))
    args = p.parse_args()
    raise SystemExit(gate(args.base) if args.gate else preflight())
