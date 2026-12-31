"""Whether the jobs of s22_times may start.

  bash scripts/s8/python_env_s8.sh scripts/s22/gate_s22.py [--dry-run]

The last line is GATE OPEN (exit code 0) only if all of this holds for both pilots (7B and 32B):

  - the meta file has exit=0, and check.txt begins with OK; a run says so only if its states were finite in every round
  - it is no dry run, it ran with the commit of this worktree, and the target ran in a process of its own
  - every row of timing.csv.gz, plain.csv.gz and states.csv is there, and every number in them is finite

Otherwise there is one line `GATE CLOSED: <run>: <condition>` for each condition that does not hold, and the exit code is 1.
The replays are not looked at. --dry-run: the same for the dry runs in results/s22/dry; the last line is GATE OPEN (DRY RUN).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_rows  # noqa: E402
import s22_common as s22  # noqa: E402

s19, s21 = s22.s19, s22.s21


def table(path: Path) -> list[dict[str, str]]:
    opened = gzip.open(path, "rt", encoding="utf-8", newline="") if path.suffix == ".gz" else path.open(encoding="utf-8", newline="")
    with opened as handle:
        return list(csv.DictReader(handle))


def table_problems(run: Path, target: str) -> list[str]:
    problems = []
    checks = (("timing.csv.gz", lambda rows: pilot_rows.rows_problems(rows, s22.heads_of(target), pilot=True), pilot_rows.NUMBERS),
              ("plain.csv.gz", pilot_rows.plain_problems, ("check_ms",)), ("states.csv", pilot_rows.states_problems, ("cosine",)))
    for name, missing, numbers in checks:
        try:
            rows = table(run / name)
            problems += [f"{name}: {text}" for text in missing(rows)[:3]]
            if any(row[column] and not math.isfinite(float(row[column])) for row in rows for column in numbers):
                problems.append(f"{name} holds a number that is not finite")
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{name} cannot be read: {type(exc).__name__}")
    return problems


def run_problems(run: Path, target: str, commit: str | None, dry_run: bool) -> list[str]:
    if not s21.output_of(run):
        return ["there is no output of it"]
    code, first, wanted = s21.exit_code(run), s21.first_line(run), s19.DRY_RUN * dry_run + s19.OK
    problems = [] if code == "0" else [f"its meta file has exit={code}" if code is not None else "it did not end"]
    if first != wanted:
        problems.append("there is no check.txt" if first is None else f"check.txt begins with {first!r}")
    try:
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("no record")
    except (OSError, ValueError) as exc:
        return [*problems, f"meta.json cannot be read: {type(exc).__name__}"]
    if meta.get("dry_run") is not dry_run:
        problems.append("it is no dry run" if dry_run else "it is a dry run")
    if commit is None:
        problems.append("git does not name the commit of this worktree")
    elif meta.get("commit") != commit:
        problems.append(f"it ran with commit {meta.get('commit')} and not with {commit}")
    processes = meta.get("processes") or {}
    if not dry_run and (type(processes.get("target_pid")) is not int or processes["target_pid"] == processes.get("main_pid")):
        problems.append("the target did not run in a process of its own")
    return problems + table_problems(run, target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    runs = s22.REPO_ROOT / (s22.DRY_RESULTS_DIR if args.dry_run else s22.RESULTS_DIR) / s22.FIRST_STAGE / "runs"
    commit = s19.sc.git_commit()
    closed = [f"{tag}: {problem}" for tag in s22.PILOTS for problem in run_problems(runs / tag, tag.split("_")[1], commit, args.dry_run)]
    for reason in closed:
        print(f"GATE CLOSED: {reason}")
    if closed:
        return 1
    print("GATE OPEN (DRY RUN)" if args.dry_run else "GATE OPEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
