"""Whether the jobs of s21_loop and s21_ordinary may start.

  bash scripts/s8/python_env_s8.sh scripts/s21/gate_s21.py [--dry-run]

The last line is GATE OPEN (exit code 0) only if all of this holds for each run of s21_first:

  - its meta file has exit=0
  - the first line of its check.txt is exactly OK
  - it is no dry run, and it ran with the commit of this worktree
  - its meta.json says that the target was asked for in a process of its own, and the two process numbers differ

Otherwise there is one line `GATE CLOSED: <run>: <condition>` for each condition that does not hold, and the exit code is 1.

--dry-run: the same for the dry runs in results/s21/dry. They have no worker process, so instead of the process numbers the
engine arguments of the target must name the worker. The last line is GATE OPEN (DRY RUN).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s21_common as s21  # noqa: E402

s19 = s21.s19
FIRST_STAGE = "s21_first"


def process_problems(meta: dict, dry_run: bool) -> list[str]:
    if dry_run:
        arguments = meta.get("target_engine_arguments") or meta.get("engine_arguments") or {}
        return [] if arguments.get("distributed_executor_backend") == "mp" else ["no worker process was asked for the target"]
    record = meta.get("processes")
    if not isinstance(record, dict):
        return ["meta.json does not name the processes"]
    problems = [] if record.get("asked") == "target" else [f"the target was not asked for in a process of its own: {record.get('asked')}"]
    main, target = record.get("main_pid"), record.get("target_pid")
    if type(main) is not int or type(target) is not int:
        problems.append(f"the process numbers are not known: main program {main}, target {target}")
    elif main == target:
        problems.append(f"the target runs in the process of the main program, {main}")
    return problems


def run_problems(run: Path, commit: str | None, dry_run: bool) -> list[str]:
    code, first, wanted = s21.exit_code(run), s21.first_line(run), s19.DRY_RUN * dry_run + s19.OK
    if not s21.output_of(run):
        return ["there is no output of it"]
    problems = [] if code == "0" else [f"its meta file has exit={code}" if code is not None else "it did not end"]
    if first is None:
        problems.append("there is no check.txt")
    elif first != wanted:
        problems.append(f"check.txt begins with {first!r}")
    try:
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [*problems, f"meta.json cannot be read: {type(exc).__name__}"]
    if not isinstance(meta, dict):
        return [*problems, "meta.json holds no record"]
    if meta.get("dry_run") is not dry_run:
        problems.append("it is no dry run" if dry_run else "it is a dry run")
    if commit is None:
        problems.append("git does not name the commit of this worktree")
    elif meta.get("commit") != commit:
        problems.append(f"it ran with commit {meta.get('commit')} and not with {commit}")
    return problems + process_problems(meta, dry_run)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    runs = s21.REPO_ROOT / (s21.DRY_RESULTS_DIR if args.dry_run else s21.RESULTS_DIR) / FIRST_STAGE / "runs"
    commit = s19.sc.git_commit()
    closed = [f"{line.tag}: {problem}" for line in s21.stage_lines(FIRST_STAGE)
              for problem in run_problems(runs / line.tag, commit, args.dry_run)]
    for reason in closed:
        print(f"GATE CLOSED: {reason}")
    if closed:
        return 1
    print("GATE OPEN (DRY RUN)" if args.dry_run else "GATE OPEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
