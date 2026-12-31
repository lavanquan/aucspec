"""Packs the output of the s22 stages and says what each run gave.

  bash scripts/s22/package_s22.sh [--dry-run]

For each stage with output: one line for each run, with its exit code and the first line of its check.txt. Every run that failed, did not
end or is missing is named again before the last lines. Then results/s22/<stage> goes into results/s22/packages/<stage>.tar.gz as it is
(runs, logs, meta files and job outputs), with a .sha256 file beside it. The archive is read again and compared with the files on the disk.
An archive that is there already is not overwritten.

The last line is PACKAGE OK (exit code 0) if every stage with output was packed and its archive can be read, whatever its runs gave;
NOTHING TO PACK (exit code 4); or PACKAGE FAILED (exit code 3).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s22_common as s22  # noqa: E402

from package_s21 import pack  # noqa: E402

s21 = s22.s21


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    shown = s22.DRY_RESULTS_DIR if args.dry_run else s22.RESULTS_DIR
    base = s22.REPO_ROOT / shown
    count: Counter = Counter()
    not_good, problems, written = [], [], []
    for stage in s22.STAGES:
        folder = base / stage
        tags = [line.tag for line in s22.stage_lines(stage)]
        for tag in tags:
            state, said = s21.state_of(folder / "runs" / tag, args.dry_run)
            count[state] += 1
            if state != s21.MISSING:
                print(f"{stage} {tag}: {said}")
            if state != s21.GOOD:
                not_good.append(f"!! {stage} {tag}: {state}")
        unknown = {path.name.removesuffix(".log").removesuffix(".meta") for path in (folder / "runs").glob("*")} - set(tags)
        not_good += [f"!! {stage} {name}: this run is in no list; it is packed too" for name in sorted(unknown)]
        if not any(path.is_file() for path in folder.rglob("*")):
            print(f"{stage}: no output, so no package")
        elif problem := pack(folder, base / "packages"):
            problems.append(f"!! {stage} is not packed: {problem}")
        else:
            written += [f"{shown}/packages/{stage}.tar.gz", f"{shown}/packages/{stage}.tar.gz.sha256"]
    for text in (*not_good, *problems):
        print(text)
    print("runs: " + ", ".join(f"{count[state]} {state}" for state in (s21.GOOD, s21.FAILED, s21.NOT_ENDED, s21.MISSING)))
    if problems:
        print(f"When squeue --me shows none of the jobs: mv {shown}/packages {shown}/packages_{int(time.time())}, then the same command again")
        print("PACKAGE FAILED")
        return 3
    if not written:
        print(f"There is no output in {shown}. If the jobs were submitted, please send the output of squeue --me")
        print("NOTHING TO PACK")
        return 4
    print("Please send the lines above and these files:")
    for text in written:
        print(text)
    print("PACKAGE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
