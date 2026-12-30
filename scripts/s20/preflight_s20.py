"""Preflight checks for the s20 Setonix kit before submitting any job.

  bash scripts/s8/python_env_s8.sh scripts/s20/preflight_s20.py [--stage STAGE [--job K] [--again]]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s20_common as s20  # noqa: E402


def output_problems(stage: str, job: int | None) -> list[str]:
    if job is not None and not 1 <= job <= len(s20.STAGES[stage].lists):
        return [f"stage {stage} has no job {job}"]
    runs = s20.REPO_ROOT / s20.RESULTS_DIR / stage / "runs"
    return [f"output of {line.tag} already exists in {runs}" for line in s20.stage_lines(stage, job)
            if any((runs / f"{line.tag}{end}").exists() for end in ("", ".log", ".meta"))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=sorted(s20.STAGES))
    ap.add_argument("--job", type=int)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--local-only", action="store_true", help="skip vLLM/weights checks (for Mac dry runs)")
    args = ap.parse_args(argv)
    if (args.job is not None or args.again) and args.stage is None:
        ap.error("--job and --again need --stage")

    problems = s20.lists_problems()
    if not args.local_only:
        sys.path.insert(0, str(s20.KIT_DIR.parent / "s19"))
        import preflight as s19_pre  # noqa: E402
        before = s19_pre.s18_preflight()
        problems += before.code_problems() + s19_pre.engine_problems()
        needs_32b = args.stage is not None and s20.STAGES[args.stage].needs_32b
        problems += before.weights_problems(needs_32b=needs_32b)
        free = shutil.disk_usage(s20.REPO_ROOT).free
        if free < before.FREE_BYTES:
            problems.append(f"{free / 1e9:.0f} GB free, {before.FREE_BYTES / 1e9:.0f} GB needed")
    if args.stage and not args.again:
        problems += output_problems(args.stage, args.job)

    for p in problems:
        print(f"!! {p}")
    print("PREFLIGHT FAILED" if problems else "PREFLIGHT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
