"""Check of the s22 kit before the jobs are submitted. No GPU, no model.

  bash scripts/s8/python_env_s8.sh scripts/s22/preflight_s22.py [--stage STAGE | --run TAG]

Checks: a clean worktree on a known commit; every list equal to s22_common.py; the recorded answers; vLLM 0.9.1 and the versions of torch
and transformers of the earlier runs; the prompts and the articles, read from the offline cache; the weights of the 7B, 14B, 32B and 1.5B
models; the five heads (size and sha256); 50 GB of free space; no output of the stages, or of STAGE or of the run TAG only.

The last line is PREFLIGHT OK (exit code 0) or PREFLIGHT FAILED (exit code 1).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s22_common as s22  # noqa: E402

from preflight_s21 import s19_preflight  # noqa: E402

s19, s21 = s22.s19, s22.s21
VERSIONS = {"torch": ("2.7.1", "2.7.1a0"), "transformers": ("4.51.3",)}  # the torch module of the cluster is a build of 2.7.1 and calls itself 2.7.1a0+git...


def head_problems() -> list[str]:
    base = s22.heads_dir()
    found = [f"head {name}: {problem}" for name in s22.HEADS if (problem := s22.head_problem(name, base / name))]
    return found + ["please give first: bash scripts/s22/fetch_heads.sh (on a login node)"] if found else []


def answer_problems() -> list[str]:
    problems = []
    for target in s22.ANSWERS_SHA256:
        try:
            s22.recorded_answers(target)
        except (OSError, ValueError) as exc:
            problems.append(f"recorded answers of {target}: {exc}")
    return problems


def version_problems() -> list[str]:
    problems = []
    for name, wanted in VERSIONS.items():
        try:
            found = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found = "absent"
        if found.split("+")[0] not in wanted:
            problems.append(f"{name} is {found}, {' or '.join(wanted)} expected")
    return problems


def output_problems(stages: list[str], tag: str | None = None, results: Path = s22.REPO_ROOT / s22.RESULTS_DIR) -> list[str]:
    problems = []
    for stage in stages:
        folder = results / stage
        runs = [line.tag for line in s22.stage_lines(stage) if tag in (None, line.tag) and s21.output_of(folder / "runs" / line.tag)]
        problems += [f"there is output of {found} already in {folder / 'runs'}" for found in runs]
        if tag is None and folder.exists() and not runs:
            problems.append(f"there is a folder {folder} already")
        packed = sorted((results / "packages").glob(f"{stage}.tar.gz*"))
        if tag is None and packed:
            problems.append(f"there is a package {packed[0]} already. Please set the folder aside: mv {results}/packages {results}/packages_{int(time.time())}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--stage", choices=list(s22.STAGES))
    which.add_argument("--run")
    args = ap.parse_args(argv)
    stage = s22.stage_of(args.run) if args.run else args.stage
    if args.run and stage is None:
        ap.error(f"no run {args.run}")
    kit = s19_preflight()
    sc, before = s19.sc, kit.s18_preflight()
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        sys.path.append(str(path))
    import yaml

    config = yaml.safe_load((sc.REPO_ROOT / sc.CONFIG).read_text(encoding="utf-8"))
    problems = before.code_problems() + s19.lists_problems() + s22.lists_problems() + answer_problems()
    problems += kit.engine_problems() + version_problems()
    with contextlib.redirect_stdout(io.StringIO()):  # the dataset library prints there
        problems += before.catalog_problems(config["dataset"]) + before.article_problems()
    problems += before.weights_problems(needs_32b=True) + head_problems()
    free = shutil.disk_usage(sc.REPO_ROOT).free
    if free < before.FREE_BYTES:
        problems.append(f"{free / 1e9:.0f} GB free in {sc.REPO_ROOT}, {before.FREE_BYTES / 1e9:.0f} GB needed")
    problems += output_problems([stage] if stage else list(s22.STAGES), args.run)
    for problem in problems:
        print(f"!! {problem}")
    print("PREFLIGHT FAILED" if problems else "PREFLIGHT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
