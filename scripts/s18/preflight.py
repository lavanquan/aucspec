"""Check of the s18 kit before a job is submitted. No GPU, no model.

  bash scripts/s8/python_env_s8.sh scripts/s18/preflight.py [--stage STAGE [--job K] [--again]]

Checks: a clean worktree on a known commit; every list equal to s18_common.py; the clients and the prompt catalogs, read
from the offline cache; the articles for the timings; the weights of the 7B, 14B and 1.5B models; 50 GB of free space; no
output of the runs that are to be submitted (not checked with --again). The folder with the 32B weights is printed, or
`32B absent`; the stage s18_32b needs them.

The last line is PREFLIGHT OK (exit code 0) or PREFLIGHT FAILED (exit code 1).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s18_common as sc  # noqa: E402

FREE_BYTES = 50 * 10**9
ARTICLES = 11490


def code_problems() -> list[str]:
    problems = []
    commit = sc.git_commit()
    if commit is None:
        problems.append("git does not name the commit of this worktree")
    else:
        print(f"commit {commit}")
    clean = sc.git_tree_clean()
    if clean is None:
        problems.append("git status failed, so the state of the worktree is not known")
    elif not clean:
        problems.append("the worktree is changed: git status --short must print nothing outside results/")
    return problems + sc.lists_problems()


def all_runs() -> list[sc.Run]:
    return [sc.Run(workload, clients, seed) for (workload, clients), seeds in sc.SEEDS.items() for seed in seeds]


def clients_problems() -> list[str]:
    found = {}
    for run in all_runs():
        try:
            problem = sc.clients_problem(run, sc.all_clients(run))
        except (OSError, ValueError) as exc:
            problem = str(exc)
        if problem:
            found[problem] = None
    return list(found)


def catalog_problems(dataset_cfg: dict) -> list[str]:
    from agreement_by_position import load_catalog

    problems, done = [], set()
    for run in all_runs():
        if run.catalog in done:
            continue
        done.add(run.catalog)
        split, seed, count = run.catalog
        try:
            problem = sc.catalog_problem(run, [s.prompt for s in load_catalog(dict(dataset_cfg, seed=seed), split, count)])
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - every reason is a line of the preflight
            problem = f"catalog {split} with shuffle seed {seed} cannot be read: {type(exc).__name__}: {exc}"
        if problem:
            problems.append(problem)
    return problems


def article_problems() -> list[str]:
    try:
        rows = sc.s8_preflight().split_rows_from_cache("test", {"name": "cnn_dailymail", "streaming": False})
    except Exception as exc:  # noqa: BLE001 - as above
        return [f"cnn_dailymail/test cannot be read: {type(exc).__name__}: {exc}"]
    return [] if rows == ARTICLES else [f"cnn_dailymail/test has {rows} articles, {ARTICLES} expected"]


def weights_problems(needs_32b: bool) -> list[str]:
    cache = os.environ.get("HF_HUB_CACHE")
    problems = []
    for models in (sc.TARGETS["7b"].models, sc.TARGETS["14b"].models, (sc.DRAFT_MODEL,)):
        found = sc.find_weights(models, cache)
        if isinstance(found, list):
            problems += found
    found = sc.find_weights(sc.TARGETS["32b"].models, cache)
    if isinstance(found, list):
        print("32B absent")
        if needs_32b:
            problems += found
    else:
        print(f"32B in {found[1]}")
    return problems


def output_problems(stage: str, job: int | None) -> list[str]:
    names = sc.STAGES[stage]
    if job is not None:
        if not 1 <= job <= len(names):
            return [f"stage {stage} has no job {job}"]
        names = (names[job - 1],)
    runs = sc.REPO_ROOT / sc.RESULTS_DIR / stage / "runs"
    return [f"there is output of {line.tag} already in {runs}" for name in names for line in sc.job_lists()[name]
            if any((runs / f"{line.tag}{end}").exists() for end in ("", ".log", ".meta"))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(sc.STAGES))
    ap.add_argument("--job", type=int)
    ap.add_argument("--again", action="store_true")
    args = ap.parse_args(argv)
    if (args.job is not None or args.again) and args.stage is None:
        ap.error("--job and --again need --stage")
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        sys.path.append(str(path))
    import yaml

    config = yaml.safe_load((sc.REPO_ROOT / sc.CONFIG).read_text(encoding="utf-8"))
    problems = code_problems() + clients_problems()
    with contextlib.redirect_stdout(io.StringIO()):  # the dataset library prints there
        problems += catalog_problems(config["dataset"]) + article_problems()
    problems += weights_problems(needs_32b=args.stage == "s18_32b")
    free = shutil.disk_usage(sc.REPO_ROOT).free
    if free < FREE_BYTES:
        problems.append(f"{free / 1e9:.0f} GB free in {sc.REPO_ROOT}, {FREE_BYTES / 1e9:.0f} GB needed")
    if args.stage and not args.again:
        problems += output_problems(args.stage, args.job)
    for problem in problems:
        print(f"!! {problem}")
    print("PREFLIGHT FAILED" if problems else "PREFLIGHT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
