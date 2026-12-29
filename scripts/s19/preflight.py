"""Check of the s19 kit before a job is submitted. No GPU, no model.

  bash scripts/s8/python_env_s8.sh scripts/s19/preflight.py [--stage STAGE [--job K] [--again]]

Checks: a clean worktree on a known commit; every list equal to s19_common.py; vLLM 0.9.1; the prompts and the articles,
read from the offline cache, and the weights of the 7B, 14B and 1.5B models, by the functions of the s18 kit; 50 GB of
free space; the runs of the stages that must be good before; no output of the runs that are to be submitted (not checked
with --again).

The last line is PREFLIGHT OK (exit code 0) or PREFLIGHT FAILED (exit code 1).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import shutil
import sys
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s19_common as s19  # noqa: E402

VLLM_VERSION = "0.9.1"


def s18_preflight() -> ModuleType:
    """By its path, since this file has the same name."""
    spec = importlib.util.spec_from_file_location("s18_preflight", s19.KIT_DIR.parent / "s18" / "preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def engine_problems() -> list[str]:
    """The changes of the engine are written for one version."""
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return ["vLLM is not installed"]
    return [] if version.split("+")[0] == VLLM_VERSION else [f"vLLM is {version}, {VLLM_VERSION} expected"]


def output_problems(stage: str, job: int | None) -> list[str]:
    if job is not None and not 1 <= job <= len(s19.STAGES[stage].lists):
        return [f"stage {stage} has no job {job}"]
    runs = s19.REPO_ROOT / s19.RESULTS_DIR / stage / "runs"
    return [f"there is output of {line.tag} already in {runs}" for line in s19.stage_lines(stage, job)
            if any((runs / f"{line.tag}{end}").exists() for end in ("", ".log", ".meta"))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(s19.STAGES))
    ap.add_argument("--job", type=int)
    ap.add_argument("--again", action="store_true")
    args = ap.parse_args(argv)
    if (args.job is not None or args.again) and args.stage is None:
        ap.error("--job and --again need --stage")
    sc, before = s19.sc, s18_preflight()
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        sys.path.append(str(path))
    import yaml

    config = yaml.safe_load((sc.REPO_ROOT / sc.CONFIG).read_text(encoding="utf-8"))
    problems = before.code_problems() + s19.lists_problems() + engine_problems()
    with contextlib.redirect_stdout(io.StringIO()):  # the dataset library prints there
        problems += before.catalog_problems(config["dataset"]) + before.article_problems()
    needs_32b = args.stage in ("s19_32b_pilot", "s19_32b") or (args.stage == "s19_context" and args.job != 1)
    problems += before.weights_problems(needs_32b=needs_32b)
    free = shutil.disk_usage(sc.REPO_ROOT).free
    if free < before.FREE_BYTES:
        problems.append(f"{free / 1e9:.0f} GB free in {sc.REPO_ROOT}, {before.FREE_BYTES / 1e9:.0f} GB needed")
    if args.stage:
        problems += s19.needed_problems(args.stage)
        if not args.again:
            problems += output_problems(args.stage, args.job)
    for problem in problems:
        print(f"!! {problem}")
    print("PREFLIGHT FAILED" if problems else "PREFLIGHT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
