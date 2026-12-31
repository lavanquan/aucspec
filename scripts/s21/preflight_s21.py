"""Check of the s21 kit before the jobs are submitted. No GPU, no model.

  bash scripts/s8/python_env_s8.sh scripts/s21/preflight_s21.py [--stage STAGE]

Checks: a clean worktree on a known commit; every list equal to s21_common.py; vLLM 0.9.1; the check that the kit uses for each
target; the prompts and the articles, read from the offline cache, and the weights of the 7B, 14B and 1.5B models, by the
functions of the earlier kits; 50 GB of free space; no output of the stages, or of STAGE only.

The last line is PREFLIGHT OK (exit code 0) or PREFLIGHT FAILED (exit code 1).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import shutil
import sys
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s21_common as s21  # noqa: E402

s19 = s21.s19


def s19_preflight() -> ModuleType:
    """By its path, since the s18 kit has a file of the same name."""
    spec = importlib.util.spec_from_file_location("s19_preflight", s19.KIT_DIR / "preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def accepted_problems(path: Path = s19.ACCEPTED_CHECK_FILE) -> list[str]:
    """The runs refuse to start if this file names another check, or another engine for ordinary decoding."""
    try:
        found = s19.accepted_specs(path)
    except ValueError as exc:
        return [str(exc)]
    return [f"{path.name} does not name the open check in the same engine for {target}" for target in ("7b", "14b")
            if target not in found or (found[target].check, found[target].none) != ("open", "same_engine")]


def output_problems(stages: list[str], results: Path = s21.REPO_ROOT / s21.RESULTS_DIR) -> list[str]:
    problems = []
    for stage in stages:
        folder = results / stage
        runs = [line.tag for line in s21.stage_lines(stage) if s21.output_of(folder / "runs" / line.tag)]
        problems += [f"there is output of {tag} already in {folder / 'runs'}" for tag in runs]
        if folder.exists() and not runs:
            problems.append(f"there is a folder {folder} already")
        problems += [f"there is a package {path} already" for path in sorted((results / "packages").glob(f"{stage}.tar.gz*"))]
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=list(s21.STAGES))
    args = ap.parse_args(argv)
    kit = s19_preflight()
    sc, before = s19.sc, kit.s18_preflight()
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        sys.path.append(str(path))
    import yaml

    config = yaml.safe_load((sc.REPO_ROOT / sc.CONFIG).read_text(encoding="utf-8"))
    problems = before.code_problems() + s19.lists_problems() + s21.lists_problems() + kit.engine_problems() + accepted_problems()
    with contextlib.redirect_stdout(io.StringIO()):  # the dataset library prints there
        problems += before.catalog_problems(config["dataset"]) + before.article_problems()
    problems += before.weights_problems(needs_32b=False)
    free = shutil.disk_usage(sc.REPO_ROOT).free
    if free < before.FREE_BYTES:
        problems.append(f"{free / 1e9:.0f} GB free in {sc.REPO_ROOT}, {before.FREE_BYTES / 1e9:.0f} GB needed")
    problems += output_problems([args.stage] if args.stage else list(s21.STAGES))
    for problem in problems:
        print(f"!! {problem}")
    print("PREFLIGHT FAILED" if problems else "PREFLIGHT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
