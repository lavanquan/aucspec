"""Compare the run_config.json of a finished run with the settings of one list line of the kit.

  bash scripts/s8/python_env_s8.sh scripts/s8/compare_run_config.py RUN_CONFIG TAG [--stage STAGE]

TAG is the tag of a line in scripts/s8/lists, for example fanout_lift_n48_s1. A tag is unique within a stage only: some
tags stand in two stages with other settings, for example fanout_static_depth4_n64_s1. For such a tag --stage is
required, and without it the script stops and names the stages. The settings of the line are built as preflight.py
builds them, with the launcher string of its stage, and no run is started. Every field that differs is printed with
both values. Exit 0 if all fields agree, 1 if at least one differs, 2 if the comparison is not possible.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preflight as pf  # noqa: E402
import s8_common as kc  # noqa: E402

ABSENT = "<absent>"


def harmless(key: str, in_file, in_line) -> str | None:
    """Why a difference cannot change a run, or None. It is printed in both cases."""
    if key == "simulation.output_csv":
        return "the output path"
    if key == "simulation.require_full_catalog":
        return "the kit stops a run whose prompt catalog is short; the key changes no round"
    if key == "models.target_native_tail" and {str(in_file), str(in_line)} == {ABSENT, "8"}:
        return "8 is the default"
    return None


def line_of_tag(tag: str, stage: str | None = None) -> tuple[str, str, str]:
    """(stage, mode, list line) of a tag in the shipped lists. Stops if more than one stage has the tag and none is named."""
    jobs = kc.read_stages()
    if stage is not None and stage not in {job.stage for job in jobs}:
        raise SystemExit(f"unknown stage {stage}")
    found = [(job.stage, job.mode, line) for job in jobs if stage in (None, job.stage)
             for name in (job.list_a, job.list_b) if name
             for line in kc.read_list(kc.LISTS_DIR / name) if kc.tag_of(kc.split_words(line)) == tag]
    if not found:
        raise SystemExit(f"no list line has the tag {tag}" + (f" in stage {stage}" if stage else ""))
    if len(found) > 1:
        raise SystemExit(f"the tag {tag} stands in more than one stage, name one with --stage: "
                         + ", ".join(name for name, _, _ in found))
    return found[0]


def config_of_line(mode: str, line: str) -> dict:
    if mode == "agreement":
        raise SystemExit("an agreement run has no run_config.json")
    scratch = kc.REPO_ROOT / kc.RESULTS_DIR   # left out of the clean-tree check, as in preflight.py
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".s8-compare-", dir=scratch) as tmp:
        cfg = pf.YamlBuilder(Path(tmp)).build(pf.common_string(mode).split() + kc.split_words(line))[0]
    sim = cfg["simulation"]
    if sim.get("nested_population"):   # the simulator writes the size of the catalog over this key when it starts
        cfg["dataset"]["num_questions"] = int(sim["population_n_max"]) * int(sim["questions_per_client"])
    return cfg


def compare(run_config: dict, cfg: dict) -> tuple[list[tuple[str, object, object]], list[str]]:
    """(fields that differ as (name, value in the file, value of the line), sections that the file does not hold)."""
    sections = [name for name in cfg if name in run_config]
    a = pf.flatten({name: run_config[name] for name in sections})
    b = pf.flatten({name: cfg[name] for name in sections})
    differs = [(key, a.get(key, ABSENT), b.get(key, ABSENT)) for key in sorted(set(a) | set(b)) if a.get(key, ABSENT) != b.get(key, ABSENT)]
    return differs, [name for name in cfg if name not in run_config]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path)
    ap.add_argument("tag")
    ap.add_argument("--stage", help="stage of the line; required if more than one stage has the tag")
    args = ap.parse_args(argv)
    try:
        run_config = json.loads(args.run_config.read_text(encoding="utf-8"))
        stage, mode, line = line_of_tag(args.tag, args.stage)
        differs, missing = compare(run_config, config_of_line(mode, line))
        if "simulation" in missing or "verification_batching" in missing:
            raise ValueError("the file holds no run settings")
    except (OSError, ValueError, AttributeError) as exc:
        print(f"!! cannot compare: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"file   {args.run_config}")
    print(f"line   {args.tag} of stage {stage}")
    print(f"commit of the run in the file: {run_config.get('git_commit', 'not recorded')}")
    for name in missing:
        print(f"not compared: the file has no section {name}")
    for key, in_file, in_line in differs:
        reason = harmless(key, in_file, in_line)
        note = f"   ({reason})" if reason else ""
        print(f"DIFFERS {key}: file {in_file!r}, line {in_line!r}{note}")
    others = sum(harmless(*difference) is None for difference in differs)
    print(f"{len(differs)} field(s) differ, {others} of them can change a run" if differs else "all fields agree")
    return int(bool(differs))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(f"!! {exc.code}", file=sys.stderr)
            sys.exit(2)
        raise
