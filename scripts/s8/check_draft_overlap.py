"""Check the logs of the stage wisp_fanout_wait: did every run with wait_for_all_drafts: true wait for the drafts? No GPU.

  bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py FOLDER [FOLDER ...]

FOLDER is a run folder of the kit (results/s8/<stage>/runs/<tag>), a run folder of an unpacked package, or a folder that holds
run folders. A folder of the last kind must hold every run of the stage.

A run with the setting on fails if at least one batch of the whole run, warmup included, has one of these faults:

* before commits: its verify call started before every client of the earlier batches had committed its tokens. The wall clock
  has no entry for the start of the call. The latest possible start is used, the first member's end of round minus the
  measured length of the call, so a batch with this fault did start too early.
* drafting: it started while a commit or a draft of a client was not finished (verification_batch_clients_drafting).
* missed: a request had arrived in virtual time by the start of the batch and was not in the server queue. The requests with
  an arrival by the start and without an earlier batch are more than verification_batch_eligible.

The output has one line per run. With the setting on it says pass, or FAIL and for each check the number of batches with the
fault. With the setting off it says only that the files were read. It gives no other count and no time, because the rate of
the batches would follow from them; for the same reason an unexpected error is named by its type only.

A run cannot be checked if a file or a column is missing, if its files disagree, or if the setting in the run YAML or in
run_config.json is not the one in its tag (waiton, waitoff).

Exit codes: 0 every run was read, and every run with the setting on passes; 1 a run with the setting on fails; 2 a run is
absent or cannot be checked.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402
from package_runs import read_raw_rounds  # noqa: E402

STAGE = "wisp_fanout_wait"
OVERLAP_WORDS = (*kc.WAIT_WORDS, "sync")
ELIGIBLE, DRAFTING = "verification_batch_eligible", "verification_batch_clients_drafting"
NEEDED = ["verification_batch_id", "verification_batch_size", "verification_batch_measured_service_ms", "server_arrival_ms",
          "batch_start_ms", "wall_clock_time_ms", ELIGIBLE, DRAFTING]


class CannotCheck(Exception):
    """A run that cannot be checked. The message is printed, so it never holds a count or a value of the run."""


@dataclass(frozen=True)
class RunFiles:
    rounds: Path
    run_yaml: Path
    run_config: Path
    decisions: Path


def run_files(folder: Path) -> RunFiles:
    """The files of a run folder of a package or of the kit."""
    packed = folder / "rounds_reduced.csv.gz"
    if packed.is_file():
        return RunFiles(packed, folder / "run.yaml", folder / "run_config.json", folder / "wisp_decisions.csv.gz")
    raw = sorted((folder / "raw").glob("*.csv"))
    if not raw:
        raise CannotCheck("no rounds file")
    if len(raw) > 1:
        raise CannotCheck("more than one rounds file")
    artifacts = raw[0].parent / f"{raw[0].stem}_artifacts"
    return RunFiles(raw[0], raw[0].with_suffix(".yaml"), artifacts / "run_config.json", artifacts / "wisp_decisions.csv")


def batching_of(path: Path) -> dict:
    """The section verification_batching of a run YAML or of a run_config.json."""
    if not path.is_file():
        raise CannotCheck(f"no {path.suffix} file with the settings of the run")
    text = path.read_text(encoding="utf-8")
    content = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    batching = content.get("verification_batching") if isinstance(content, dict) else None
    if not isinstance(batching, dict):
        raise CannotCheck(f"no section verification_batching in the {path.suffix} file")
    return batching


def setting_of(tag: str, files: RunFiles) -> tuple[bool, bool]:
    """(wait_for_all_drafts, scheduler is wisp) of a run. The tag, the run YAML and run_config.json must give the same setting."""
    m = kc.TAG_RE.match(tag)
    words = [word for word in kc.tag_words(m) if word in OVERLAP_WORDS] if m else []
    if len(words) != 1:
        raise CannotCheck(f"the folder name is not a tag with one of the words {' and '.join(OVERLAP_WORDS)}")
    value = kc.VARIANTS[words[0]](None)["verification_batching.wait_for_all_drafts"]
    sections = [batching_of(path) for path in (files.run_yaml, files.run_config)]
    for path, batching in zip((files.run_yaml, files.run_config), sections, strict=True):
        if batching.get("wait_for_all_drafts") is not value:
            raise CannotCheck(f"wait_for_all_drafts in the {path.suffix} file is not the one of the tag")
    return value, sections[0].get("scheduler") == "wisp"


def faults_by_batch(rounds: pd.DataFrame, decisions: pd.DataFrame | None) -> pd.DataFrame:
    """One row per batch of the whole run, one column of booleans per check."""
    absent = [name for name in NEEDED if name not in rounds.columns]
    if absent:
        raise CannotCheck(f"no column {' and no column '.join(absent)} in the rounds file")
    if rounds.empty:
        raise CannotCheck("the rounds file is empty")
    values = rounds[NEEDED].apply(pd.to_numeric, errors="coerce")
    empty = [name for name in NEEDED if not np.isfinite(values[name]).all()]
    if empty:
        raise CannotCheck(f"a cell without a number in {' and '.join(empty)}")
    groups = values.groupby("verification_batch_id", sort=True)
    per_batch = ["verification_batch_size", "batch_start_ms", ELIGIBLE, DRAFTING]
    if (groups[per_batch].nunique() != 1).any().any():
        raise CannotCheck("the rounds of one batch have different values of the batch")
    table = groups[per_batch].first()
    if (groups.size() != table["verification_batch_size"]).any() or list(table.index) != list(range(len(table))):
        raise CannotCheck("the rounds file does not hold every request of every batch")
    if decisions is not None:
        by_batch = decisions.groupby("batch_id")["eligible"]
        if (by_batch.nunique() != 1).any() or not by_batch.first().reindex(table.index).eq(table[ELIGIBLE]).all():
            raise CannotCheck(f"{ELIGIBLE} differs from eligible in the decision log")
    latest_call = groups["wall_clock_time_ms"].min() - groups["verification_batch_measured_service_ms"].max()
    earlier_commits = groups["wall_clock_time_ms"].max().cummax().shift(1)
    arrivals, batch_of = values["server_arrival_ms"].to_numpy(), values["verification_batch_id"].to_numpy()
    arrived = np.array([np.count_nonzero((arrivals <= start) & (batch_of >= batch))
                        for batch, start in table["batch_start_ms"].items()])
    if (arrived < table[ELIGIBLE]).any():
        raise CannotCheck("more eligible requests than requests that had arrived")
    return pd.DataFrame({"before commits": earlier_commits > latest_call, "drafting": table[DRAFTING] > 0,
                         "missed": arrived > table[ELIGIBLE]})


def check_run(folder: Path) -> tuple[str, int]:
    """(line to print, exit code) of one run folder."""
    files = run_files(folder)
    waits, wisp = setting_of(folder.name, files)
    if wisp and not files.decisions.is_file():
        raise CannotCheck("no decision log")
    faults = faults_by_batch(read_raw_rounds(files.rounds), read_raw_rounds(files.decisions) if wisp else None)
    if not waits:
        return "setting off, files read", 0
    if not faults.any().any():
        return "setting on, pass", 0
    counts = ", ".join(f"{name} {int(faults[name].sum())}" for name in faults.columns)
    return f"setting on, FAIL, batches with a fault: {counts}", 1


def folders_to_check(folder: Path, stage: str = STAGE) -> tuple[list[Path], list[str]]:
    """(run folders, tags of the stage that are absent). A folder that is not a run folder must hold the whole stage."""
    if stage not in kc.STAGE_TAGS:
        raise CannotCheck(f"unknown stage {stage!r}")
    folder = folder.resolve()   # the name of the folder is the tag, also for a path such as "."
    if (folder / "raw").is_dir() or (folder / "rounds_reduced.csv.gz").is_file() or folder.name in kc.STAGE_TAGS[stage]:
        return [folder], []
    inside = sorted(path for path in folder.glob("*") if path.is_dir() and path.name not in ("logs", "jobs"))
    return inside, sorted(kc.STAGE_TAGS[stage] - {path.name for path in inside})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default=STAGE, help=f"stage tag table to check (default: {STAGE})")
    ap.add_argument("folders", nargs="+", type=Path)
    args = ap.parse_args(argv)
    code = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # a warning can quote the data
        for folder in args.folders:
            try:
                inside, absent = folders_to_check(folder, stage=args.stage)
            except CannotCheck as exc:
                print(f"{folder.name}: cannot be checked: {exc}")
                code = 2
                continue
            for path in inside:
                try:
                    line, found = check_run(path)
                except CannotCheck as exc:
                    line, found = f"cannot be checked: {exc}", 2
                except Exception as exc:  # noqa: BLE001 - the message can quote the data, for example a line number of the file
                    line, found = f"cannot be checked: {type(exc).__name__}", 2
                print(f"{path.name}: {line}")
                code = max(code, found)
            for tag in absent:
                print(f"{tag}: absent")
                code = 2
    return code


if __name__ == "__main__":
    sys.exit(main())
