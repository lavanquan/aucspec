"""Did a batch start while earlier drafts were not finished, and did it miss requests that had arrived? No GPU.

  bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py FOLDER [FOLDER ...]

FOLDER is a run folder of the kit (results/s8/<stage>/runs/<tag>), a run folder of an unpacked package, or a folder that
holds such folders. For every run, over the whole run and over the batches that start in the measurement window:

* before commits: batches whose verify call started before every client of the earlier batches had committed its tokens. The
  wall clock has no entry for the start of the call. The latest possible start is used, the first member's end of round minus
  the measured length of the call, so a batch that is counted did start too early.
* drafting: batches that started while a commit or a draft of a client was not finished (verification_batch_clients_drafting).
* missed: requests that had arrived in virtual time by the start of the batch and were not in the server queue, with the
  number of batches that missed one. It is the number of requests with an arrival by the start and without an earlier batch,
  minus verification_batch_eligible.

A run without one of the two columns is incomplete: the line says "not recorded". For a run with the wisp scheduler, missed is
then counted from the column eligible of wisp_decisions.csv, and the line says so; the run stays incomplete.

Exit codes: 0 every run is complete; 1 a run with wait_for_all_drafts: true has a batch that is counted above; 2 a run is
incomplete or cannot be read, or its files disagree.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_runs import read_raw_rounds  # noqa: E402

ELIGIBLE, DRAFTING = "verification_batch_eligible", "verification_batch_clients_drafting"
NEEDED = ["verification_batch_id", "verification_batch_size", "verification_batch_measured_service_ms", "server_arrival_ms",
          "batch_start_ms", "wall_clock_time_ms", "experiment_warmup_end_ms", "experiment_measurement_end_ms"]


@dataclass(frozen=True)
class RunFiles:
    folder: Path
    rounds: Path
    config: Path
    decisions: Path


def run_files(folder: Path) -> RunFiles | None:
    """The files of a run folder of a package or of the kit, or None if it is not one. ValueError if it has several runs."""
    packed = folder / "rounds_reduced.csv.gz"
    if packed.is_file():
        return RunFiles(folder, packed, folder / "run.yaml", folder / "wisp_decisions.csv.gz")
    raw = sorted((folder / "raw").glob("*.csv"))
    if len(raw) > 1:
        raise ValueError(f"{len(raw)} rounds files in {folder / 'raw'}")
    if not raw:
        return None
    return RunFiles(folder, raw[0], raw[0].with_suffix(".yaml"), raw[0].parent / f"{raw[0].stem}_artifacts" / "wisp_decisions.csv")


def batch_table(rounds: pd.DataFrame, decisions: pd.DataFrame | None) -> pd.DataFrame:
    """One row per batch: start, in_window, before_commits (0 or 1), drafting (clients, or NaN), eligible (requests, or NaN),
    missed (requests, or NaN) and missed_from (name of the source of eligible)."""
    absent = [name for name in NEEDED if name not in rounds.columns]
    if absent:
        raise ValueError(f"columns missing: {', '.join(absent)}")
    if rounds.empty or rounds[NEEDED].isna().any().any():
        raise ValueError("no round, or an empty cell in a column that is needed")
    groups = rounds.groupby("verification_batch_id", sort=True)
    per_batch = ["verification_batch_size", "batch_start_ms", *(c for c in (ELIGIBLE, DRAFTING) if c in rounds.columns)]
    if (groups[per_batch].nunique(dropna=False) != 1).any().any():
        raise ValueError("the rounds of one batch have different values of the batch")
    table = groups[per_batch].first()
    if (groups.size() != table["verification_batch_size"]).any() or list(table.index) != list(range(len(table))):
        raise ValueError("the rounds file does not hold every request of every batch")
    out = pd.DataFrame({"start": table["batch_start_ms"].astype(float)})
    first = rounds.iloc[0]
    out["in_window"] = out["start"].between(first["experiment_warmup_end_ms"], first["experiment_measurement_end_ms"], inclusive="left")
    latest_call = groups["wall_clock_time_ms"].min() - groups["verification_batch_measured_service_ms"].max()
    earlier_commits = groups["wall_clock_time_ms"].max().cummax().shift(1)
    out["before_commits"] = (earlier_commits > latest_call).astype(int)
    for name, column in (("drafting", DRAFTING), ("eligible", ELIGIBLE)):
        out[name] = pd.to_numeric(table[column]) if column in table.columns else np.nan
        if column in table.columns and out[name].isna().any():
            raise ValueError(f"{column} is empty in some batches")
    logged = None
    if decisions is not None:
        by_batch = decisions.groupby("batch_id")["eligible"]
        logged = by_batch.first().reindex(out.index)
        if logged.isna().any() or (by_batch.nunique() != 1).any():
            raise ValueError("the decision log does not hold one number of eligible requests for every batch")
    if ELIGIBLE in table.columns:
        out["missed_from"] = ELIGIBLE
        if logged is not None and (logged != out["eligible"]).any():
            raise ValueError(f"{ELIGIBLE} differs from eligible in the decision log")
    elif logged is not None:
        out["eligible"], out["missed_from"] = logged, "wisp_decisions.csv"
    else:
        out["missed_from"] = ""
    arrivals, batch_of = rounds["server_arrival_ms"].to_numpy(float), rounds["verification_batch_id"].to_numpy()
    arrived = [int(np.count_nonzero((arrivals <= start) & (batch_of >= batch))) for batch, start in out["start"].items()]
    out["missed"] = np.array(arrived) - out["eligible"]
    if (out["missed"] < 0).any():
        raise ValueError("more eligible requests than requests that had arrived")
    return out


def check_run(files: RunFiles) -> tuple[list[str], int]:
    """(lines to print, exit code) of one run."""
    if not files.config.is_file():
        raise ValueError(f"{files.config} is missing")
    batching = (yaml.safe_load(files.config.read_text(encoding="utf-8")) or {}).get("verification_batching") or {}
    waits = batching.get("wait_for_all_drafts", "not set")
    wisp = batching.get("scheduler") == "wisp"
    if wisp and not files.decisions.is_file():
        raise ValueError(f"{files.decisions} is missing")
    table = batch_table(read_raw_rounds(files.rounds), read_raw_rounds(files.decisions) if wisp else None)
    lines, code = [f"{files.folder.name}  wait_for_all_drafts={waits}"], 0
    source = table["missed_from"].iloc[0]
    for name, part in (("whole run", table), ("window", table[table["in_window"]])):
        drafting = "not recorded" if part["drafting"].isna().any() else f"{int((part['drafting'] > 0).sum())}"
        missed = (f"{int(part['missed'].sum())} requests in {int((part['missed'] > 0).sum())} batches" if source else "not recorded")
        note = f" (from {source})" if source and source != ELIGIBLE else ""
        lines.append(f"  {name}: batches {len(part)}, before commits {int(part['before_commits'].sum())}, "
                     f"drafting {drafting}, missed {missed}{note}")
    if waits is True and ((table["before_commits"] > 0) | (table["drafting"] > 0) | (table["missed"] > 0)).any():
        lines.append("  !! wait_for_all_drafts is true, and a batch is counted above")
        code = 1
    unrecorded = [c for c, name in ((ELIGIBLE, "eligible"), (DRAFTING, "drafting"))
                  if table[name].isna().any() or (name == "eligible" and source != ELIGIBLE)]
    if unrecorded:
        lines.append(f"  !! incomplete: no column {' and no column '.join(unrecorded)} in the rounds file")
        code = 2
    return lines, code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    args = ap.parse_args(argv)
    code = 0
    for folder in args.folders:
        # every folder of a run counts, also one whose run left no rounds file
        inside = [] if (folder / "raw").is_dir() or (folder / "rounds_reduced.csv.gz").is_file() else sorted(
            p for p in folder.glob("*") if p.is_dir() and p.name not in ("logs", "jobs"))
        for path in inside or [folder]:
            try:
                files = run_files(path)
                if files is None:
                    raise ValueError("no rounds file")
                lines, found = check_run(files)
            except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
                lines, found = [f"{path.name}  !! cannot be checked: {exc}"], 2
            print("\n".join(lines))
            code = max(code, found)
    return code


if __name__ == "__main__":
    sys.exit(main())
