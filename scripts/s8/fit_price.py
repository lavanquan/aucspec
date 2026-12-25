"""Fit the time of one position of a batch in the packed runs of s13_cnn_smoke. The value goes into CNN_FITTED_PRICE_MS.

  bash scripts/s8/python_env_s8.sh scripts/s8/fit_price.py results/s8/packages/s8_s13_cnn_smoke_all.tar.gz

It needs numpy and pandas. Away from the cluster, any Python from 3.10 on that has both can run it.

The fit, fixed before the runs: ordinary least squares over all batches of all runs of the stage, of the model

  batch time = c0 + cN * new questions + p * positions

* A batch counts if it starts and ends inside the measurement window of its run.
* batch time: verification_batch_service_ms, the time that the batch takes on the clock of the run.
* positions: verification_batch_token_cost, the drafted tokens of the batch plus one for each of its requests.
* new questions: the requests of the batch that are the first round of their question. The verifier reads their articles inside the
  timed call. Without this term, that time would go into the price, which the controller pays per position and not per article.

The price is p, rounded to two decimals like the 2.15 ms of GSM8K. There is no price if a run of the stage is missing, failed or has
a problem, if there are fewer than MIN_BATCHES batches, if they do not tell the three terms apart, or if p is not above 0.

Printed for comparison only: the fit without the term for new questions. Also printed: the wall time of each run, and an estimate for
the window of s13_cnn_fanout. No rate of any method is computed or printed.
"""

from __future__ import annotations

import argparse
import gzip
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

COLUMNS = ("client_id", "sample_id", "round_id", "verification_batch_id", "verification_batch_token_cost", "verification_batch_service_ms",
           "batch_start_ms", "verify_finish_ms", "experiment_warmup_end_ms", "experiment_measurement_end_ms", "wall_clock_time_ms")
MIN_BATCHES = 100
Batch = tuple[int, int, float]   # positions, new questions, ms


class NoPrice(ValueError):
    """The runs give no price."""


def _least_squares(columns: list[list[float]], times: list[float]) -> np.ndarray:
    a = np.array([[1.0] * len(times), *columns], dtype=float).T
    solution, _, rank, _ = np.linalg.lstsq(a, np.array(times, dtype=float), rcond=None)
    if rank < a.shape[1]:
        raise NoPrice(f"{len(times)} batches do not tell the terms of the fit apart")
    return solution


def fit(batches: list[Batch]) -> tuple[float, float, float]:
    """(c0, cN, p) in ms."""
    positions, new, times = zip(*batches, strict=True)
    fixed, price, question = map(float, _least_squares([list(positions), list(new)], list(times)))
    if not price > 0:
        raise NoPrice(f"the fitted time per position is {price:.3f} ms, not above 0")
    return fixed, question, price


def positions_only(batches: list[Batch]) -> tuple[float, float]:
    """(c0, p) of the fit without new questions."""
    positions, _, times = zip(*batches, strict=True)
    fixed, price = map(float, _least_squares([list(positions)], list(times)))
    return fixed, price


def quality(batches: list[Batch], solution: tuple[float, float, float]) -> tuple[float, float]:
    """(standard error of p, share of the variance of the batch time that the fit explains)."""
    positions, new, times = (np.array(column, dtype=float) for column in zip(*batches, strict=True))
    fixed, question, price = solution
    rest = float(((times - fixed - question * new - price * positions) ** 2).sum())
    a = np.array([np.ones(len(times)), new, positions]).T
    variance = rest / max(len(times) - 3, 1)
    total = float(((times - times.mean()) ** 2).sum())
    return float(np.sqrt(variance * np.linalg.inv(a.T @ a)[2, 2])), 1.0 - rest / total if total else 0.0


def batches_of(rounds: pd.DataFrame) -> list[Batch]:
    """The batches of one run inside its measurement window, in order."""
    first = rounds.groupby(["client_id", "sample_id"])["round_id"].transform("min")
    rounds = rounds.assign(new=rounds["round_id"] == first)
    inside = rounds[(rounds["batch_start_ms"] >= rounds["experiment_warmup_end_ms"])
                    & (rounds["verify_finish_ms"] <= rounds["experiment_measurement_end_ms"])]
    found = []
    for number, batch in inside.groupby("verification_batch_id", sort=True):
        costs, times = set(batch["verification_batch_token_cost"]), set(batch["verification_batch_service_ms"])
        if len(costs) != 1 or len(times) != 1:
            raise NoPrice(f"the rounds of batch {number} disagree on its positions or its time")
        found.append((int(costs.pop()), int(batch["new"].sum()), float(times.pop())))
    return found


def _keyvalues(content: bytes) -> dict[str, str]:
    return dict(line.split("=", 1) for line in content.decode("utf-8").splitlines() if "=" in line)


def read_package(path: Path) -> dict[str, tuple[list[Batch], float, float]]:
    """tag -> (batches, wall time of the run in s, wall time of its simulated part in s). Nothing is unpacked to the disk."""
    root = f"s8_{kc.CNN_SMOKE}_all"
    with tarfile.open(path) as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}

        def read(tag: str, name: str) -> bytes:
            member = members.get(f"{root}/{tag}/{name}")
            if member is None:
                raise NoPrice(f"{tag}: {name} is not in the package")
            return tar.extractfile(member).read()
        tags = {parts[1] for parts in (name.split("/") for name in members) if len(parts) == 3 and parts[2] == "sanity.txt"}
        wrong = tags ^ kc.STAGE_TAGS[kc.CNN_SMOKE]
        if wrong:
            raise NoPrice(f"not exactly the runs of {kc.CNN_SMOKE}: {', '.join(sorted(wrong))}")
        runs = {}
        for tag in sorted(tags):
            sanity = _keyvalues(read(tag, "sanity.txt"))
            for key, value in {"problems": "none", "exit": "0", "tree_clean": "yes"}.items():
                if sanity.get(key) != value:
                    raise NoPrice(f"{tag}: {key} is {sanity.get(key, 'missing')}, expected {value}")
            meta = _keyvalues(read(tag, "run.meta"))
            text = gzip.decompress(read(tag, "rounds_reduced.csv.gz"))
            rounds = pd.read_csv(io.BytesIO(text), usecols=list(COLUMNS), dtype={"sample_id": str})
            runs[tag] = (batches_of(rounds), float(meta["end_epoch"]) - float(meta["start_epoch"]),
                         float(rounds["wall_clock_time_ms"].max()) / 1000.0)
    return runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help=f"s8_{kc.CNN_SMOKE}_all.tar.gz")
    args = ap.parse_args(argv)
    try:
        runs = read_package(args.package)
        batches = [batch for found, _, _ in runs.values() for batch in found]
        if len(batches) < MIN_BATCHES:
            raise NoPrice(f"{len(batches)} batches, at least {MIN_BATCHES} are needed")
        solution = fit(batches)
        price = round(solution[2], 2)
        if not price > 0:
            raise NoPrice(f"the fitted time per position is {solution[2]:.3f} ms, 0 after rounding")
        error, explained = quality(batches, solution)
        plain = positions_only(batches)
    except (OSError, tarfile.TarError, ValueError, KeyError) as exc:
        print(f"!! no price: {exc}", file=sys.stderr)
        return 1
    print(f"{len(batches)} batches of {len(runs)} runs")
    print(f"batch time = {solution[0]:.1f} + {solution[1]:.1f} x new questions + {solution[2]:.3f} x positions   (ms)")
    print(f"standard error of the time per position: {error:.3f} ms; explained part of the variance: {explained:.2f}")
    print(f"for comparison, not used: {plain[0]:.1f} + {plain[1]:.3f} x positions")
    longer = sum(kc.WINDOW.values()) / sum(kc.SMOKE_WINDOW.values())
    print("wall time per run:")
    for tag, (_, wall, simulated) in runs.items():
        print(f"  {tag}: {wall / 60:.1f} min, about {(wall + (longer - 1) * simulated) / 60:.1f} min with the full window")
    print("the line for scripts/s8/s8_common.py:")
    print(f"CNN_FITTED_PRICE_MS: float | None = {price}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
