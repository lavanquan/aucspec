"""A check of the batch times in the packed runs of s13_cnn_smoke: the time of a batch and of one position on CNN/DailyMail beside GSM8K.

  bash scripts/s8/python_env_s8.sh scripts/s8/fit_price.py results/s8/packages/s8_s13_cnn_smoke_all.tar.gz

It only prints: no arm, no setting and no list depends on it. It needs numpy and pandas. Away from the cluster, any Python from 3.10 on
that has both can run it.

One fit per dataset, over the runs of kc.CNN_TIMED_RUNS, which are the same four settings for both. The value depends on the arms in the
fit, so a fitted time is to be compared with the one of the other dataset here, and not with a time from other runs. The added
controller is not in a fit. The fit, fixed before the runs: ordinary least squares over all batches of the four runs, of the model

  batch time = c0 + cN * new questions + p * positions

* A batch counts if it starts and ends inside the measurement window of its run.
* batch time: verification_batch_service_ms, the time that the batch takes on the clock of the run.
* positions: verification_batch_token_cost, the drafted tokens of the batch plus one for each of its requests.
* new questions: the requests of the batch that are the first round of their question. The verifier reads their prompts inside the
  timed call. Without this term, that time would go into p.

There is no fit if a run is missing, failed or has a problem, if there are fewer than MIN_BATCHES batches, if they do not tell the three
terms apart, or if p is not above 0. The other dataset is then printed all the same, and the exit code is 1.

Every fitted value comes with its ordinary standard error, and the difference of the two fixed parts with the root of the sum of the two
squares. In earlier runs on GSM8K with four settings, the error of the fixed part was about as large as its spread between seeds and
halves of a run (8 against 9 ms, and 6 against 5 ms). It says nothing about a fit over other settings.

Also printed: the same fit without the term for new questions, the wall time of each run, and an estimate for the window of
s13_cnn_fanout. No rate of any method is computed or printed.
"""

from __future__ import annotations

import argparse
import gzip
import io
import math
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
# Dataset -> the four runs of its fit
FITS = {name: {kc.s12_tag(kc.CNN_SMOKE, n, change(kc.cnn_arms(n)[k]), seed) for n, k in kc.CNN_TIMED_RUNS
               for seeds in kc.CNN_JOB_SEEDS[kc.CNN_SMOKE].values() for seed in seeds}
        for name, change in (("cnn_dailymail", lambda arm: arm), ("gsm8k", kc.on_gsm8k))}


class NoFit(ValueError):
    """The runs give no fit."""


def _least_squares(columns: list[list[float]], times: list[float]) -> np.ndarray:
    a = np.array([[1.0] * len(times), *columns], dtype=float).T
    solution, _, rank, _ = np.linalg.lstsq(a, np.array(times, dtype=float), rcond=None)
    if rank < a.shape[1]:
        raise NoFit(f"{len(times)} batches do not tell the terms of the fit apart")
    return solution


def fit(batches: list[Batch]) -> tuple[float, float, float]:
    """(c0, cN, p) in ms."""
    positions, new, times = zip(*batches, strict=True)
    fixed, price, question = map(float, _least_squares([list(positions), list(new)], list(times)))
    if not price > 0:
        raise NoFit(f"the fitted time per position is {price:.3f} ms, not above 0")
    return fixed, question, price


def positions_only(batches: list[Batch]) -> tuple[float, float]:
    """(c0, p) of the fit without new questions."""
    positions, _, times = zip(*batches, strict=True)
    fixed, price = map(float, _least_squares([list(positions)], list(times)))
    return fixed, price


def quality(batches: list[Batch], solution: tuple[float, float, float]) -> tuple[tuple[float, float, float], float]:
    """((standard errors of c0, cN and p in ms), share of the variance of the batch time that the fit explains)."""
    positions, new, times = (np.array(column, dtype=float) for column in zip(*batches, strict=True))
    fixed, question, price = solution
    rest = float(((times - fixed - question * new - price * positions) ** 2).sum())
    a = np.array([np.ones(len(times)), new, positions]).T
    variance = rest / max(len(times) - 3, 1)
    total = float(((times - times.mean()) ** 2).sum())
    fixed_error, question_error, price_error = map(float, np.sqrt(variance * np.diag(np.linalg.inv(a.T @ a))))
    return (fixed_error, question_error, price_error), 1.0 - rest / total if total else 0.0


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
            raise NoFit(f"the rounds of batch {number} disagree on its positions or its time")
        found.append((int(costs.pop()), int(batch["new"].sum()), float(times.pop())))
    return found


def _keyvalues(content: bytes) -> dict[str, str]:
    return dict(line.split("=", 1) for line in content.decode("utf-8").splitlines() if "=" in line)


def read_package(path: Path) -> dict[str, tuple[list[Batch], float, float] | NoFit]:
    """tag -> (batches, wall time of the run in s, wall time of its simulated part in s), or what is wrong with the run. Nothing is
    unpacked to the disk."""
    root = f"s8_{kc.CNN_SMOKE}_all"
    with tarfile.open(path) as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        tags = {parts[1] for parts in (name.split("/") for name in members) if len(parts) == 3 and parts[2] == "sanity.txt"}
        unknown = tags - kc.STAGE_TAGS[kc.CNN_SMOKE]
        if unknown:
            raise NoFit(f"not runs of {kc.CNN_SMOKE}: {', '.join(sorted(unknown))}")

        def read(tag: str, name: str) -> bytes:
            member = members.get(f"{root}/{tag}/{name}")
            if member is None:
                raise NoFit(f"{tag}: {name} is not in the package")
            return tar.extractfile(member).read()

        def run(tag: str) -> tuple[list[Batch], float, float]:
            if tag not in tags:
                raise NoFit(f"{tag} is not in the package")
            sanity = _keyvalues(read(tag, "sanity.txt"))
            for key, value in {"problems": "none", "exit": "0", "tree_clean": "yes"}.items():
                if sanity.get(key) != value:
                    raise NoFit(f"{tag}: {key} is {sanity.get(key, 'missing')}, expected {value}")
            meta = _keyvalues(read(tag, "run.meta"))
            rounds = pd.read_csv(io.BytesIO(gzip.decompress(read(tag, "rounds_reduced.csv.gz"))), usecols=list(COLUMNS),
                                 dtype={"sample_id": str})
            return (batches_of(rounds), float(meta["end_epoch"]) - float(meta["start_epoch"]),
                    float(rounds["wall_clock_time_ms"].max()) / 1000.0)
        runs: dict[str, tuple[list[Batch], float, float] | NoFit] = {}
        for tag in sorted(kc.STAGE_TAGS[kc.CNN_SMOKE]):
            try:
                runs[tag] = run(tag)
            except NoFit as exc:
                runs[tag] = exc
            except (OSError, ValueError, KeyError) as exc:   # a file that cannot be read stops the fit of its own dataset only
                runs[tag] = NoFit(f"{tag}: {type(exc).__name__}: {exc}")
    return runs


def report(name: str, runs: dict) -> tuple[tuple[float, float, float], float]:
    """Prints the fit of one dataset and returns it with the standard error of its fixed part."""
    batches: list[Batch] = []
    for tag in sorted(FITS[name]):
        if isinstance(runs[tag], NoFit):
            raise runs[tag]
        batches += runs[tag][0]
    if len(batches) < MIN_BATCHES:
        raise NoFit(f"{len(batches)} batches, at least {MIN_BATCHES} are needed")
    solution = fit(batches)
    errors, explained = quality(batches, solution)
    plain = positions_only(batches)
    print(f"{name}: {len(batches)} batches of {len(FITS[name])} runs")
    print(f"  batch time = {solution[0]:.1f} + {solution[1]:.1f} x new questions + {solution[2]:.3f} x positions   (ms)")
    print(f"  standard errors: {errors[0]:.1f}, {errors[1]:.1f} and {errors[2]:.3f} ms; explained part of the variance: {explained:.2f}")
    print(f"  without the term for new questions: {plain[0]:.1f} + {plain[1]:.3f} x positions")
    return solution, errors[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help=f"s8_{kc.CNN_SMOKE}_all.tar.gz")
    args = ap.parse_args(argv)
    try:
        runs = read_package(args.package)
    except (OSError, tarfile.TarError, ValueError) as exc:
        print(f"!! no fit: {exc}", file=sys.stderr)
        return 1
    found = {}
    for name in FITS:
        try:
            found[name] = report(name, runs)
        except NoFit as exc:
            print(f"!! {name}: no fit: {exc}", file=sys.stderr)
    if len(found) == len(FITS):
        (cnn, cnn_error), (gsm8k, gsm8k_error) = found["cnn_dailymail"], found["gsm8k"]
        print("cnn_dailymail against gsm8k:")
        print(f"  fixed part of a batch: {cnn[0]:.1f} against {gsm8k[0]:.1f} ms, difference {cnn[0] - gsm8k[0]:+.1f} ms "
              f"with a standard error of {math.hypot(cnn_error, gsm8k_error):.1f} ms")
        print(f"  time per position: {cnn[2]:.3f} against {gsm8k[2]:.3f} ms, ratio {cnn[2] / gsm8k[2]:.2f}")
    longer = sum(kc.WINDOW.values()) / sum(kc.SMOKE_WINDOW.values())
    print("wall time per run:")
    for tag, run in runs.items():
        if isinstance(run, NoFit):
            print(f"  {run}")
        else:
            print(f"  {tag}: {run[1] / 60:.1f} min, about {(run[1] + (longer - 1) * run[2]) / 60:.1f} min with the full window")
    return 0 if len(found) == len(FITS) else 1


if __name__ == "__main__":
    sys.exit(main())
