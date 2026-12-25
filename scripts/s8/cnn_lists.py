"""Write the list files scripts/s8/lists/s13_cnn_*.txt: CNN/DailyMail under the fan-out verifier.

s13_cnn_smoke: 4 runs in one job, 15 s warmup and 60 s window, for the run time and for the price per position (fit_price.py).
s13_cnn_fanout: N = 48 and 64, five seeds, one job per seed, four arms (kc.CNN_ARMS): the main controller, the same with the fitted
    price, target-only decoding, and the target-rate controller. With kc.CNN_WINDOWED_FAIRNESS also windowed fairness, with
    kc.CNN_SKIP_FITTED_PRICE without the arm with the fitted price.

While kc.CNN_FITTED_PRICE_MS is None, the lines with the fitted price hold the word unset, and preflight refuses the stage.
Run this again after a change of CNN_FITTED_PRICE_MS, CNN_SKIP_FITTED_PRICE, CNN_MAIN_ARM or
CNN_WINDOWED_FAIRNESS:
    bash scripts/s8/python_env_s8.sh scripts/s8/cnn_lists.py     # or any Python from 3.10 on
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s12_lists  # noqa: E402
import s8_common as kc  # noqa: E402

# A run is named by its load and the place of its arm in kc.cnn_arms. The arms that are switched off are left out at the end.
SMOKE_ORDER = (((64, 0), (64, 2)), ((64, 3), (48, 0)))
# The arms at the four places of slot A, one row per seed; the load in slot A is 64, 48, 64, 48. Slot B holds the same arms two places
# later, at the other load. So each slot has every arm once and each load twice, and no arm starts in both slots together. Over the
# five seeds, each arm at each load is two or three times in each slot and at least once at each place, and each two arms start
# together at least once. Without the arm with the fitted price still no arm starts in both slots together.
EVAL_ARM_ORDER = ((3, 2, 1, 0), (1, 0, 2, 3), (0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 0, 1))


def eval_order(k: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Slots A and B of the job of seed number k."""
    arms = EVAL_ARM_ORDER[k]
    a = list(zip((64, 48, 64, 48), arms, strict=True))
    b = list(zip((48, 64, 48, 64), arms[2:] + arms[:2], strict=True))
    # windowed fairness at the end; the loads change their slots from seed to seed
    return [*a, ((64, 48)[k % 2], 4)], [*b, ((48, 64)[k % 2], 4)]


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    """File name -> content."""
    reference = kc.read_reference(reference_file)
    out: dict[str, str] = {}
    for stage, jobs in kc.CNN_JOB_SEEDS.items():
        for k, (job, (seed,)) in enumerate(jobs.items()):
            for slot, runs in zip("AB", SMOKE_ORDER if stage == kc.CNN_SMOKE else eval_order(k), strict=True):
                arms = [(n, kc.cnn_arms(n)[place]) for n, place in runs]
                out[f"{stage}_{job}{slot}.txt"] = "".join(
                    s12_lists.format_line(reference, stage, n, arm, seed) + "\n" for n, arm in arms if arm in kc.CNN_ARMS[stage][n])
    return out


def main() -> None:
    lists = all_lists()
    for name, content in lists.items():
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(lists)} list files ({sum(len(content.splitlines()) for content in lists.values())} runs total).")


if __name__ == "__main__":
    main()
