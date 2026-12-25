"""Write the list files scripts/s8/lists/s13_cnn_*.txt: CNN/DailyMail under the fan-out verifier.

s13_cnn_smoke: 9 runs in one job, 15 s warmup and 60 s window, for the run time and the batch times (fit_price.py): four settings with
    CNN/DailyMail, the same four with GSM8K, and the added controller at N = 64.
s13_cnn_fanout: N = 48 and 64, five seeds, one job per seed, five arms (kc.cnn_arms): the main controller, the same with the added
    parts, target-only decoding, and the target-rate controller at two targets. With kc.CNN_WINDOWED_FAIRNESS also windowed fairness.
    The order is that of balanced_lists.py.

Run this again after a change of CNN_MAIN_ARM, SWITCHES, ADDED_SWITCHES, CNN_LOWER_X or CNN_WINDOWED_FAIRNESS:
    bash scripts/s8/python_env_s8.sh scripts/s8/cnn_lists.py     # or any Python from 3.10 on
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balanced_lists  # noqa: E402
import s12_lists  # noqa: E402
import s8_common as kc  # noqa: E402

# A run is named by its load and the place of its arm in kc.cnn_arms.
# The first stage. True: with the prompts of GSM8K. The two runs of one setting are in different slots.
SMOKE_ORDER = (
    ((64, 0, False), (64, 2, False), (64, 3, True), (48, 0, True), (64, 1, False)),
    ((64, 3, False), (48, 0, False), (64, 0, True), (64, 2, True)),
)


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    """File name -> content."""
    reference = kc.read_reference(reference_file)
    out: dict[str, str] = {}
    (job, (seed,)), = kc.CNN_JOB_SEEDS[kc.CNN_SMOKE].items()
    for name, slot in zip("AB", SMOKE_ORDER, strict=True):
        arms = [(n, kc.on_gsm8k(kc.cnn_arms(n)[place]) if gsm8k else kc.cnn_arms(n)[place]) for n, place, gsm8k in slot]
        out[f"{kc.CNN_SMOKE}_{job}{name}.txt"] = "".join(
            s12_lists.format_line(reference, kc.CNN_SMOKE, n, arm, seed) + "\n" for n, arm in arms)
    return out | balanced_lists.stage_lists(reference, kc.CNN_EVAL, kc.Plan("fanout", kc.CNN_ARMS[kc.CNN_EVAL], kc.CNN_JOB_SEEDS[kc.CNN_EVAL]))


def main() -> None:
    lists = all_lists()
    for name, content in lists.items():
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(lists)} list files ({sum(len(content.splitlines()) for content in lists.values())} runs total).")


if __name__ == "__main__":
    main()
