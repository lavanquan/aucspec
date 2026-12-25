"""Write the list files scripts/s8/lists/s14_*.txt: two stages of 25 runs in three jobs, one stage per load.

s14_native128, s14_native64: native verifier, five seeds (two, two and one per job), five arms, all with the depth set 0 to 8:
    the lag rule with a surplus cap of 20, WISP-S, fixed depth 8, windowed fairness, and depth 8 in arrival order.

Run:
    python3 scripts/s8/s14_lists.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s12_lists  # noqa: E402
import s8_common as kc  # noqa: E402

# One entry per seed: slot A and slot B in order. A run is named by the place of its arm in s8_common.s14_arms.
#
# With two seeds in a job, each slot runs three arms of one seed and the other two arms of the other seed: every arm is once in each
# slot, each slot has the shorter WISP run once, and the same arm never starts in both slots together. In jobs 1 and 2 together
# the places of every arm in the order add up to 12.
SEED_ORDER = (
    ((0, 1, 3), (2, 4)), ((2, 4), (0, 1, 3)),   # job 1
    ((3, 1, 0), (4, 2)), ((4, 2), (3, 1, 0)),   # job 2
    ((2, 0, 1), (4, 3)),                        # job 3
)
ORDER = {stage: tuple(tuple(tuple((n, k) for k in slot) for slot in slots) for slots in SEED_ORDER)
         for stage in kc.S14_STAGES for n in kc.S12_ARMS[stage]}


def all_lists() -> dict[str, str]:
    """File name -> content."""
    return s12_lists.all_lists(orders=ORDER)


def main() -> None:
    lists = all_lists()
    for name, content in lists.items():
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(lists)} list files ({sum(len(content.splitlines()) for content in lists.values())} runs total).")


if __name__ == "__main__":
    main()
