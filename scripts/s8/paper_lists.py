"""Write the list files of the stages in PAPER_STAGES.

Every setting of these runs is in one of two places:

* reference/arm_lines_paper_rows.txt: the arguments of each arm, one line per verifier and arm;
* s8_common.py: x by N, the prompt layout, the tail, and the constants of scheduler wisp.

To change a setting, edit it there and write the lists again:

  python3 scripts/s8/paper_lists.py            # writes scripts/s8/lists/wisp_*.txt
  python3 scripts/s8/paper_lists.py --check    # changes nothing; exit 1 if a list is not up to date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

STOP, NO_STOP = "wisp_stop", "wisp_nostop"
LIFT, STATIC, FCFS = "lift", "static_depth4", "fcfs_depth4"
# (arm, seed) in slot A and slot B. Runs of one row are side by side, and the arms change sides from seed to seed.
FIVE_ARMS = ([(STOP, 1), (FCFS, 1), (STATIC, 1), (LIFT, 2), (NO_STOP, 2), (STOP, 3), (FCFS, 3), (STATIC, 3)],
             [(LIFT, 1), (NO_STOP, 1), (STOP, 2), (FCFS, 2), (STATIC, 2), (LIFT, 3), (NO_STOP, 3)])
TWO_ARMS = ([(STOP, 1), (NO_STOP, 2), (STOP, 3)], [(NO_STOP, 1), (STOP, 2), (NO_STOP, 3)])
# (stage, job): verifier, loads as (N, budget) in order, slots
JOBS = {
    ("wisp_fanout_high_load", 1): ("fanout", [(64, 100)], FIVE_ARMS),
    ("wisp_fanout_high_load", 2): ("fanout", [(48, 100)], FIVE_ARMS),
    ("wisp_native_n128", 1): ("native", [(128, 100)], FIVE_ARMS),
    ("wisp_fanout_grid", 1): ("fanout", [(56, 100), (32, 100), (16, 100), (8, 100), (2, 100)], TWO_ARMS),
    ("wisp_fanout_grid", 2): ("fanout", [(40, 100), (24, 100), (12, 100), (4, 100), (1, 100)], TWO_ARMS),
    ("wisp_native_rest", 1): ("native", [(64, 100), (16, 100)], TWO_ARMS),
    ("wisp_native_budget", 1): ("native", [(128, 400), (128, 200)], TWO_ARMS),
}


def list_line(reference: dict[str, list[str]], mode: str, arm: str, n: int, budget: int, seed: int) -> str:
    """One run: the arm line of the reference file, the added keys, the layout, tag, cell and seed."""
    words, = reference[kc.paper_reference_key(mode, arm, budget)]
    if arm in (STOP, NO_STOP):
        times = ",".join(str(t) for t in kc.WISP_BATCH_TIME_MS[mode])
        words += (f" --set verification_batching.wisp_batch_time_ms=[{times}]"
                  f" --set verification_batching.wisp_stop={'true' if arm == STOP else 'false'}")
    for key, value in kc.paper_layout_for_n(n).items():
        words += f" --set simulation.{key}={value}"
    words += " --set simulation.require_full_catalog=true"
    tag = f"{mode}_{arm}_n{n}"
    if mode == "native":
        words += f" --set models.target_native_tail={kc.PAPER_TAIL}"
        tag += f"_tail{kc.PAPER_TAIL}"
    if budget != kc.PAPER_BUDGET:
        tag += f"_g{budget}"
    return f"{words} --tag {tag}_s{seed} --cells {kc.PAPER_X[mode][n]}:{n} --seeds {seed}"


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    """File name -> content of every list."""
    reference = kc.read_reference(reference_file)
    return {f"{stage}_{job}{slot}.txt": "".join(list_line(reference, mode, arm, n, budget, seed) + "\n"
                                               for n, budget in loads for arm, seed in order)
            for (stage, job), (mode, loads, slots) in JOBS.items() for slot, order in zip("AB", slots)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the list files, change nothing")
    ap.add_argument("--lists-dir", type=Path, default=kc.LISTS_DIR)
    ap.add_argument("--reference-file", type=Path, default=kc.PAPER_REFERENCE_FILE)
    args = ap.parse_args(argv)
    stale = []
    for name, text in all_lists(args.reference_file).items():
        path = args.lists_dir / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            stale.append(name)
            if not args.check:
                path.write_text(text, encoding="utf-8")
    for name in stale:
        print(f"{name} {'is not up to date' if args.check else 'written'}")
    if not stale:
        print("all lists are up to date")
    return int(args.check and bool(stale))


if __name__ == "__main__":
    sys.exit(main())
