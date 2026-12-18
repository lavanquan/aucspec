"""Write the list files of the stages in PAPER_STAGES.

Every setting of these runs is in one of two places:

* reference/arm_lines_paper_rows.txt: the arguments of each arm, one line per verifier and arm;
* s8_common.py: x by N, the second target rates of the wisp arms and of lift (also those of lift in one stage only), the
  prompt layout, the tail, and the constants of scheduler wisp.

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
STOP_X, NO_STOP_X, LIFT_X = STOP + " x", NO_STOP + " x", LIFT + " x"    # the arm at its second target rate
# (arm, seed) in slot A and slot B. Runs of one row are side by side, and the arms change sides from seed to seed.
FIRST_HALF, SECOND_HALF = (STOP, FCFS, STATIC, STOP_X), (LIFT, NO_STOP, NO_STOP_X, LIFT_X)
ALL_ARMS = ([*((arm, 1) for arm in FIRST_HALF), *((arm, 2) for arm in SECOND_HALF), *((arm, 3) for arm in FIRST_HALF)],
            [*((arm, 1) for arm in SECOND_HALF), *((arm, 2) for arm in FIRST_HALF), *((arm, 3) for arm in SECOND_HALF)])
TWO_ARMS = ([(STOP, 1), (NO_STOP, 2), (STOP, 3)], [(NO_STOP, 1), (STOP, 2), (NO_STOP, 3)])
# lift at its first and at its second target rate, and the arm with the stop at its second. The three runs of a seed are
# spread over both slots, and the slots change sides from load to load (slot_orders), so that each slot of a job holds
# the same number of runs of each arm.
LIFT_TARGETS = ([(LIFT, 1), (STOP_X, 1), (LIFT_X, 2), (LIFT, 3), (STOP_X, 3)], [(LIFT_X, 1), (LIFT, 2), (STOP_X, 2), (LIFT_X, 3)])
# The same three arms, each with the setting wait_for_all_drafts on and off: a word of VARIANTS in front of the arm. The two
# runs of an arm and seed are side by side, each slot has the setting on in every second run, each arm has it on in both
# slots, and the mean place of an arm in the list is 4.7, 5 or 5.3 of 9. The slots change sides from job to job.
_PAIRS = [(LIFT, 1), (LIFT_X, 1), (STOP_X, 1), (LIFT_X, 2), (STOP_X, 2), (LIFT, 2), (LIFT, 3), (STOP_X, 3), (LIFT_X, 3)]
WAIT_PAIRS = tuple([(f"{kc.WAIT_WORDS[(i + side) % 2]}:{arm}", seed) for i, (arm, seed) in enumerate(_PAIRS)] for side in (0, 1))
LIFT_TOO = [("fanout", n) for n in (56, 40, 32, 24)]    # loads of TWO_ARMS where LIFT runs as well
# (stage, job): verifier, loads N in order, slots
JOBS = {
    ("wisp_fanout_high_load", 1): ("fanout", [64], ALL_ARMS),
    ("wisp_fanout_high_load", 2): ("fanout", [48], ALL_ARMS),
    ("wisp_native_n128", 1): ("native", [128], ALL_ARMS),
    ("wisp_fanout_grid", 1): ("fanout", [56, 32, 16, 8, 2], TWO_ARMS),
    ("wisp_fanout_grid", 2): ("fanout", [40, 24, 12, 4, 1], TWO_ARMS),
    ("wisp_native_rest", 1): ("native", [64, 16], TWO_ARMS),
    ("wisp_fanout_mid_load", 1): ("fanout", [56, 32], LIFT_TARGETS),
    ("wisp_fanout_mid_load", 2): ("fanout", [40, 24], LIFT_TARGETS),
    ("wisp_fanout_wait", 1): ("fanout", [56], WAIT_PAIRS),
    ("wisp_fanout_wait", 2): ("fanout", [64], WAIT_PAIRS[::-1]),
}


def slot_orders(slots: tuple[list[tuple[str, int]], list[tuple[str, int]]], index: int) -> tuple[list[tuple[str, int]], ...]:
    """The orders of slots A and B at the load with this index in its job. Only the slots of LIFT_TARGETS change sides."""
    return slots[::-1] if slots is LIFT_TARGETS and index % 2 else slots


def runs_of_slot(stage: str, mode: str, n: int, order: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """The runs of one slot at one load. With all arms, a run at a second target rate is left out where its arm has none.
    Loads with two arms also get the second target rates of their arms, each such run in the other slot than the same arm
    and seed at its first target rate, and LIFT in the slot of the arm with the stop."""
    if order not in TWO_ARMS:
        return [(arm, seed) for arm, seed in order
                if " " not in arm or kc.second_x(mode, n, arm.split()[0].rpartition(":")[2], stage) is not None]
    second = kc.WISP_SECOND_X.get((mode, n), {})
    runs = []
    for arm, seed in order:
        other = NO_STOP if arm == STOP else STOP
        runs += [(arm, seed)] + ([(other + " x", seed)] if other in second else [])
        runs += [(LIFT, seed)] if arm == STOP and (mode, n) in LIFT_TOO else []
    return runs


def list_line(reference: dict[str, list[str]], stage: str, mode: str, arm: str, n: int, seed: int) -> str:
    """One run: the arm line of the reference file, the added keys, the layout, tag, cell and seed. An arm can have a word
    of kc.WAIT_WORDS in front of it, which adds its setting to the line and the word to the tag."""
    word, _, arm = arm.rpartition(":")
    arm, _, second = arm.partition(" ")
    x = kc.second_x(mode, n, arm, stage) if second else kc.paper_x(mode, n, arm)
    words, = reference[kc.paper_reference_key(mode, arm)]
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
    if word:
        for key, value in kc.VARIANTS[word](None).items():
            words += f" --set {key}={str(value).lower()}"
        tag += f"_{word}"
    if second:
        tag += f"_x{x:g}"
    return f"{words} --tag {tag}_s{seed} --cells {x}:{n} --seeds {seed}"


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    """File name -> content of every list."""
    reference = kc.read_reference(reference_file)
    return {f"{stage}_{job}{slot}.txt": "".join(list_line(reference, stage, mode, arm, n, seed) + "\n"
                                               for index, n in enumerate(loads)
                                               for arm, seed in runs_of_slot(stage, mode, n, slot_orders(slots, index)[side]))
            for (stage, job), (mode, loads, slots) in JOBS.items() for side, slot in enumerate("AB")}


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
