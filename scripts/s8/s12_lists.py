"""Write the list files scripts/s8/lists/s12_*.txt: 54 runs in five jobs.

s12_limits_native64: native verifier, N = 64, three seeds, one job per seed, eight arms: the lag rule with a surplus cap of 20
    at a request limit of 32, 12 and 10, and at the depth set 0 to 8 with a limit of 32 and 6; WISP-S at both depth sets;
    fixed depth 8.
s12_depths_fanout: fan-out verifier, N = 40 and 64, five seeds, three of them in job 1 and two in job 2, three arms: the lag
    rule with a surplus cap of 20, fixed depth 2 and fixed depth 3.

Run:
    python3 scripts/s8/s12_lists.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

# One entry per seed: slot A and slot B in order. A run is named by its load and the place of its arm in kc.S12_ARMS.
#
# Limits: the arms 0 to 3 have the depth set 0 to 4, the arms 4 to 7 have 0 to 8 and take longer. Each slot has two of each kind,
# and one of each kind starts at a time. Every arm has three different places in the order and is in both slots, and no two arms
# start together twice.
LIMITS_ORDER = (
    ((0, 5, 2, 7), (4, 1, 6, 3)),
    ((1, 7, 3, 5), (6, 0, 4, 2)),
    ((2, 6, 0, 4), (7, 3, 5, 1)),
)
# Depths: every slot runs every arm once per seed. Over the seeds, each arm at each load is two or three times in each slot and
# once or twice at each place in the order. The same arm never starts in both slots together.
DEPTHS_ORDER = (
    (((64, 0), (40, 2), (64, 1)), ((40, 1), (40, 0), (64, 2))),
    (((64, 1), (40, 0), (40, 2)), ((64, 2), (40, 1), (64, 0))),
    (((64, 0), (64, 2), (40, 1)), ((40, 2), (64, 1), (40, 0))),
    (((40, 2), (64, 0), (40, 1)), ((64, 1), (64, 2), (40, 0))),
    (((40, 0), (64, 1), (64, 2)), ((40, 1), (40, 2), (64, 0))),
)
ORDER = {
    kc.S12_LIMITS: tuple(tuple(tuple((64, k) for k in slot) for slot in slots) for slots in LIMITS_ORDER),
    kc.S12_DEPTHS: DEPTHS_ORDER,
}


def set_value(value: object) -> str:
    """A value as --set reads it, without spaces."""
    if isinstance(value, bool):
        return str(value).lower()
    return f"[{','.join(map(set_value, value))}]" if isinstance(value, list) else str(value)


def format_line(reference: dict[str, list[str]], stage: str, n: int, arm: kc.S12Arm, seed: int) -> str:
    mode = kc.stage_mode(stage)
    kind, _, depth = arm.arm.partition("_depth")   # static or fcfs, and the depth, for an arm with a fixed depth
    ref_line, = reference[kc.paper_reference_key(mode, f"{kind}_depth{kc.PAPER_DEPTH}" if depth else arm.arm)]
    parts = [ref_line]
    if kc.DRAWN in arm.words:   # after the config file of the launcher: the program takes the last one
        parts.append(f"--config {kc.drawn_config(seed)}")
    if arm.arm == "lag":
        parts.append("--set controller.lag_rule=true")
    elif arm.arm == "beta1":
        parts.append("--set controller.beta_fair_ra=true")
    elif arm.arm == "wisp_stop":
        parts.append(f"--set verification_batching.wisp_batch_time_ms=[{','.join(map(str, kc.WISP_BATCH_TIME_MS[mode]))}]")
        parts.append("--set verification_batching.wisp_stop=true")
    elif depth:
        parts.append(f"--set controller.fixed_gamma={depth}")
    long_list = kc.long_list(mode, arm.words)
    if long_list:
        parts.append(f"--set dataset.split={kc.SPLIT}")
    layout = kc.layout_for_n(n) if long_list else kc.paper_layout_for_n(n)
    parts += [f"--set simulation.{key}={value}" for key, value in layout.items()]
    parts.append("--set simulation.require_full_catalog=true")
    if mode == "native":
        parts.append(f"--set models.target_native_tail={arm.tail}")
    for word in arm.words:
        if word == kc.NATURAL or word not in ("gmax8", *kc.RUN_WORDS):   # the options below and the layout above set the keys of the others
            parts += [f"--set {key}={set_value(value)}" for key, value in kc.word_settings(stage, word, None).items()]
    if arm.largest != kc.PAPER_DEPTH:
        parts.append(f"--gamma-choices {','.join(map(str, range(arm.largest + 1)))}")
    window = kc.run_window(stage, arm.words)
    if window != kc.WINDOW:
        parts.append(f"--measurement-seconds {window['measurement_seconds']:g} --warmup-seconds {window['warmup_seconds']:g}")
    x = kc.paper_x(mode, n, arm.arm) if arm.x is None else arm.x
    parts.append(f"--tag {kc.s12_tag(stage, n, arm, seed)} --cells {x}:{n} --seeds {seed}")
    return " ".join(parts)


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    """File name -> content."""
    reference = kc.read_reference(reference_file)
    out: dict[str, str] = {}
    for stage, jobs in kc.S12_JOB_SEEDS.items():
        order = dict(zip((seed for seeds in jobs.values() for seed in seeds), ORDER[stage], strict=True))
        for job, seeds in jobs.items():
            for k, slot in enumerate("AB"):
                out[f"{stage}_{job}{slot}.txt"] = "".join(
                    format_line(reference, stage, n, kc.S12_ARMS[stage][n][arm], seed) + "\n" for seed in seeds for n, arm in order[seed][k])
    return out


def main() -> None:
    lists = all_lists()
    for name, content in lists.items():
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(lists)} list files ({sum(len(content.splitlines()) for content in lists.values())} runs total).")


if __name__ == "__main__":
    main()
