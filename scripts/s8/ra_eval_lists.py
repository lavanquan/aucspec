"""Generate the scripts/s8/lists/ra_*.txt files for the Stage 3 paired GPU evaluation (s10-ra-eval).

Run:
    python3 scripts/s8/ra_eval_lists.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

SEEDS_SMOKE = kc.RA_SMOKE_SEEDS
SEEDS_DIAG = kc.RA_DIAG_SEEDS
SEEDS_TAIL = (3204, 3205)

# Each arm entry is (arm_kind, tag_words, x_mode)
# x_mode: "paper" | "second" | "dyn"
SIX_ARMS_CORE = [
    ("lag", ("sync",), "paper"),
    ("lift", ("sync",), "second"),
    ("lift", ("sync",), "paper"),
    ("goodspeed", ("sync",), "paper"),
    ("beta1", ("sync",), "paper"),
    ("wisp_stop", ("sync",), "second"),
]
EIGHT_ARMS_FANOUT64 = SIX_ARMS_CORE + [
    ("lag", ("sync", "holdalways"), "paper"),
    ("lag", ("sync", "holdnever"), "paper"),
]
FIVE_ARMS_NATIVE64 = [
    ("lag", ("sync",), "paper"),
    ("lift", ("sync",), "paper"),
    ("goodspeed", ("sync",), "paper"),
    ("beta1", ("sync",), "paper"),
    ("wisp_stop", ("sync",), "paper"),
]
EIGHT_ARMS_NATIVE64 = FIVE_ARMS_NATIVE64 + [
    ("lag", ("sync", "holdalways"), "paper"),
    ("lag", ("sync", "holdnever"), "paper"),
    ("lag", ("sync", "agingonly"), "paper"),
]
FOUR_ARMS_WISP_DIAG = [
    ("wisp_stop", ("waiton",), "paper"),
    ("wisp_stop", ("waitoff",), "paper"),
    ("wisp_stop", ("waiton",), "second"),
    ("wisp_stop", ("waitoff",), "second"),
]
THREE_ARMS_FANOUT_DYN = [
    ("lag", ("sync", "dyn510"), "paper"),
    ("lift", ("sync", "dyn510"), "dyn"),
    ("beta1", ("sync", "dyn510"), "paper"),
]

# (stage, job_num) -> (mode, n, seeds, arms, window_kind)
EVAL_JOBS: dict[
    tuple[str, int],
    tuple[str, int, tuple[int, ...], list[tuple[str, tuple[str, ...], str]], str],
] = {
    ("ra_core_fanout", 1): ("fanout", 40, SEEDS_DIAG, SIX_ARMS_CORE, "std"),
    ("ra_core_fanout", 2): ("fanout", 40, SEEDS_TAIL, SIX_ARMS_CORE, "std"),
    ("ra_core_fanout", 3): ("fanout", 64, SEEDS_DIAG, EIGHT_ARMS_FANOUT64, "std"),
    ("ra_core_fanout", 4): ("fanout", 64, SEEDS_TAIL, SIX_ARMS_CORE, "std"),
    ("ra_core_native", 1): ("native", 64, SEEDS_DIAG, EIGHT_ARMS_NATIVE64, "std"),
    ("ra_core_native", 2): ("native", 64, SEEDS_TAIL, FIVE_ARMS_NATIVE64, "std"),
    ("ra_core_native", 3): ("native", 128, SEEDS_DIAG, SIX_ARMS_CORE, "std"),
    ("ra_core_native", 4): ("native", 128, SEEDS_TAIL, SIX_ARMS_CORE, "std"),
    ("ra_wisp_diag", 1): ("fanout", 64, SEEDS_DIAG, FOUR_ARMS_WISP_DIAG, "std"),
    ("ra_fanout_dyn", 1): ("fanout", 64, SEEDS_DIAG, THREE_ARMS_FANOUT_DYN, "dyn"),
}


def format_line(
    reference: dict[str, list[str]],
    mode: str,
    n: int,
    arm: str,
    words_tag: tuple[str, ...],
    x_mode: str,
    seed: int,
    window_kind: str = "std",
) -> str:
    if x_mode == "second":
        if arm == "lift":
            x = kc.LAG_LIFT_TUNED_X[(mode, n)]
        else:
            x = kc.WISP_SECOND_X[(mode, n)][arm]
    elif x_mode == "dyn":
        x = kc.RA_LIFT_DYN_X[(mode, n)]
    else:
        x = kc.paper_x(mode, n, arm)
    assert x is not None, (mode, n, arm, x_mode)

    ref_line, = reference[kc.paper_reference_key(mode, arm)]
    parts = [ref_line]
    if arm == "lag":
        parts.append("--set controller.lag_rule=true")
    elif arm == "beta1":
        parts.append("--set controller.beta_fair_ra=true")
    elif arm == "wisp_stop":
        times = ",".join(str(t) for t in kc.WISP_BATCH_TIME_MS[mode])
        parts.append(f"--set verification_batching.wisp_batch_time_ms=[{times}]")
        parts.append("--set verification_batching.wisp_stop=true")
    use_train_layout = window_kind == "dyn" or mode == "native"
    layout = kc.layout_for_n(n) if use_train_layout else kc.paper_layout_for_n(n)
    if use_train_layout:
        parts.append(f"--set dataset.split={kc.SPLIT}")
    for key, value in layout.items():
        parts.append(f"--set simulation.{key}={value}")
    parts.append("--set simulation.require_full_catalog=true")

    tag = f"{mode}_{arm}_n{n}"
    if mode == "native":
        parts.append(f"--set models.target_native_tail={kc.PAPER_TAIL}")
        tag += f"_tail{kc.PAPER_TAIL}"
    for word in words_tag:
        for key, value in kc.VARIANTS[word](None).items():
            val_str = str(value).lower() if isinstance(value, bool) else str(value)
            parts.append(f"--set {key}={val_str}")
        tag += f"_{word}"
    if x_mode in ("second", "dyn"):
        tag += f"_x{x:g}"
    if window_kind == "smoke":
        parts.append(f"--measurement-seconds {int(kc.SMOKE_WINDOW['measurement_seconds'])}")
        parts.append(f"--warmup-seconds {int(kc.SMOKE_WINDOW['warmup_seconds'])}")
    elif window_kind == "dyn":
        parts.append(f"--measurement-seconds {int(kc.DYN_WINDOW['measurement_seconds'])}")
        parts.append(f"--warmup-seconds {int(kc.DYN_WINDOW['warmup_seconds'])}")
    parts.append(f"--tag {tag}_s{seed}")
    parts.append(f"--cells {x}:{n}")
    parts.append(f"--seeds {seed}")
    return " ".join(parts)


def interleave_two_slots(
    runs: list[tuple[str, tuple[str, ...], str, int]],
    flip_start: int = 0,
) -> tuple[list[tuple[str, tuple[str, ...], str, int]], list[tuple[str, tuple[str, ...], str, int]]]:
    """Spread arms and seeds evenly across slot A and slot B to limit within-job drift."""
    slot_a: list[tuple[str, tuple[str, ...], str, int]] = []
    slot_b: list[tuple[str, tuple[str, ...], str, int]] = []
    for idx, item in enumerate(runs):
        if (idx + flip_start) % 2 == 0:
            slot_a.append(item)
        else:
            slot_b.append(item)
    return slot_a, slot_b


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    reference = kc.read_reference(reference_file)
    out: dict[str, str] = {}
    out["ra_fanout_smoke_1A.txt"] = (
        format_line(reference, "fanout", 40, "beta1", ("sync",), "paper", SEEDS_SMOKE[0], window_kind="smoke") + "\n"
    )
    out["ra_fanout_smoke_1B.txt"] = (
        format_line(reference, "fanout", 64, "lag", ("sync", "dynsmoke"), "paper", SEEDS_SMOKE[0], window_kind="smoke") + "\n"
    )
    out["ra_native_smoke_1A.txt"] = (
        format_line(reference, "native", 64, "lag", ("sync", "holdalways"), "paper", SEEDS_SMOKE[0], window_kind="smoke") + "\n"
    )
    for (stage, job_num), (mode, n, seeds, arms, window_kind) in EVAL_JOBS.items():
        ordered: list[tuple[str, tuple[str, ...], str, int]] = []
        for s_idx, seed in enumerate(seeds):
            rotated = arms[s_idx % len(arms):] + arms[:s_idx % len(arms)]
            for arm, words_tag, x_mode in rotated:
                ordered.append((arm, words_tag, x_mode, seed))
        slot_a, slot_b = interleave_two_slots(ordered, flip_start=job_num - 1)
        if len(slot_b) > len(slot_a):
            slot_a, slot_b = slot_b, slot_a
        for suffix, items in (("A", slot_a), ("B", slot_b)):
            lines = [
                format_line(reference, mode, n, arm, wt, xm, seed, window_kind=window_kind)
                for arm, wt, xm, seed in items
            ]
            out[f"{stage}_{job_num}{suffix}.txt"] = "\n".join(lines) + "\n"
    return out


def main() -> None:
    lists = all_lists()
    for name, content in sorted(lists.items()):
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    total = sum(len(content.splitlines()) for content in lists.values())
    print(f"Wrote {len(lists)} list files ({total} runs total).")


if __name__ == "__main__":
    main()
