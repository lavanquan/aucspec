"""Generate the scripts/s8/lists/lag_*.txt files for the lag rule evaluation (Option A compact + Stage 3).

Run:
    python3 scripts/s8/lag_lists.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

SEEDS_SMOKE = kc.LAG_SMOKE_SEEDS
SEEDS_EVAL = kc.LAG_EVAL_SEEDS

# Each arm entry is (arm_kind, tag_words, use_second_x)
# arm_kind: "lag", "lift", "wisp_stop"
FOUR_ARMS = [
    ("lag", ("sync",), False),
    ("lift", ("sync",), False),
    ("lift", ("sync",), True),
    ("wisp_stop", ("sync",), True),
]
FOUR_ARMS_PAPER_WISP = [
    ("lag", ("sync",), False),
    ("lift", ("sync",), False),
    ("lift", ("sync",), True),
    ("wisp_stop", ("sync",), False),
]
THREE_ARMS_NATIVE64 = [
    ("lag", ("sync",), False),
    ("lift", ("sync",), False),
    ("wisp_stop", ("sync",), False),
]
SIX_ARMS_FANOUT48 = FOUR_ARMS + [
    ("lag", ("sync", "leave0"), False),
    ("lag", ("sync", "join0"), False),
]

EVAL_JOBS: dict[tuple[str, int], tuple[str, int, list[tuple[str, tuple[str, ...], bool]]]] = {
    ("lag_fanout_eval", 1): ("fanout", 16, FOUR_ARMS_PAPER_WISP),
    ("lag_fanout_eval", 2): ("fanout", 24, FOUR_ARMS),
    ("lag_fanout_eval", 3): ("fanout", 40, FOUR_ARMS),
    ("lag_fanout_eval", 4): ("fanout", 48, SIX_ARMS_FANOUT48),
    ("lag_fanout_eval", 5): ("fanout", 64, FOUR_ARMS),
    ("lag_native_eval", 1): ("native", 64, THREE_ARMS_NATIVE64),
    ("lag_native_eval", 2): ("native", 128, FOUR_ARMS),
}


def format_line(
    reference: dict[str, list[str]],
    mode: str,
    n: int,
    arm: str,
    words_tag: tuple[str, ...],
    use_second_x: bool,
    seed: int,
    smoke: bool = False,
) -> str:
    if use_second_x:
        if arm == "lift":
            x = kc.LAG_LIFT_TUNED_X[(mode, n)]
        else:
            x = kc.WISP_SECOND_X[(mode, n)][arm]
    else:
        x = kc.paper_x(mode, n, arm)
    assert x is not None, (mode, n, arm, use_second_x)

    ref_line, = reference[kc.paper_reference_key(mode, arm)]
    parts = [ref_line]
    if arm == "lag":
        parts.append("--set controller.lag_rule=true")
    elif arm == "wisp_stop":
        times = ",".join(str(t) for t in kc.WISP_BATCH_TIME_MS[mode])
        parts.append(f"--set verification_batching.wisp_batch_time_ms=[{times}]")
        parts.append("--set verification_batching.wisp_stop=true")
    for key, value in kc.paper_layout_for_n(n).items():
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
    if use_second_x:
        tag += f"_x{x:g}"
    if smoke:
        parts.append(f"--measurement-seconds {int(kc.SMOKE_WINDOW['measurement_seconds'])}")
        parts.append(f"--warmup-seconds {int(kc.SMOKE_WINDOW['warmup_seconds'])}")
    parts.append(f"--tag {tag}_s{seed}")
    parts.append(f"--cells {x}:{n}")
    parts.append(f"--seeds {seed}")
    return " ".join(parts)


def interleave_two_slots(
    runs: list[tuple[str, tuple[str, ...], bool, int]],
    flip_start: int = 0,
) -> tuple[list[tuple[str, tuple[str, ...], bool, int]], list[tuple[str, tuple[str, ...], bool, int]]]:
    """Spread arms and seeds evenly across slot A and slot B to limit within-job drift."""
    slot_a: list[tuple[str, tuple[str, ...], bool, int]] = []
    slot_b: list[tuple[str, tuple[str, ...], bool, int]] = []
    for idx, item in enumerate(runs):
        if (idx + flip_start) % 2 == 0:
            slot_a.append(item)
        else:
            slot_b.append(item)
    return slot_a, slot_b


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    reference = kc.read_reference(reference_file)
    out: dict[str, str] = {}
    out["lag_fanout_smoke_1A.txt"] = (
        format_line(reference, "fanout", 24, "lag", ("sync",), False, SEEDS_SMOKE[0], smoke=True) + "\n"
    )
    out["lag_native_smoke_1A.txt"] = (
        format_line(reference, "native", 64, "lag", ("sync",), False, SEEDS_SMOKE[0], smoke=True) + "\n"
    )
    for (stage, job_num), (mode, n, arms) in EVAL_JOBS.items():
        # Rotate arm order per seed so each arm appears early, middle, and late across the 3 seeds.
        ordered: list[tuple[str, tuple[str, ...], bool, int]] = []
        for s_idx, seed in enumerate(SEEDS_EVAL):
            rotated = arms[s_idx % len(arms):] + arms[:s_idx % len(arms)]
            for arm, words_tag, use_second_x in rotated:
                ordered.append((arm, words_tag, use_second_x, seed))
        slot_a, slot_b = interleave_two_slots(ordered, flip_start=job_num - 1)
        # Ensure slot A gets the extra run when the count is odd (native/64: 5A + 4B).
        if len(slot_b) > len(slot_a):
            slot_a, slot_b = slot_b, slot_a
        for suffix, items in (("A", slot_a), ("B", slot_b)):
            lines = [format_line(reference, mode, n, arm, wt, ux, seed) for arm, wt, ux, seed in items]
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
