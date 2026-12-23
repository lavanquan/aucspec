"""Generate the scripts/s8/lists/s11_*.txt files for the follow-up surplus-cap & tuned baselines evaluation (s11-surplus-cap).

Run:
    python3 scripts/s8/s11_lists.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

SEEDS_SMOKE = kc.S11_SMOKE_SEEDS
SEEDS_EVAL = kc.S11_EVAL_SEEDS
SEEDS_DYN = kc.S11_DYN_SEEDS
SEEDS_G12 = kc.S11_G12_SEEDS
SEEDS_G3 = kc.S11_G3_SEEDS

# Each arm entry is (arm_kind, tag_words, x_mode)
# x_mode: "paper" | "wisp_tuned" | "lift_const"
ARMS_CORE_NATIVE64 = [
    ("lag", ("sync",), "paper"),
    ("lag", ("sync", "cap20"), "paper"),
    ("beta1", ("sync", "betatuned"), "paper"),
    ("wisp_stop", ("sync",), "wisp_tuned"),
    ("goodspeed", ("sync", "gs600"), "paper"),
]
ARMS_CORE_FANOUT16 = [
    ("lag", ("sync",), "paper"),
    ("lag", ("sync", "cap20"), "paper"),
    ("beta1", ("sync", "betatuned"), "paper"),
    ("beta1", ("sync", "beta1e5"), "paper"),
]
ARMS_DYN_FANOUT = [
    ("lag", ("sync", "dyn510"), "paper"),
    ("lag", ("sync", "cap20", "dyn510"), "paper"),
    ("beta1", ("sync", "beta1e5", "dyn510"), "paper"),
    ("beta1", ("sync", "betatuned", "dyn510"), "paper"),
    ("wisp_stop", ("sync", "dyn510"), "wisp_tuned"),
    ("lift", ("sync", "liftjoin", "dyn510"), "lift_const"),
]
ARMS_DYN_NATIVE = [
    ("lag", ("sync", "natdyn510"), "paper"),
    ("lag", ("sync", "cap20", "natdyn510"), "paper"),
    ("beta1", ("sync", "beta1e5", "natdyn510"), "paper"),
    ("wisp_stop", ("sync", "natdyn510"), "wisp_tuned"),
    ("lift", ("sync", "liftjoin", "natdyn510"), "lift_const"),
    ("beta1", ("sync", "betatuned", "joinwarm3s", "natdyn510"), "paper"),
]
ARMS_DYN_NATIVE_CYC = [
    (arm, (*words, "cyc"), x_mode) for arm, words, x_mode in ARMS_DYN_NATIVE
]
ARMS_GS_NATIVE128 = [
    ("lag", ("sync", "cap20"), "paper"),
    ("goodspeed", ("sync", "gs600"), "paper"),
]
ARMS_LLAMA_RA = [
    ("lag", ("sync", "cap20", "llama"), "paper"),
    ("lift", ("sync", "llama"), "paper"),
]
ARMS_G1_FANOUT40 = [
    ("lag", ("sync",), "paper"),
    ("lag", ("sync", "cap20"), "paper"),
    ("lag", ("sync", "holdnever"), "paper"),
    ("beta1", ("sync", "betatuned"), "paper"),
]
ARMS_G2_FANOUT64 = [
    ("lag", ("sync",), "paper"),
    ("lag", ("sync", "cap20"), "paper"),
    ("beta1", ("sync", "betatuned"), "paper"),
]
ARMS_G3_DYNFAIR = [
    ("lag", ("sync", "cap20", "dyn510"), "paper"),
    ("beta1", ("sync", "betatuned", "joinwarm3s", "dyn510"), "paper"),
]

# (stage, job_num) -> (mode, n, seeds, arms, window_kind)
# Every seed keeps all its arms inside the SAME SLURM job (strict in-job pairing).
S11_JOBS: dict[
    tuple[str, int],
    tuple[str, int, tuple[int, ...], list[tuple[str, tuple[str, ...], str]], str],
] = {
    ("s11_core_native64", 1): ("native", 64, SEEDS_EVAL[:3], ARMS_CORE_NATIVE64, "std"),
    ("s11_core_native64", 2): ("native", 64, SEEDS_EVAL[3:], ARMS_CORE_NATIVE64, "std"),
    ("s11_core_fanout16", 1): ("fanout", 16, SEEDS_EVAL, ARMS_CORE_FANOUT16, "std"),
    ("s11_dyn_fanout", 1): ("fanout", 64, SEEDS_DYN, ARMS_DYN_FANOUT, "dyn"),
    ("s11_dyn_native", 1): ("native", 128, (SEEDS_DYN[0],), ARMS_DYN_NATIVE, "dyn"),
    ("s11_dyn_native", 2): ("native", 128, (SEEDS_DYN[1],), ARMS_DYN_NATIVE, "dyn"),
    ("s11_dyn_native", 3): ("native", 128, (SEEDS_DYN[2],), ARMS_DYN_NATIVE, "dyn"),
    ("s11_dyn_native_cyc", 1): ("native", 128, (SEEDS_DYN[0],), ARMS_DYN_NATIVE_CYC, "dyn"),
    ("s11_dyn_native_cyc", 2): ("native", 128, (SEEDS_DYN[1],), ARMS_DYN_NATIVE_CYC, "dyn"),
    ("s11_dyn_native_cyc", 3): ("native", 128, (SEEDS_DYN[2],), ARMS_DYN_NATIVE_CYC, "dyn"),
    ("s11_gs_native128", 1): ("native", 128, SEEDS_EVAL, ARMS_GS_NATIVE128, "std"),
    ("s11_g1_fanout40", 1): ("fanout", 40, SEEDS_G12, ARMS_G1_FANOUT40, "std"),
    ("s11_g2_fanout64", 1): ("fanout", 64, SEEDS_G12, ARMS_G2_FANOUT64, "std"),
    ("s11_g3_dynfair", 1): ("fanout", 64, SEEDS_G3[:3], ARMS_G3_DYNFAIR, "dyn"),
    ("s11_g3_dynfair", 2): ("fanout", 64, SEEDS_G3[3:], ARMS_G3_DYNFAIR, "dyn"),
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
    if x_mode == "wisp_tuned":
        x = kc.S11_WISP_TUNED_X[(mode, n)]
    elif x_mode == "lift_const":
        x = kc.S11_LIFT_CONST_X[(mode, n)]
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

    use_train_layout = window_kind == "dyn" or mode == "native" or "dynsmoke" in words_tag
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
    if x_mode in ("wisp_tuned", "lift_const"):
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
    out["s11_smoke_1A.txt"] = (
        format_line(reference, "fanout", 16, "lag", ("sync", "cap20"), "paper", SEEDS_SMOKE[0], window_kind="smoke") + "\n"
    )
    out["s11_smoke_1B.txt"] = (
        format_line(
            reference, "fanout", 64, "lift", ("sync", "liftjoin", "dynsmoke"), "lift_const", SEEDS_SMOKE[0], window_kind="smoke"
        ) + "\n"
    )
    out["s11_smoke_2A.txt"] = (
        format_line(reference, "native", 64, "goodspeed", ("sync", "gs600"), "paper", SEEDS_SMOKE[0], window_kind="smoke") + "\n"
    )
    out["s11_smoke_2B.txt"] = (
        format_line(
            reference, "native", 64, "beta1", ("sync", "betatuned", "joinwarm3s"), "paper", SEEDS_SMOKE[0], window_kind="smoke"
        ) + "\n"
    )
    out["s11_dyn_native_cyc_smoke_1A.txt"] = (
        format_line(
            reference, "native", 128, "lag", ("sync", "cap20", "natdyn510", "cyc"), "paper", SEEDS_SMOKE[0], window_kind="smoke"
        ) + "\n"
    )
    out["s11_dyn_native_cyc_smoke_1B.txt"] = (
        format_line(
            reference, "native", 128, "lift", ("sync", "liftjoin", "natdyn510", "cyc"), "lift_const", SEEDS_SMOKE[0], window_kind="smoke"
        ) + "\n"
    )
    for (stage, job_num), (mode, n, seeds, arms, window_kind) in S11_JOBS.items():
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

    # s11_llama_ra: 1 job, 2 loads (native/64 then native/16), 3 seeds x 2 paired arms = 12 runs (6A/6B).
    llama_slot_a: list[str] = []
    llama_slot_b: list[str] = []
    for n_idx, n in enumerate((64, 16)):
        for s_idx, seed in enumerate(SEEDS_DYN):
            rotated = ARMS_LLAMA_RA[(s_idx + n_idx) % len(ARMS_LLAMA_RA):] + ARMS_LLAMA_RA[:(s_idx + n_idx) % len(ARMS_LLAMA_RA)]
            llama_slot_a.append(format_line(reference, "native", n, rotated[0][0], rotated[0][1], rotated[0][2], seed, window_kind="std"))
            llama_slot_b.append(format_line(reference, "native", n, rotated[1][0], rotated[1][1], rotated[1][2], seed, window_kind="std"))
    out["s11_llama_ra_1A.txt"] = "\n".join(llama_slot_a) + "\n"
    out["s11_llama_ra_1B.txt"] = "\n".join(llama_slot_b) + "\n"
    return out


def main() -> None:
    lists = all_lists()
    for name, content in sorted(lists.items()):
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    total = sum(len(content.splitlines()) for content in lists.values())
    print(f"Wrote {len(lists)} list files ({total} runs total).")


if __name__ == "__main__":
    main()
