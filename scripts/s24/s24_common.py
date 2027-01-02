"""Shared definitions of the s24 run kit (Direction B M1 clean v2 + M2 N=128 on 7B & 32B).

Plain Python only, so that it imports on a login node without the job environment.
  python3 scripts/s24/s24_common.py --write-lists
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
sys.path[:0] = [str(KIT_DIR), *(str(KIT_DIR.parent / name) for name in ("s22", "s21", "s19", "s18"))]
import s19_common as s19  # noqa: E402
import s22_common as s22  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s24"
DRY_RESULTS_DIR = "results/s24/dry"
LOOP_SCRIPT = "scripts/s24/head_loop.py"
SEEDS = (5201, 5202, 5203, 5204, 5205)
TARGETS = ("7b", "14b", "32b")
HEAD_FOR_TARGET = {"7b": "7b_a", "14b": "14b_a", "32b": "32b_a"}
LOADS = (8, 16, 32, 64, 128)
PILOT_ARMS = ("none", "clients12", "head2", "head4")
M1_ARMS = ("none", "clients8", "clients12", "head2", "head3", "head4", "head5", "head6")
M2_ARMS = ("none", "clients8", "clients12", "head2", "head3", "head4")
GOOD, FAILED, NOT_ENDED, MISSING = "good", "failed", "did not end", "missing"


@dataclass(frozen=True)
class Line:
    slot: int
    devices: str
    script: str
    arguments: str

    def value(self, flag: str) -> str:
        parts = self.arguments.split()
        return parts[parts.index(flag) + 1]

    @property
    def tag(self) -> str:
        tgt = self.value("--target")
        n = self.value("--clients")
        seed = self.value("--seed")
        arms = self.value("--arms")
        prefix = "pilot" if arms == "pilot" else ("m2" if arms == "m2" else "m1")
        return f"{prefix}_{tgt}_n{n}_s{seed}"

    def text(self) -> str:
        return f"{self.slot}\t{self.devices}\t{self.script}\t{self.arguments}"


@dataclass(frozen=True)
class Stage:
    lists: tuple[str, ...]
    gpus: int
    time: str
    line_s: int
    gated: bool = False


STAGES = {
    "s24_first": Stage(("first.txt",), 4, "0:45:00", 2400),
    "s24_m1": Stage(tuple(f"m1_{job}.txt" for job in range(1, 6)), 8, "1:30:00", 4800, gated=True),
    "s24_m2": Stage(("m2_1.txt", "m2_2.txt"), 8, "1:30:00", 4800, gated=True),
}


def job_lists() -> dict[str, list[Line]]:
    lists: dict[str, list[Line]] = {
        "first.txt": [
            Line(0, "0", LOOP_SCRIPT, "--target 7b --clients 128 --seed 5201 --arms pilot"),
            Line(1, "1", LOOP_SCRIPT, "--target 14b --clients 64 --seed 5201 --arms pilot"),
            Line(2, "2,3", LOOP_SCRIPT, "--target 32b --clients 128 --seed 5201 --arms pilot"),
        ]
    }
    # Stage s24_m1: 40 runs (7B & 14B x N=8,16,32,64 x 5 seeds)
    for job_idx, seed in enumerate(SEEDS, 1):
        lines: list[Line] = []
        slot = 0
        for target in ("7b", "14b"):
            for n in (8, 16, 32, 64):
                lines.append(
                    Line(slot, str(slot), LOOP_SCRIPT, f"--target {target} --clients {n} --seed {seed} --arms m1")
                )
                slot += 1
        lists[f"m1_{job_idx}.txt"] = lines

    # Stage s24_m2: 10 runs (7B N=128 x 5 seeds + 32B N=128 x 5 seeds)
    lists["m2_1.txt"] = [
        *[Line(i, str(i), LOOP_SCRIPT, f"--target 7b --clients 128 --seed {seed} --arms m2")
          for i, seed in enumerate(SEEDS)],
        Line(5, "6,7", LOOP_SCRIPT, "--target 32b --clients 128 --seed 5201 --arms m2"),
    ]
    lists["m2_2.txt"] = [
        Line(i, f"{2 * i},{2 * i + 1}", LOOP_SCRIPT, f"--target 32b --clients 128 --seed {seed} --arms m2")
        for i, seed in enumerate(SEEDS[1:])
    ]
    return lists


def stage_lines(stage: str) -> list[Line]:
    lists = job_lists()
    return [line for name in STAGES[stage].lists for line in lists[name]]


def write_lists() -> None:
    LISTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, lines in job_lists().items():
        (LISTS_DIR / name).write_text("\n".join(line.text() for line in lines) + "\n", encoding="utf-8")


def run_state(stage_dir: Path, tag: str) -> str:
    meta = stage_dir / "runs" / f"{tag}.meta"
    check = stage_dir / "runs" / tag / "check.txt"
    if not meta.exists():
        return MISSING
    kv = dict(line.split("=", 1) for line in meta.read_text(encoding="utf-8").splitlines() if "=" in line)
    if "exit" not in kv:
        return NOT_ENDED
    if kv["exit"] == "0" and check.exists() and check.read_text(encoding="utf-8").startswith("OK"):
        return GOOD
    return FAILED


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write-lists", action="store_true")
    args = p.parse_args()
    if args.write_lists:
        write_lists()
        print("WROTE", len(job_lists()), "lists into", LISTS_DIR)
