"""Shared definitions of the s25 run kit (isolated 32B N=128 + M3 Cell D stateless up to g=16).

Plain Python only, so that it imports on a login node without the job environment.
  python3 scripts/s25/s25_common.py --write-lists
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
sys.path[:0] = [str(KIT_DIR), *(str(KIT_DIR.parent / name) for name in ("s24", "s22", "s21", "s19", "s18"))]

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s25"
HEAD_SCRIPT = "scripts/s24/head_loop.py"
CELL_D_SCRIPT = "scripts/s25/cell_d_loop.py"
SEEDS = (5201, 5202, 5203, 5204, 5205)
CELL_D_ARMS = ("none", "server4", "server8", "server12", "clients8", "clients12", "clients16")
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
        if self.script == CELL_D_SCRIPT:
            pre = "pilot_celld" if seed == "5200" else "celld"
            return f"{pre}_{tgt}_n{n}_s{seed}"
        return f"m2iso_{tgt}_n{n}_s{seed}"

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
    "s25_first": Stage(("first.txt",), 1, "0:40:00", 2200),
    "s25_m3": Stage(("m3.txt",), 5, "1:15:00", 4200, gated=True),
    "s25_32b": Stage(tuple(f"32b_{i}.txt" for i in range(1, 6)), 2, "0:50:00", 2800, gated=False),
}


def job_lists() -> dict[str, list[Line]]:
    lists: dict[str, list[Line]] = {
        "first.txt": [
            Line(0, "0", CELL_D_SCRIPT, "--target 7b --clients 64 --seed 5200 --client kind --check today --arms all --minutes 34"),
        ],
        "m3.txt": [
            Line(i, str(i), CELL_D_SCRIPT, f"--target 7b --clients 64 --seed {seed} --client kind --check today --arms all --minutes 65")
            for i, seed in enumerate(SEEDS)
        ],
    }
    for idx, seed in enumerate(SEEDS, 1):
        lists[f"32b_{idx}.txt"] = [
            Line(0, "0,1", HEAD_SCRIPT, f"--target 32b --clients 128 --seed {seed} --arms m2"),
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
    first_line = check.read_text(encoding="utf-8").splitlines()[0] if check.exists() and check.read_text(encoding="utf-8").strip() else ""
    if kv["exit"] == "0" and first_line.startswith(("OK", "DRY RUN OK")):
        return GOOD
    return FAILED


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write-lists", action="store_true")
    args = p.parse_args()
    if args.write_lists:
        write_lists()
        print("WROTE", len(job_lists()), "lists into", LISTS_DIR)
