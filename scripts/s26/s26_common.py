"""Shared definitions of the s26 run kit (UltraChat second-workload closed-loop validation on 7B).

Plain Python only, so that it imports on a login node without the job environment.
  python3 scripts/s26/s26_common.py --write-lists
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
sys.path[:0] = [str(KIT_DIR), *(str(KIT_DIR.parent / name) for name in ("s24", "s22", "s21", "s19", "s18"))]

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s26"
WORKLOAD_FILE = KIT_DIR / "data" / "ultrachat_test_3k.jsonl.gz"
WORKLOAD_SHA256 = "bccc825fd39565cc323cf05a523eafb45b75072c36e434e36b81ab59a42c936b"
LOOP_SCRIPT = "scripts/s26/ultrachat_loop.py"

TARGETS = ("7b",)
LOADS = (8, 32, 128)
SEEDS = (5201, 5202, 5203, 5204, 5205)

# Both rivals get their full tuned draft-length range on UltraChat (where client E[u] is 3.0-4.0)
PILOT_ARMS = ("none", "head2", "head4", "clients4", "clients8")
LOW_ARMS = ("none", "head3", "head4", "head5", "clients4", "clients8", "clients12")
HIGH_ARMS = ("none", "head2", "head3", "head4", "clients4", "clients8", "clients12")

GOOD, FAILED, NOT_ENDED, MISSING = "good", "failed", "did not end", "missing"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
        pre = "pilot_uc" if arms == "pilot" else "uc"
        return f"{pre}_{tgt}_n{n}_s{seed}"

    def text(self) -> str:
        return f"{self.slot}\t{self.devices}\t{self.script}\t{self.arguments}"


@dataclass(frozen=True)
class Stage:
    lists: tuple[str, ...]
    time: str
    line_s: int
    gated: bool = False


STAGES = {
    "s26_first": Stage(("first.txt",), "0:35:00", 1900, gated=False),
    "s26_main": Stage(("main_1.txt", "main_2.txt"), "0:50:00", 2700, gated=True),
}


def job_lists() -> dict[str, list[Line]]:
    main_1 = [
        Line(i, str(i), LOOP_SCRIPT, f"--target 7b --clients 8 --seed {seed} --arms low")
        for i, seed in enumerate(SEEDS)
    ] + [
        Line(5 + i, str(5 + i), LOOP_SCRIPT, f"--target 7b --clients 32 --seed {seed} --arms low")
        for i, seed in enumerate(SEEDS[:3])
    ]
    main_2 = [
        Line(i, str(i), LOOP_SCRIPT, f"--target 7b --clients 32 --seed {seed} --arms low")
        for i, seed in enumerate(SEEDS[3:])
    ] + [
        Line(2 + i, str(2 + i), LOOP_SCRIPT, f"--target 7b --clients 128 --seed {seed} --arms high")
        for i, seed in enumerate(SEEDS)
    ]
    return {
        "first.txt": [
            Line(0, "0", LOOP_SCRIPT, "--target 7b --clients 128 --seed 5200 --arms pilot"),
        ],
        "main_1.txt": main_1,
        "main_2.txt": main_2,
    }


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
