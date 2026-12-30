"""Shared definitions of the s20 (SIGMETRICS 2027 R14) Setonix run kit.

Plain Python only (runs on login node without vLLM/torch). Imports s19_common read-only
without modifying any s19 stage list.

Usage:
  python3 scripts/s20/s20_common.py --write-lists
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
for p in (KIT_DIR.parent / "s19", KIT_DIR.parent / "s18"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import s19_common as s19  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s20"
LOOP_SCRIPT = s19.LOOP_SCRIPT
CTRL_SCRIPT = "scripts/s20/opencheck_controller_loop.py"

SEEDS = s19.MAIN_SEEDS  # (5201, 5202, 5203, 5204, 5205)
CTRL_ARMS = ("liftra", "none", "server8", "fcfs8", "fixed8", "wf", "target_lift", "wisp_s", "vtc8")


@dataclass(frozen=True)
class S20Line:
    slot: int
    devices: str
    script: str
    arguments: str

    def value(self, option: str) -> str:
        words = self.arguments.split()
        for i, w in enumerate(words[:-1]):
            if w == option:
                return words[i + 1]
        return ""

    @property
    def tag(self) -> str:
        if self.script == LOOP_SCRIPT:
            return (f"grid_{self.value('--target')}_n{self.value('--clients')}_s{self.value('--seed')}"
                    f"_{self.value('--client')}_{self.value('--check')}")
        if self.script == CTRL_SCRIPT:
            trace = self.value("--trace")
            if trace:
                return f"switch_{self.value('--target')}_s{self.value('--seed')}_{trace}"
            return (f"ctrl_{self.value('--target')}_n{self.value('--clients')}_s{self.value('--seed')}"
                    f"_{self.value('--arms')}")
        return ""

    def text(self) -> str:
        return "\t".join((str(self.slot), self.devices, self.script, self.arguments))


@dataclass(frozen=True)
class S20Stage:
    lists: tuple[str, ...]
    gpus: int
    time: str
    line_timeout: int
    needs_32b: bool = False


STAGES: dict[str, S20Stage] = {
    # Priority 1a: Symmetric server draft-length grid (server2, server12) across 7B/14B/32B x {8,16,32,64} x 5 seeds = 60 runs (~1,920 SUs)
    "s20_server_grid_7b14b": S20Stage(
        tuple(f"server_grid_7b14b_{j}.txt" for j in range(1, 6)),
        gpus=8,
        time="0:40:00",
        line_timeout=2100,
    ),
    "s20_server_grid_32b": S20Stage(
        tuple(f"server_grid_32b_{j}.txt" for j in range(1, 6)),
        gpus=8,
        time="0:40:00",
        line_timeout=2100,
        needs_32b=True,
    ),
    # Priority 1b: Unified 5-deal natural-answer open-check controller benchmark (B_max=32, G=100, billed work_*_ms, gc.disable(), adaptive T_out)
    "s20_opencheck_ctrl": S20Stage(
        tuple(f"opencheck_ctrl_{j}.txt" for j in range(1, 6)),
        gpus=8,
        time="1:45:00",
        line_timeout=5900,
    ),
    # Priority 1c: 510 s changing-population global switching + LIFT-RA trace under open check (5 seeds)
    "s20_opencheck_switch": S20Stage(
        ("opencheck_switch.txt",),
        gpus=5,
        time="2:30:00",
        line_timeout=8400,
    ),
}


def job_lists() -> dict[str, list[S20Line]]:
    lists: dict[str, list[S20Line]] = {}

    # 1. s20_server_grid_7b14b: 5 jobs x 8 slots = 40 runs (each runs server2, server12)
    cells_7b14b = [(t, n) for t in ("7b", "14b") for n in s19.LOOP_CLIENTS]
    for j, seed in enumerate(SEEDS, start=1):
        lines = []
        for slot, (target, n) in enumerate(cells_7b14b):
            args = (f"--target {target} --clients {n} --seed {seed} --client kind "
                    f"--check open --arms server_grid --minutes 32")
            lines.append(S20Line(slot, str(slot), LOOP_SCRIPT, args))
        lists[f"server_grid_7b14b_{j}.txt"] = lines

    # 2. s20_server_grid_32b: 5 jobs x 4 TP=2 slots = 20 runs (server2, server12)
    for j, seed in enumerate(SEEDS, start=1):
        lines = []
        for slot, n in enumerate(s19.LOOP_CLIENTS):
            devs = f"{2 * slot},{2 * slot + 1}"
            args = (f"--target 32b --clients {n} --seed {seed} --client kind "
                    f"--check open --arms server_grid --minutes 32")
            lines.append(S20Line(slot, devs, LOOP_SCRIPT, args))
        lists[f"server_grid_32b_{j}.txt"] = lines

    # 3. s20_opencheck_ctrl: 5 jobs x 6 congested cells (7B/14B x N in {32, 64, 128})
    #    Each slot runs all 9 arms in rotated order with 5 independent deals (5201..5205), B_max=32, G=100
    ctrl_cells = [(t, n) for t in ("7b", "14b") for n in (32, 64, 128)]
    for j, seed in enumerate(SEEDS, start=1):
        lines = []
        for slot, (target, n) in enumerate(ctrl_cells):
            args = (f"--target {target} --clients {n} --seed {seed} --arms all "
                    f"--bmax 32 --budget 100 --gmax 8 --bill-work --isolate-gc --adaptive-t-out --minutes 92")
            lines.append(S20Line(slot, str(slot), CTRL_SCRIPT, args))
        lists[f"opencheck_ctrl_{j}.txt"] = lines

    # 4. s20_opencheck_switch: 5 seeds x 1 slot each, 510 s global-switching + LIFT-RA trace on 7B open check
    switch_lines = []
    for slot, seed in enumerate(SEEDS):
        args = (f"--target 7b --clients 64 --seed {seed} --trace switch_510s "
                f"--bmax 32 --budget 100 --gmax 8 --bill-work --isolate-gc --adaptive-t-out --minutes 135")
        switch_lines.append(S20Line(slot, str(slot), CTRL_SCRIPT, args))
    lists["opencheck_switch.txt"] = switch_lines

    return lists


def stage_lines(stage: str, job: int | None = None) -> list[S20Line]:
    all_lists = job_lists()
    names = STAGES[stage].lists
    chosen = [names[job - 1]] if job is not None else list(names)
    return [line for name in chosen for line in all_lists[name]]


def write_lists() -> None:
    LISTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, lines in job_lists().items():
        (LISTS_DIR / name).write_text("".join(line.text() + "\n" for line in lines), encoding="utf-8")


def lists_problems() -> list[str]:
    problems = []
    for name, lines in job_lists().items():
        path = LISTS_DIR / name
        expected = "".join(line.text() + "\n" for line in lines)
        if not path.exists():
            problems.append(f"missing list {path.relative_to(REPO_ROOT)}")
        elif path.read_text(encoding="utf-8") != expected:
            problems.append(f"list {path.relative_to(REPO_ROOT)} differs from s20_common.py")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-lists", action="store_true")
    args = ap.parse_args(argv)
    if args.write_lists:
        write_lists()
        print(f"wrote {len(job_lists())} lists to {LISTS_DIR}")
    else:
        for stg, spec in STAGES.items():
            print(f"{stg}: {len(spec.lists)} job(s), {len(stage_lines(stg))} run(s), gres=gpu:{spec.gpus}, time={spec.time}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
