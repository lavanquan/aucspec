"""Shared definitions of the s21 run kit: the stages, the lists of the jobs, the tag of each line, and the state of a run.

Plain Python only, so that it imports on a login node without the environment of the jobs. The scripts that run are those of
scripts/s19. The tag of a line names its folder, its log and its meta file. Preflight, gate and package take it from here, and
a test compares it with the tag that scripts/s19/run_slots.sh gives.

  python3 scripts/s21/s21_common.py --write-lists     writes scripts/s21/lists/*.txt
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
# in front, so that a PYTHONPATH of the shell that names another worktree does not count
sys.path[:0] = [str(KIT_DIR.parent / "s19"), str(KIT_DIR.parent / "s18")]
import s19_common as s19  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s21"
DRY_RESULTS_DIR = "results/s21/dry"
OWN = "--target-process own"
GOOD, FAILED, NOT_ENDED, MISSING = "good", "failed", "did not end", "missing"


class Line(s19.Line):
    @property
    def tag(self) -> str:
        if self.script == s19.DRAFT_SCRIPT:
            return f"draft_{self.value('--name')}"
        return super().tag


@dataclass(frozen=True)
class Stage:
    lists: tuple[str, ...]  # one for each job
    gpus: int
    time: str               # limit of the job
    line_s: int             # limit of a line, in seconds
    gated: bool = False     # its jobs start only if every run of s21_first is good


STAGES = {
    "s21_first": Stage(("first.txt",), 4, "1:15:00", 4320),
    "s21_steps": Stage(tuple(f"steps_{job}.txt" for job in (1, 2, 3)), 8, "0:40:00", 2160),
    "s21_loop": Stage(tuple(f"loop_{job}.txt" for job in range(1, 6)), 8, "1:25:00", 4320, gated=True),
    "s21_ordinary": Stage(("ordinary.txt",), 5, "1:00:00", 2820, gated=True),
}

STEP_LINES = (
    "--target 7b --own-process none",
    "--target 14b --own-process none",
    "--target 7b --own-process target",
    "--target 14b --own-process target",
    "--target 14b --own-process draft",
    "--target 14b --own-process none --one-thread",
    "--target 14b --own-process none --eager-target",
    "--target 14b --own-process target --draft-share 0.15",
)
MORE_UNTIL = 27  # minutes; a line of s21_steps is stopped after 36


def job_lists() -> dict[str, list[Line]]:
    def moved(line: s19.Line) -> Line:
        return Line(line.slot, line.devices, line.script, f"{line.arguments} {OWN}")

    before = s19.job_lists()
    checks = [f"--target {target} --check open --contexts 300 {OWN}" for target in ("7b", "14b")]
    lists = {"first.txt": [Line(gpu, str(gpu), s19.CHECK_SCRIPT, arguments) for gpu, arguments in enumerate(checks)]
             + [Line(gpu, str(gpu), line.script, f"{line.arguments} {OWN}") for gpu, line in enumerate(before["pilot.txt"], 2)]}
    for job in (1, 2, 3):
        lines = []
        for number, arguments in enumerate(STEP_LINES, 1):
            gpu = (number - 1 + 3 * (job - 1)) % 8
            lines.append(Line(gpu, str(gpu), s19.DRAFT_SCRIPT,
                              f"--contexts 300 {arguments} --more-until {MORE_UNTIL} --name line{number}_job{job}"))
        lists[f"steps_{job}.txt"] = sorted(lines, key=lambda line: line.slot)
    for job in range(1, 6):
        lists[f"loop_{job}.txt"] = [moved(line) for line in before[f"loop_{job}.txt"]]
    lists["ordinary.txt"] = [moved(line) for line in before["ordinary.txt"]]
    return lists


def stage_lines(stage: str) -> list[Line]:
    lists = job_lists()
    return [line for name in STAGES[stage].lists for line in lists[name]]


def lists_problems(folder: Path = LISTS_DIR) -> list[str]:
    expected, present = job_lists(), {path.name for path in folder.glob("*.txt")}
    problems = [f"list {name} is not in the kit" for name in sorted(set(expected) - present)]
    problems += [f"list {name} belongs to no job" for name in sorted(present - set(expected))]
    problems += [f"list {name} differs from s21_common.py" for name in sorted(present & set(expected))
                 if (folder / name).read_text(encoding="utf-8") != s19.list_text(expected[name])]
    return problems


def first_line(run: Path) -> str | None:
    """Of check.txt. None: there is no such file."""
    try:
        lines = (run / "check.txt").read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return lines[0] if lines else ""


def exit_code(run: Path) -> str | None:
    """From the meta file beside the folder of the run. None: the run was started and did not end, or was not started."""
    try:
        lines = run.with_name(f"{run.name}.meta").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    return next((line.removeprefix("exit=") for line in lines if line.startswith("exit=")), None)


def output_of(run: Path) -> list[Path]:
    """What there is of a run: its folder, its log and its meta file."""
    return [path for path in (run, *(run.with_name(run.name + end) for end in (".log", ".meta"))) if path.exists()]


def state_of(run: Path, dry_run: bool = False) -> tuple[str, str]:
    """good, failed, did not end or missing, and what the run says itself."""
    if not output_of(run):
        return MISSING, "there is no output of it"
    code, first = exit_code(run), first_line(run)
    said = f"exit={code if code is not None else 'none'}, check.txt: {'absent' if first is None else first or 'empty'}"
    if code is None:
        return NOT_ENDED, said
    return (GOOD if code == "0" and first == s19.DRY_RUN * dry_run + s19.OK else FAILED), said


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-lists", action="store_true", required=True)
    ap.parse_args(argv)
    LISTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, lines in job_lists().items():
        (LISTS_DIR / name).write_text(s19.list_text(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
