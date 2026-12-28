"""Shared definitions of the s19 run kit: the stages, the lists of the jobs, and the files of a run.

Plain Python only, so that it imports on a login node without the environment of the jobs. The targets, the prompts and
the state of the code are those of the s18 kit, which is imported from its folder and not changed.

  python3 scripts/s19/s19_common.py --write-lists     writes scripts/s19/lists/*.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

STARTED = time.monotonic()  # of the process: the scripts of the kit import this module before anything that takes time
KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
if str(KIT_DIR.parent / "s18") not in sys.path:
    sys.path.append(str(KIT_DIR.parent / "s18"))  # behind this kit, since both have a preflight.py
import s18_common as sc  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s19"
CHECK_SCRIPT = "scripts/s19/check_timing.py"
DRAFT_SCRIPT = "scripts/s19/draft_timing.py"

CONTEXTS = (300, 2000)
PROMPT_OF_A_QUESTION = {300: 114, 2000: 2000}  # tokens of a new question that is read beside other work
PROMPT_SET = "test split, seed 5200"            # drawn as in step_timing.py of the s18 kit
DRAFT_SHARE = 0.20                             # of the memory of the GPU, for the draft model beside the 7B target


MORE_UNTIL_S = 2280  # 38 minutes; the launcher stops a line after 47


def time_is_short() -> bool:
    """Whether it is too late to begin a measurement that only makes a result sharper. A run that is stopped by the launcher does
    not count at all, so it must end by itself."""
    return time.monotonic() - STARTED > MORE_UNTIL_S


def without_path(name: str) -> str:
    """The last folder of an absolute path; other names of a model stay as they are."""
    return Path(name).name if Path(name).is_absolute() else name


def without_paths(arguments: dict) -> dict:
    """The arguments of an engine for meta.json. Each kit has another word for the model."""
    return {word: without_path(value) if isinstance(value, str) else value for word, value in arguments.items()}


def memory_share(target: str, contexts: list[int]) -> float:
    """64 answers of the 14B target at 2,000 tokens need more memory than the runs before gave it."""
    return 0.90 if target == "14b" and max(contexts) >= 2000 else sc.TARGETS[target].memory_share


# ---- files of a run ----

OK, PROBLEM, PROBLEM_CHECK, DRY_RUN = "OK", "PROBLEM", "PROBLEM CHECK", "DRY RUN "
TIMING_COLUMNS = ["context", "kind", "size", "drafts", "round", "repeat", "ms", "positions", "accepted", "add_ms", "engine_ms",
                  "stream_ms", "state_ms", "forward_ms", "loop_ms"]
DRAFT_COLUMNS = ["context", "kind", "size", "drafts", "block", "repeat", "ms", "add_ms", "first_ms", "rest_ms", "forward_ms"]
SAME_COLUMNS = ["context", "size", "drafts", "round", "answer", "place", "follow_token_id", "new_token_id"]
FILES = {
    CHECK_SCRIPT: ("timing.csv.gz", "tokens.csv.gz", "differences.csv.gz", "places.csv", "inputs.csv", "gc.csv", "meta.json",
                   "check.txt"),
    DRAFT_SCRIPT: ("timing.csv.gz", "inputs.csv", "same.csv.gz", "gc.csv", "meta.json", "check.txt"),
}
MAY_BE_EMPTY = ("differences.csv.gz", "gc.csv")


def write_check(folder: Path, problems: list[str], notes: list[str], dry_run: bool, wrong: dict[str, list[str]] | None = None) -> None:
    """wrong: name of a check that failed the trial of its tokens -> the reasons. If nothing else is wrong, the first line names
    these checks: the times of the others hold, so such a run is packed and read."""
    wrong = wrong or {}
    first = PROBLEM if problems else f"{PROBLEM_CHECK} {', '.join(sorted(wrong))}" if wrong else OK
    reasons = [reason for name in sorted(wrong) for reason in wrong[name]]
    lines = [DRY_RUN * dry_run + first, *problems, *reasons, *(f"NOTE {note}" for note in notes)]
    (folder / "check.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def wrong_checks(first_line: str) -> list[str] | None:
    """The checks that failed the trial of their tokens in a run that is good otherwise: [] for OK, None for a PROBLEM."""
    if first_line == OK:
        return []
    names = first_line.removeprefix(f"{PROBLEM_CHECK} ")
    return names.split(", ") if names != first_line and names else None


# ---- jobs ----

@dataclass(frozen=True)
class Line:
    slot: int
    devices: str
    script: str
    arguments: str

    def value(self, option: str) -> str:
        words = self.arguments.split()
        return dict(zip(words[::2], words[1::2])).get(option, "")

    @property
    def tag(self) -> str:
        return f"check_{self.value('--target')}_{self.value('--check')}" if self.script == CHECK_SCRIPT else "draft"

    @property
    def files(self) -> tuple[str, ...]:
        agreement = self.value("--check") == "open" and "2000" in self.value("--contexts").split(",")
        return FILES[self.script] + (("matches.csv.gz",) if agreement else ())

    def text(self) -> str:
        return "\t".join((str(self.slot), self.devices, self.script, self.arguments))


@dataclass(frozen=True)
class Stage:
    lists: tuple[str, ...]        # one for each job
    gpus: int
    time: str
    needs: tuple[str, ...] = ()   # stages of which every run must be OK


STAGES = {"s19_check": Stage(("check.txt",), 4, "0:50:00"),
          "s19_check7": Stage(("check7.txt",), 1, "0:50:00"),
          "s19_check14": Stage(("check14.txt",), 1, "0:50:00")}  # only if we ask for it


def job_lists() -> dict[str, list[Line]]:
    """Name of each list file and its lines."""
    return {"check7.txt": [Line(0, "0", CHECK_SCRIPT, "--target 7b --check today --contexts 300")],
            "check14.txt": [Line(0, "0", CHECK_SCRIPT, "--target 14b --check today --contexts 300")], "check.txt": [
        Line(0, "0", CHECK_SCRIPT, "--target 7b --check today --contexts 300"),
        Line(1, "1", CHECK_SCRIPT, "--target 7b --check open --contexts 300"),
        Line(2, "2", DRAFT_SCRIPT, "--contexts 300,2000"),
        Line(3, "3", CHECK_SCRIPT, "--target 14b --check open --contexts 300"),
    ]}


def stage_lines(stage: str, job: int | None = None) -> list[Line]:
    names = STAGES[stage].lists if job is None else (STAGES[stage].lists[job - 1],)
    return [line for name in names for line in job_lists()[name]]


def list_text(lines: list[Line]) -> str:
    return "".join(line.text() + "\n" for line in lines)


def write_lists(folder: Path = LISTS_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, lines in job_lists().items():
        (folder / name).write_text(list_text(lines), encoding="utf-8")


def accepted_checks(path: Path) -> dict[str, str]:
    """target -> check that the later stages use, from lines that begin with these two words, e.g. `7b open`."""
    if not path.exists():
        return {}
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    return {words[0]: words[1] for words in lines if len(words) > 1 and words[0] in sc.TARGETS}


def needed_problems(stage: str, results: Path = REPO_ROOT / RESULTS_DIR, accepted: Path = KIT_DIR / "accepted_check.txt") -> list[str]:
    """Runs of earlier stages that must be good before this stage. A check that failed the trial of its tokens stands in the way
    only if accepted_check.txt names it for this target."""
    problems = []
    for needed in STAGES[stage].needs:
        for line in stage_lines(needed):
            path = results / needed / "runs" / line.tag / "check.txt"
            words = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            wrong = wrong_checks(words[0]) if words else None
            if wrong is None:
                problems.append(f"{path} does not begin with {OK}")
            elif (used := accepted_checks(accepted).get(line.value("--target"))) in wrong:
                problems.append(f"{path} says that the check {used} is wrong, and accepted_check.txt names it")
    return problems


def lists_problems(folder: Path = LISTS_DIR) -> list[str]:
    expected = job_lists()
    present = {p.name for p in folder.glob("*.txt")}
    problems = [f"list {name} is not in the kit" for name in sorted(set(expected) - present)]
    problems += [f"list {name} belongs to no job" for name in sorted(present - set(expected))]
    problems += [f"list {name} differs from s19_common.py" for name in sorted(present & set(expected))
                 if (folder / name).read_text(encoding="utf-8") != list_text(expected[name])]
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-lists", action="store_true", required=True)
    ap.parse_args(argv)
    write_lists()
    return 0


if __name__ == "__main__":
    sys.exit(main())
