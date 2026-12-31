"""Shared definitions of the s22 run kit: heads, answers, stages, the lists of the jobs, the tag of each line.

Plain Python only, so that it imports on a login node without the environment of the jobs.

  python3 scripts/s22/s22_common.py --write-lists     writes scripts/s22/lists
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
# in front, so that a PYTHONPATH of the shell that names another worktree does not count
sys.path[:0] = [str(KIT_DIR), *(str(KIT_DIR.parent / name) for name in ("s19", "s18", "s21"))]
import s19_common as s19  # noqa: E402
import s21_common as s21  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
ANSWERS_DIR = KIT_DIR / "answers"
RESULTS_DIR = "results/s22"
DRY_RESULTS_DIR = "results/s22/dry"
REPLAY_SCRIPT = "scripts/s22/replay_heads.py"
TIME_SCRIPT = "scripts/s22/time_heads.py"
PROMPTS = 64
CONTROL = "qwen_1.5b"          # the name of the ordinary draft model in the files


# ---- heads ----

@dataclass(frozen=True)
class HeadFiles:
    target: str
    repository: str
    revision: str
    size: int               # bytes of model.safetensors
    sha256: str             # of model.safetensors
    config_sha256: str


def _heads() -> dict[str, HeadFiles]:
    """heads.txt, which fetch_heads.sh reads too"""
    rows = [line.split("\t") for line in (KIT_DIR / "heads.txt").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    return {row[0]: HeadFiles(*row[1:4], int(row[4]), *row[5:]) for row in rows}


HEADS = _heads()


def heads_of(target: str) -> list[str]:
    return [name for name, head in HEADS.items() if head.target == target]


def heads_dir() -> Path:
    """S22_HEADS, or a folder of the user on the scratch disk of the project."""
    named = os.environ.get("S22_HEADS")
    return Path(named) if named else Path("/scratch/pawsey1257") / os.environ.get("USER", "nobody") / "s22-heads"


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(handle)


def _digest(handle: io.BufferedReader) -> str:
    digest = hashlib.sha256()
    while part := handle.read(1 << 20):
        digest.update(part)
    return digest.hexdigest()


def head_problem(name: str, folder: Path) -> str | None:
    """None if the two files of a head are there and are the named ones."""
    head = HEADS[name]
    config, weights = folder / "config.json", folder / "model.safetensors"
    for path in (config, weights):
        if not path.is_file():
            return f"{path} is missing"
    if weights.stat().st_size != head.size:
        return f"{weights} has {weights.stat().st_size} bytes, {head.size} expected"
    for path, wanted in ((config, head.config_sha256), (weights, head.sha256)):
        if (found := sha256_of(path)) != wanted:
            return f"{path} has sha256 {found}, {wanted} expected"
    return None


# ---- recorded answers ----

ANSWERS_SHA256 = {
    "7b": "3a0b9424385466bd4ccb77fc43ed9e08329b7fada0663229a2880ae786000ec8",
    "14b": "a3b8e1d445f0e3b9898d92352c8eefbe1686cf0302dd95057ea1ab60cdfebafd",
    "32b": "e06211f36788b6342764756b4853468e3e5613499d595461fe583a2c765ef5be",
}


@dataclass(frozen=True)
class Answer:
    prompt: int
    prompt_tokens: int
    tokens: tuple[int, ...]


def read_answers(path: Path) -> list[Answer]:
    rows = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))
    return [Answer(int(r["prompt"]), int(r["prompt_tokens"]), tuple(map(int, r["token_ids"].split()))) for r in rows]


def recorded_answers(target: str, folder: Path = ANSWERS_DIR) -> list[Answer]:
    """The answers of the target to the 64 prompts, token by token, from an earlier run."""
    path = folder / f"answers_{target}.csv"
    if (found := sha256_of(path)) != ANSWERS_SHA256[target]:
        raise ValueError(f"{path.name} has sha256 {found}, {ANSWERS_SHA256[target]} expected")
    answers = read_answers(path)
    if [a.prompt for a in answers] != list(range(PROMPTS)) or not all(a.tokens for a in answers):
        raise ValueError(f"{path.name} does not hold {PROMPTS} answers")
    return answers


# ---- jobs ----

class Line(s19.Line):
    @property
    def tag(self) -> str:
        words, target = self.arguments.split(), self.value("--target")
        if self.script == REPLAY_SCRIPT:
            return f"replay_{target}"
        if self.script == TIME_SCRIPT:
            return f"pilot_{target}" if "--pilot" in words else f"times_{target}_job{self.value('--job')}"
        return ""

    @property
    def target(self) -> str:
        return self.value("--target")


@dataclass(frozen=True)
class Stage:
    lists: tuple[str, ...]  # one for each job
    gpus: int
    time: str               # limit of the job
    line_s: int             # limit of a run, in seconds
    gated: bool = False     # its jobs ask gate_s22.py before anything starts


FIRST_STAGE = "s22_first"
JOBS = (1, 2, 3)
STAGES = {
    FIRST_STAGE: Stage(("first.txt",), 6, "1:00:00", 3300),
    "s22_times": Stage(tuple(f"times_{job}.txt" for job in JOBS), 4, "0:55:00", 2400, gated=True),
}
PILOTS = ("pilot_7b", "pilot_32b")
TIMES_DEVICES = {1: ("0", "1", "2,3"), 2: ("2", "3", "0,1"), 3: ("1", "0", "2,3")}  # of 7B, 14B and 32B, so that they change


def _line(slot: int, devices: str, script: str, arguments: str) -> Line:
    return Line(slot, devices, script, arguments)


def job_lists() -> dict[str, list[Line]]:
    """Name of each list file and its lines. single_<tag>.txt holds one run alone, on the first GPUs of its job."""
    lists = {"first.txt": [_line(gpu, str(gpu), REPLAY_SCRIPT, f"--target {target}") for gpu, target in enumerate(("7b", "14b", "32b"))]
             + [_line(3, "3", TIME_SCRIPT, "--target 7b --pilot"), _line(4, "4,5", TIME_SCRIPT, "--target 32b --pilot")]}
    for job, devices in TIMES_DEVICES.items():
        lists[f"times_{job}.txt"] = sorted(
            (_line(int(gpus.split(",")[0]), gpus, TIME_SCRIPT, f"--target {target} --job {job}")
             for target, gpus in zip(("7b", "14b", "32b"), devices)), key=lambda line: line.slot)
    for line in [line for lines in list(lists.values()) for line in lines]:
        gpus = ",".join(str(i) for i in range(len(line.devices.split(","))))
        lists[f"single_{line.tag}.txt"] = [_line(0, gpus, line.script, line.arguments)]
    return lists


def stage_lines(stage: str) -> list[Line]:
    lists = job_lists()
    return [line for name in STAGES[stage].lists for line in lists[name]]


def stage_of(tag: str) -> str | None:
    return next((stage for stage in STAGES if any(line.tag == tag for line in stage_lines(stage))), None)


def lists_problems(folder: Path = LISTS_DIR) -> list[str]:
    expected, present = job_lists(), {path.name for path in folder.glob("*.txt")}
    problems = [f"list {name} is not in the kit" for name in sorted(set(expected) - present)]
    problems += [f"list {name} belongs to no job" for name in sorted(present - set(expected))]
    problems += [f"list {name} differs from s22_common.py" for name in sorted(present & set(expected))
                 if (folder / name).read_text(encoding="utf-8") != s19.list_text(expected[name])]
    return problems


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
