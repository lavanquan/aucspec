"""Shared definitions of the s19 run kit: the stages, the lists of the jobs, the loop settings, and the files of a run.

Plain Python only, so that it imports on a login node without the environment of the jobs. The targets, the prompts and
the state of the code are those of the s18 kit, which is imported from its folder and not changed.

  python3 scripts/s19/s19_common.py --write-lists     writes scripts/s19/lists/*.txt
"""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

STARTED = time.monotonic()  # of the process: the scripts of the kit import this module before anything that takes time
KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
if str(KIT_DIR.parent / "s18") not in sys.path:
    sys.path.append(str(KIT_DIR.parent / "s18"))  # behind this kit, since both have a preflight.py
import s18_common as sc  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
RESULTS_DIR = "results/s19"
ACCEPTED_CHECK_FILE = KIT_DIR / "accepted_check.txt"
PREDICTION_FILE = KIT_DIR / "prediction.txt"
CHECK_SCRIPT = "scripts/s19/check_timing.py"
DRAFT_SCRIPT = "scripts/s19/draft_timing.py"
LOOP_SCRIPT = "scripts/s19/placement_loop.py"

CONTEXTS = (300, 2000)
PROMPT_OF_A_QUESTION = {300: 114, 2000: 2000}  # tokens of a new question that is read beside other work
PROMPT_SET = "test split, seed 5200"            # drawn as in step_timing.py of the s18 kit
DRAFT_SHARE = 0.20                             # of the memory of the GPU, for the draft model beside the 7B target
LOOP_SHARES = {"7b": (0.70, 0.20), "14b": (0.70, 0.20), "32b": (0.75, 0.15)}  # target, draft GPU memory shares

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


# ---- closed-loop constants and prompts ----

LOOP_CLIENTS = (8, 16, 32, 64)
PILOT_SEED = 5200
MAIN_SEEDS = (5201, 5202, 5203, 5204, 5205)
LOOP_SEEDS = (PILOT_SEED, *MAIN_SEEDS)
LOOP_LIMIT = 512
LOOP_END_MS = 150_000.0
LOOP_WINDOW_MS = (30_000.0, 150_000.0)
LOOP_DEFAULT_MINUTES = 70.0
MAX_CACHED_NEW_PROMPT = 48  # chat template shared by all prompts is 46 tokens
PHI_7B_8_CENTER = 7.20
PHI_7B_8_TOLERANCE = 0.08   # +/- 8% in one run (rule D6 asks for 5% over five seeds)

POOL_TEST = 1319
POOL_TRAIN = 7473
POOL_TOTAL = 8792
POOL_SHUFFLE_SEED = 5200
PART_SIZE = 1728
PROMPTS_PER_CLIENT = {8: 216, 16: 108, 32: 54, 64: 22}
RESERVE_AT_64 = 320  # 64 * 22 + 320 = 1728

# sha256 (s8_common.prompt_catalog_sha256) of each disjoint 1,728-prompt part of GSM8K (test + train, shuffled with 5200)
POOL_PART_SHA256 = {
    5201: "1c28426a90fc679c5212dfd3d1045060fd5b2d2d5f494b8c7ab5d49f8680667a",
    5202: "94debca331df919379c504aeaf410940d087cd548fc399c54531757ebf503e55",
    5203: "c6b81a5b2895b486d2317e261c0cf384118a98f2eb1c37822309ab4b9029084b",
    5204: "9992384d8342a0ca353e369c9dbd9abbe32b9e3ed57fa3c9a1ee2d4a44db98ad",
    5205: "2fa6aead2bea29c57d5e9926a80aa19d3411ab65bf6d0cea4be3816f743149c5",
}

CLIENT_FIX_MS = 12.5
CLIENT_READ_FACTOR = 3.5


@dataclass(frozen=True)
class ClientProfile:
    name: str
    rtt_ms: float
    speed: float
    fix_ms: float = CLIENT_FIX_MS
    read_factor: float = CLIENT_READ_FACTOR


CLIENT_PROFILES = {
    "kind": ClientProfile("kind", rtt_ms=3.8, speed=147.0, fix_ms=CLIENT_FIX_MS, read_factor=CLIENT_READ_FACTOR),
    "ordinary": ClientProfile("ordinary", rtt_ms=34.6, speed=78.9, fix_ms=CLIENT_FIX_MS, read_factor=CLIENT_READ_FACTOR),
}


def device_read_ms(prompt_tokens: int, speed: float, factor: float = CLIENT_READ_FACTOR) -> float:
    """Time for a client device to read a prompt of prompt_tokens tokens, once per answer: 1000 P / (3.5 v) ms."""
    return 1000.0 * prompt_tokens / (factor * speed)


def client_draft_ms(drafts: int, speed: float, fix_ms: float = CLIENT_FIX_MS) -> float:
    """Device time for one round of drafting g tokens: fix + 1000 g / v ms."""
    return fix_ms + 1000.0 * drafts / speed


def part_seed(seed: int) -> int:
    """Seed whose prompt part this run uses. The pilot (5200) takes the part of seed 5205."""
    if seed not in LOOP_SEEDS:
        raise ValueError(f"seed must be in {LOOP_SEEDS}, got {seed}")
    return 5205 if seed == PILOT_SEED else seed


def part_slice(seed: int) -> slice:
    """Slice of the shuffled 8,792-prompt pool belonging to this seed."""
    j = part_seed(seed) - PILOT_SEED
    return slice(PART_SIZE * (j - 1), PART_SIZE * j)


def shuffled_pool(test_items: Sequence, train_items: Sequence) -> list:
    """Asserts the GSM8K split sizes, joins test + train, and shuffles once with Random(5200)."""
    if len(test_items) != POOL_TEST:
        raise ValueError(f"test split has {len(test_items)} questions, {POOL_TEST} expected")
    if len(train_items) != POOL_TRAIN:
        raise ValueError(f"train split has {len(train_items)} questions, {POOL_TRAIN} expected")
    pool = list(test_items) + list(train_items)
    if len(pool) != POOL_TOTAL:
        raise ValueError(f"pool has {len(pool)} questions, {POOL_TOTAL} expected")
    random.Random(POOL_SHUFFLE_SEED).shuffle(pool)
    return pool


def pool_part(test_items: Sequence, train_items: Sequence, seed: int) -> list:
    """The 1,728 prompts for this seed."""
    return shuffled_pool(test_items, train_items)[part_slice(seed)]


def arms_for(check: str, clients: int, client_kind: str, seed: int, all_arms: bool = False, *, arms_mode: str | None = None) -> list[str]:
    """Arms of a placement_loop.py run in their rotated order: seed 5200 + j starts at j mod len(arms)."""
    if arms_mode == "server_grid":
        base = ["server2", "server12"]
    elif check == "today" and not all_arms:
        base = ["none", "clients8"]
    else:
        base = ["none", "server4", "server8", "clients8", "clients12"]
        if client_kind == "kind" and clients in (8, 64):
            base.append("clients4")
    start = (seed - PILOT_SEED) % len(base)
    return base[start:] + base[:start]


def arm_spec(arm: str) -> tuple[str, int]:
    """(placement, drafts) for a drafted arm name such as server4 or clients12."""
    for placement in ("server", "clients"):
        if arm.startswith(placement) and arm[len(placement):].isdigit():
            return placement, int(arm[len(placement):])
    raise ValueError(f"unknown drafted arm {arm!r}")


# ---- files of a run ----

OK, PROBLEM, PROBLEM_CHECK, DRY_RUN = "OK", "PROBLEM", "PROBLEM CHECK", "DRY RUN "
TIMING_COLUMNS = ["context", "kind", "size", "drafts", "round", "repeat", "ms", "positions", "accepted", "add_ms", "engine_ms",
                  "stream_ms", "state_ms", "forward_ms", "loop_ms"]
DRAFT_COLUMNS = ["context", "kind", "size", "drafts", "block", "repeat", "ms", "add_ms", "first_ms", "rest_ms", "forward_ms"]
SAME_COLUMNS = ["context", "size", "drafts", "round", "answer", "place", "follow_token_id", "new_token_id"]
ROUND_COLUMNS = ["round", "clock_start_ms", "drafted_answers", "follow_ms", "draft_first_ms", "draft_rest_ms", "draft_steps",
                 "draft_billed", "checked", "new_questions", "step_ms", "stream_ms", "unbilled_ms", "drafts", "accepted",
                 "committed"]
ANSWER_COLUMNS = ["client_id", "answer", "sample_id", "reserve", "prompt_tokens", "device_read_ms", "arrival_ms", "read_round",
                  "first_draft_fits", "last_round", "tokens", "checks", "reason"]
CLIENT_COLUMNS = ["client_id", "rtt_ms", "draft_tokens_per_second", "draft_fixed_latency_ms", "read_speed_factor"]
NONE_FILES = ("steps.csv.gz", "tokens.csv.gz", "answers.csv.gz", "clients.csv", "gc.csv", "meta.json", "check.txt")
ARM_FILES = ("rounds.csv.gz", "tokens.csv.gz", "answers.csv.gz", "clients.csv", "gc.csv", "check.txt")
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


# Section 8 memory exception: 64 answers at context 2000 did not fit into memory on 32B
MOST_AT_2000 = re.compile(r"\w+ 64 with \d+ drafts at context 2000 has 0 rows, \d+ expected")


def only_most_at_2000(lines: Sequence[str]) -> bool:
    """Whether check.txt is a PROBLEM caused solely by the allowed Section 8 64-at-2000 memory exception."""
    if not lines or lines[0] != PROBLEM:
        return False
    reasons = [line for line in lines[1:] if line.strip() and not line.startswith("NOTE ")]
    return bool(reasons) and all(MOST_AT_2000.fullmatch(reason) for reason in reasons)


# ---- accepted_check.txt ----

@dataclass(frozen=True)
class AcceptedCheck:
    target: str
    check: str   # open | a | today
    none: str    # same_engine | own_process (K3)
    draft: str   # open_answers | new_requests (K4)


def accepted_specs(path: Path = ACCEPTED_CHECK_FILE) -> dict[str, AcceptedCheck]:
    """Parses accepted_check.txt (tab-separated with header `target check none draft`)."""
    if not path.exists():
        return {}
    found: dict[str, AcceptedCheck] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        words = raw.split()
        if not words or words[0] not in sc.TARGETS:
            continue
        if len(words) < 4:
            raise ValueError(f"{path.name}: expected 4 columns for {words[0]}, got {raw!r}")
        target, check, none_mode, draft_mode = words[:4]
        if check not in ("open", "a", "today"):
            raise ValueError(f"{path.name}: unknown check {check!r} for {target}")
        if none_mode not in ("same_engine", "own_process"):
            raise ValueError(f"{path.name}: unknown K3 none mode {none_mode!r} for {target}")
        if draft_mode not in ("open_answers", "new_requests"):
            raise ValueError(f"{path.name}: unknown K4 draft mode {draft_mode!r} for {target}")
        found[target] = AcceptedCheck(target, check, none_mode, draft_mode)
    return found


def accepted_checks(path: Path = ACCEPTED_CHECK_FILE) -> dict[str, str]:
    """target -> check that the later stages use, from lines that begin with these two words, e.g. `7b open`."""
    if not path.exists():
        return {}
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    return {words[0]: words[1] for words in lines if len(words) > 1 and words[0] in sc.TARGETS}


# ---- jobs ----

@dataclass(frozen=True)
class Line:
    slot: int
    devices: str
    script: str
    arguments: str

    def value(self, option: str) -> str:
        words = self.arguments.split()
        for index, word in enumerate(words[:-1]):
            if word == option:
                return words[index + 1]
        return ""

    @property
    def tag(self) -> str:
        if self.script == CHECK_SCRIPT:
            return f"check_{self.value('--target')}_{self.value('--check')}"
        if self.script == DRAFT_SCRIPT:
            return "draft"
        if self.script == LOOP_SCRIPT:
            return (f"loop_{self.value('--target')}_n{self.value('--clients')}_s{self.value('--seed')}"
                    f"_{self.value('--client')}_{self.value('--check')}")
        return ""

    @property
    def files(self) -> tuple[str, ...]:
        if self.script == LOOP_SCRIPT:
            arms = arms_for(self.value("--check"), int(self.value("--clients")), self.value("--client"),
                            int(self.value("--seed")), all_arms=self.value("--arms") == "all",
                            arms_mode=self.value("--arms") or None)
            expected = ["meta.json", "check.txt"]
            for arm in arms:
                expected.extend(f"{arm}/{name}" for name in (NONE_FILES if arm == "none" else ARM_FILES))
            return tuple(expected)
        agreement = self.value("--check") == "open" and "2000" in self.value("--contexts").split(",")
        return FILES[self.script] + (("matches.csv.gz",) if agreement else ())

    def text(self) -> str:
        return "\t".join((str(self.slot), self.devices, self.script, self.arguments))


@dataclass(frozen=True)
class Stage:
    lists: tuple[str, ...]        # one for each job
    gpus: int
    time: str
    needs: tuple[str, ...] = ()   # stages (or stage:job) of which every run must be OK
    job_gpus: tuple[int, ...] = ()
    job_times: tuple[str, ...] = ()
    line_timeouts: tuple[int, ...] = ()
    needs_accepted: tuple[str, ...] = ()
    needs_prediction: bool = False

    def gpus_of(self, job: int) -> int:
        return self.job_gpus[job - 1] if self.job_gpus else self.gpus

    def time_of(self, job: int) -> str:
        return self.job_times[job - 1] if self.job_times else self.time

    def timeout_of(self, job: int) -> int:
        return self.line_timeouts[job - 1] if self.line_timeouts else 2820


STAGES = {
    "s19_check": Stage(("check.txt",), 4, "0:50:00", line_timeouts=(2820,)),
    "s19_check7": Stage(("check7.txt",), 1, "0:50:00", line_timeouts=(2820,)),
    "s19_check14": Stage(("check14.txt",), 1, "0:50:00", line_timeouts=(2820,)),  # only if we ask for it
    "s19_pilot": Stage(("pilot.txt",), 2, "1:15:00", needs=("s19_check",), line_timeouts=(4320,),
                       needs_accepted=("7b", "14b")),
    "s19_loop": Stage(tuple(f"loop_{j}.txt" for j in range(1, 6)), 8, "1:15:00",
                      needs=("s19_check", "s19_pilot"), line_timeouts=(4320,) * 5,
                      needs_accepted=("7b", "14b"), needs_prediction=True),
    "s19_today": Stage(("today_16.txt", "today_64.txt"), 5, "0:30:00", needs=("s19_pilot",),
                       line_timeouts=(1620, 1620), needs_accepted=("7b",)),
    "s19_ordinary": Stage(("ordinary.txt",), 5, "0:50:00", needs=("s19_pilot",),
                          line_timeouts=(2820,), needs_accepted=("14b",)),
    "s19_context": Stage(("context_14b.txt", "context_32b.txt"), 2, "0:45:00", needs=("s19_check",),
                         job_gpus=(2, 3), job_times=("0:45:00", "0:50:00"), line_timeouts=(2520, 2820),
                         needs_accepted=("14b",)),
    "s19_32b_pilot": Stage(("pilot_32b.txt",), 2, "1:15:00", needs=("s19_context:2",),
                           line_timeouts=(4320,), needs_accepted=("32b",)),
    "s19_32b": Stage(tuple(f"loop_32b_{j}.txt" for j in range(1, 6)), 8, "1:15:00",
                     needs=("s19_32b_pilot",), line_timeouts=(4320,) * 5, needs_accepted=("32b",)),
}


def _loop_args(target: str, clients: int, seed: int, client: str, check: str, *, minutes: int | None = None,
               all_arms: bool = False) -> str:
    parts = [f"--target {target}", f"--clients {clients}", f"--seed {seed}", f"--client {client}", f"--check {check}"]
    if minutes is not None:
        parts.append(f"--minutes {minutes}")
    if all_arms and check == "today":
        parts.append("--arms all")
    return " ".join(parts)


def _check_timing_mode(accepted_check: str) -> str:
    """check_timing.py runs both today and repair A under --check today."""
    return "open" if accepted_check == "open" else "today"


def job_lists(accepted: Path = ACCEPTED_CHECK_FILE) -> dict[str, list[Line]]:
    """Name of each list file and its lines. Reads accepted_check.txt if present, else defaults to open."""
    chosen = accepted_checks(accepted)
    c7 = chosen.get("7b", "open")
    c14 = chosen.get("14b", "open")
    c32 = chosen.get("32b", "open")

    lists: dict[str, list[Line]] = {
        "check7.txt": [Line(0, "0", CHECK_SCRIPT, "--target 7b --check today --contexts 300")],
        "check14.txt": [Line(0, "0", CHECK_SCRIPT, "--target 14b --check today --contexts 300")],
        "check.txt": [
            Line(0, "0", CHECK_SCRIPT, "--target 7b --check today --contexts 300"),
            Line(1, "1", CHECK_SCRIPT, "--target 7b --check open --contexts 300"),
            Line(2, "2", DRAFT_SCRIPT, "--contexts 300,2000"),
            Line(3, "3", CHECK_SCRIPT, "--target 14b --check open --contexts 300"),
        ],
        "pilot.txt": [
            Line(0, "0", LOOP_SCRIPT, _loop_args("7b", 8, PILOT_SEED, "kind", c7, minutes=70, all_arms=True)),
            Line(1, "1", LOOP_SCRIPT, _loop_args("14b", 64, PILOT_SEED, "kind", c14, minutes=70, all_arms=True)),
        ],
        "today_16.txt": [
            Line(j - 1, str(j - 1), LOOP_SCRIPT, _loop_args("7b", 16, PILOT_SEED + j, "kind", "today", minutes=25))
            for j in range(1, 6)
        ],
        "today_64.txt": [
            Line(j - 1, str(j - 1), LOOP_SCRIPT, _loop_args("7b", 64, PILOT_SEED + j, "kind", "today", minutes=25))
            for j in range(1, 6)
        ],
        "ordinary.txt": [
            Line(j - 1, str(j - 1), LOOP_SCRIPT, _loop_args("14b", 64, PILOT_SEED + j, "ordinary", c14, minutes=45, all_arms=True))
            for j in range(1, 6)
        ],
        "context_14b.txt": [
            Line(0, "0,1", CHECK_SCRIPT, f"--target 14b --check {_check_timing_mode(c14)} --contexts 300,2000"),
        ],
        "context_32b.txt": [
            Line(0, "0,1,2", CHECK_SCRIPT, f"--target 32b --check {_check_timing_mode(c32)} --contexts 300,2000"),
        ],
        "pilot_32b.txt": [
            Line(0, "0,1", LOOP_SCRIPT, _loop_args("32b", 64, PILOT_SEED, "kind", c32, minutes=70, all_arms=True)),
        ],
    }

    cells = [(target, clients) for target in ("7b", "14b") for clients in LOOP_CLIENTS]
    for j in range(1, 6):
        seed = PILOT_SEED + j
        lines = []
        for place, (target, clients) in enumerate(cells):
            gpu = (place + j) % 8
            lines.append(Line(gpu, str(gpu), LOOP_SCRIPT,
                              _loop_args(target, clients, seed, "kind", c7 if target == "7b" else c14, minutes=70, all_arms=True)))
        lists[f"loop_{j}.txt"] = sorted(lines, key=lambda line: line.slot)

    pairs = ("0,1", "2,3", "4,5", "6,7")
    for j in range(1, 6):
        seed = PILOT_SEED + j
        lines = []
        for place, clients in enumerate(LOOP_CLIENTS):
            slot = (place + j) % 4
            lines.append(Line(slot, pairs[slot], LOOP_SCRIPT,
                              _loop_args("32b", clients, seed, "kind", c32, minutes=70, all_arms=True)))
        lists[f"loop_32b_{j}.txt"] = sorted(lines, key=lambda line: line.slot)

    return lists


def stage_lines(stage: str, job: int | None = None, accepted: Path = ACCEPTED_CHECK_FILE) -> list[Line]:
    names = STAGES[stage].lists if job is None else (STAGES[stage].lists[job - 1],)
    all_lists = job_lists(accepted)
    return [line for name in names for line in all_lists[name]]


def list_text(lines: list[Line]) -> str:
    return "".join(line.text() + "\n" for line in lines)


def write_lists(folder: Path = LISTS_DIR, accepted: Path = ACCEPTED_CHECK_FILE) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, lines in job_lists(accepted).items():
        (folder / name).write_text(list_text(lines), encoding="utf-8")


def _prediction_committed(prediction: Path, repo: Path) -> bool:
    """Whether prediction is tracked in git (if repo is a git worktree) and has no uncommitted changes."""
    if not (repo / ".git").exists():
        return True
    try:
        rel = str(prediction.resolve().relative_to(repo.resolve()))
    except ValueError:
        return True
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel], cwd=str(repo),
                             capture_output=True, text=True, check=False)
    if tracked.returncode != 0:
        return False
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=str(repo),
                           capture_output=True, text=True, check=False)
    return dirty.returncode == 0 and dirty.stdout.strip() == ""


def _check_run_candidates(needed_stage: str, tag: str, results: Path) -> list[Path]:
    """Candidate check.txt paths for a required run. For check stages (including s19_context), also searches
    S19_CHECK_RESULTS (colon-separated results/s19 folders from earlier worktrees) and allows s19_check7/s19_check14
    to satisfy their re-run tags."""
    roots = [results]
    if needed_stage in ("s19_check", "s19_check7", "s19_check14", "s19_context"):
        extra = os.environ.get("S19_CHECK_RESULTS", "")
        roots.extend(Path(entry) for entry in extra.split(os.pathsep) if entry)
    fallback_stages = {"check_7b_today": "s19_check7", "check_14b_today": "s19_check14"}
    paths: list[Path] = []
    for root in roots:
        paths.append(root / needed_stage / "runs" / tag / "check.txt")
        if needed_stage == "s19_check" and tag in fallback_stages:
            paths.append(root / fallback_stages[tag] / "runs" / tag / "check.txt")
    return paths


def needed_problems(stage: str, results: Path = REPO_ROOT / RESULTS_DIR, accepted: Path = ACCEPTED_CHECK_FILE,
                    prediction: Path = PREDICTION_FILE, repo: Path = REPO_ROOT) -> list[str]:
    """Runs of earlier stages and committed files that must be good before this stage. A check that failed the trial of its
    tokens stands in the way only if accepted_check.txt names it for this target."""
    spec = STAGES[stage]
    problems = []

    if spec.needs_accepted:
        if not accepted.exists():
            problems.append(f"{accepted.name} is absent")
        else:
            try:
                parsed = accepted_specs(accepted)
            except ValueError as exc:
                problems.append(str(exc))
                parsed = {}
            for target in spec.needs_accepted:
                if target not in parsed:
                    problems.append(f"{accepted.name} has no decision for {target}")
            if stage == "s19_today" and parsed.get("7b") and parsed["7b"].check == "today":
                problems.append("s19_today is dropped when 7b uses today's check")

    if spec.needs_prediction:
        if not prediction.exists() or not prediction.read_text(encoding="utf-8").strip():
            problems.append(f"{prediction.name} is absent (run score_placements.py --predict and commit it first)")
        elif not _prediction_committed(prediction, repo):
            problems.append(f"{prediction.name} is not committed")

    chosen = accepted_checks(accepted)
    for needed in spec.needs:
        if ":" in needed:
            needed_stage, job_str = needed.split(":", 1)
            lines = stage_lines(needed_stage, int(job_str), accepted)
        else:
            needed_stage = needed
            lines = stage_lines(needed_stage, None, accepted)
        for line in lines:
            candidates = _check_run_candidates(needed_stage, line.tag, results)
            primary = candidates[0]
            used = chosen.get(line.value("--target"))
            satisfied = False
            named_wrong = None
            for path in candidates:
                words = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
                wrong = wrong_checks(words[0]) if words else None
                if wrong is None:
                    if needed_stage == "s19_context" and line.value("--target") == "32b" and only_most_at_2000(words):
                        satisfied = True
                        break
                    continue
                if used in wrong:
                    named_wrong = path
                    continue
                satisfied = True
                break
            if not satisfied:
                if named_wrong is not None:
                    problems.append(f"{named_wrong} says that the check {used} is wrong, and accepted_check.txt names it")
                else:
                    problems.append(f"{primary} does not begin with {OK}")
    return problems


def lists_problems(folder: Path = LISTS_DIR, accepted: Path = ACCEPTED_CHECK_FILE) -> list[str]:
    expected = job_lists(accepted)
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
