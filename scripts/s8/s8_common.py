"""Shared definitions of the s8 run kit: stage table, list files, run tags,
the run layout and the hash of an ordered prompt catalog.

Used by preflight.py, package_runs.py and agreement_by_position.py. Plain
Python plus PyYAML only, so that it imports on a login node.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
STAGES_FILE = KIT_DIR / "stages.txt"
LISTS_DIR = KIT_DIR / "lists"
REFERENCE_FILE = KIT_DIR / "reference" / "arm_lines_2026-12-09.txt"
RESULTS_DIR = "results/s8"
# The kit writes its own output (job files, logs, runs) under RESULTS_DIR inside the repository,
# untracked. The clean-tree check leaves out that path and nothing else, so that a stray change or
# an untracked module anywhere else still shows. seq_slots_s8.sh uses the same pathspec.
STATUS_PATHSPEC = ("--", ".", f":(exclude){RESULTS_DIR}")

MODES = ("native", "fanout", "agreement")

# Per-client requirement x by number of clients N, the same for every arm.
X_BY_N = {8: 12.0, 16: 12.0, 32: 11.0, 48: 10.0, 56: 9.5, 64: 9.0, 96: 7.0, 128: 5.0}

# Prompt catalog: GSM8K train, nested blocks of questions_per_client prompts.
# Both layouts use the same first 7424 prompts.
SPLIT = "train"
LAYOUT_SMALL = {"questions_per_client": 116, "population_n_max": 64}   # N <= 64
LAYOUT_LARGE = {"questions_per_client": 58, "population_n_max": 128}   # 64 < N <= 128
MAX_NEW_TOKENS = 96
WINDOW = {"warmup_seconds": 30.0, "measurement_seconds": 120.0}
SMOKE_WINDOW = {"warmup_seconds": 15.0, "measurement_seconds": 60.0}
DEPTHS_DEFAULT = list(range(5))
DEPTHS_WIDE = list(range(13))
TAILS = (5, 8, 9, 16)
# Stages whose every run has the shortest tail its depth set allows, largest depth + 1.
TIGHT_STAGES = ("depthpair_tight", "depthloads_tight", "pair2_batchtime", "slower_devices")

# agreement_by_position.py runs: split -> number of prompts, and the response length
AGREEMENT_PROMPTS = {"train": 7424, "test": 1280}
AGREEMENT_MAX_TOKENS = 192

# Emulated devices: the drafting speed of a client is drawn uniformly from this range, in tokens/s. It is the range of
# 9 December and of the population file, and the simulator's default.
STANDARD_DEVICES = (20.0, 60.0)


def slower_devices(factor: float) -> dict[str, object]:
    """Both ends of the range divided by the factor: every client then drafts slower by exactly this factor."""
    return {"clients.draft_tokens_per_second_range": [speed / factor for speed in STANDARD_DEVICES]}


# The second model pair, Llama-3.1-8B-Instruct with Llama-3.2-1B-Instruct: plain Hugging Face folders on the cluster,
# which are not in HF_HUB_CACHE. The same two paths are in configs/pair2.yaml.
PAIR2_FOLDER = "/software/projects/pawsey1257/quanla/specplan-models/huggingface"

# A word in the tag, between the tail and the seed, stands for exact settings of the run YAML that are not
# those of 9 December. depth is the depth in the tag. No other value passes preflight.
VARIANTS = {
    "pair2": lambda depth: {
        "models.target": f"{PAIR2_FOLDER}/Meta-Llama-3.1-8B-Instruct",
        "models.draft": f"{PAIR2_FOLDER}/Llama-3.2-1B-Instruct",
        "verification_batching.max_batch_size": 20,
        "verification_batching.verify_token_budget": 20 * (depth + 1)},
    "max128": lambda depth: {"verification_batching.max_batch_size": 128},
    "slow1.5": lambda depth: slower_devices(1.5),
    "slow2": lambda depth: slower_devices(2),
}
# The only tags that a stage with words in its tags may hold. Every other stage refuses every word. The word pair2,
# and with it the second model pair, is in every tag of the stages pair2_* and in no other.
STAGE_TAGS = {
    "pair2_agreement": {"agreement_train_pair2"},
    "pair2_batchtime": {f"native_static_{arm}_pair2_s{seed}" for seed in (1, 2) for arm in (
        "depth4_n8_tail5", "depth4_n48_tail5", "depth4_n96_tail5", "depth8_n96_tail9")},
    "slower_devices": {f"native_static_{arm}_s{seed}" for seed in (1, 2, 3) for arm in (
        "depth4_n16_tail5_max128", "depth8_n16_tail9_max128", "depth4_n16_tail5_max128_slow2",
        "depth8_n16_tail9_max128_slow2", "depth4_n128_tail5_max128_slow2", "depth8_n128_tail9_max128_slow2")},
}
# Config file of an agreement run, by the word in its tag
AGREEMENT_CONFIGS = {None: "configs/capacity_frontier_v2_screen.yaml", "pair2": "scripts/s8/configs/pair2.yaml"}

_WORDS = "|".join(map(re.escape, VARIANTS))
TAG_RE = re.compile(
    r"^(?P<mode>native|fanout)_(?:static_depth(?P<depth>\d+)|(?P<lift>lift))"
    r"_n(?P<n>\d+)(?:_tail(?P<tail>\d+))?(?P<words>(?:_(?:" + _WORDS + r"))*)"
    r"_s(?P<seed>\d+)(?P<repeat>_repeat)?$"
)
AGREEMENT_TAG_RE = re.compile(r"^agreement_(?P<split>train|test)(?:_(?P<word>"
                              + "|".join(re.escape(w) for w in AGREEMENT_CONFIGS if w) + r"))?$")


@dataclass(frozen=True)
class Job:
    stage: str
    job: str
    mode: str
    time: str
    gate: str
    list_a: str
    list_b: str | None


def tag_words(m: re.Match) -> list[str]:
    """The VARIANTS words of a TAG_RE match, in order."""
    return [w for w in m["words"].split("_") if w]


def layout_for_n(n: int) -> dict[str, int]:
    if n <= LAYOUT_SMALL["population_n_max"]:
        return dict(LAYOUT_SMALL)
    if n <= LAYOUT_LARGE["population_n_max"]:
        return dict(LAYOUT_LARGE)
    raise ValueError(f"no layout for N = {n}")


def read_stages(path: Path = STAGES_FILE) -> list[Job]:
    jobs = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 7:
            raise ValueError(f"{path}:{number}: expected 7 fields, got {len(parts)}")
        stage, job, mode, time, gate, list_a, list_b = parts
        if mode not in MODES:
            raise ValueError(f"{path}:{number}: unknown mode {mode!r}")
        if gate not in ("open", "go"):
            raise ValueError(f"{path}:{number}: gate must be open or go, got {gate!r}")
        if not re.fullmatch(r"\d{1,2}:\d{2}:\d{2}", time):
            raise ValueError(f"{path}:{number}: bad time {time!r}")
        jobs.append(Job(stage, job, mode, time, gate, list_a, None if list_b == "-" else list_b))
    keys = [(j.stage, j.job) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: a (stage, job) pair appears twice")
    return jobs


def read_list(path: Path) -> list[str]:
    """Argument lines of a list file, as seq_slots_s8.sh reads them."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        lines.append(raw.strip())
    return lines


def split_words(line: str) -> list[str]:
    """Word splitting of an unquoted $line in bash with globbing off."""
    if any(ch in line for ch in "'\"\\$`;|&<>*?"):
        raise ValueError(f"list lines may not contain quotes, $, ` or shell operators: {line!r}")
    return line.split()


def option_values(words: list[str], name: str) -> list[str]:
    return [words[i + 1] for i, w in enumerate(words[:-1]) if w == name]


def tag_of(words: list[str]) -> str:
    tags = option_values(words, "--tag")
    if len(tags) != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]+", tags[0]):
        raise ValueError("every list line needs exactly one --tag made of letters, digits, _ . -")
    return tags[0]


def strip_out_dir(common: str) -> str:
    """The COMMON strings end in '--out-dir $O'; the kit sets its own out-dir per run."""
    text = common.replace("--out-dir $O", " ").strip()
    if "$" in text or "--out-dir" in text:
        raise ValueError(f"unexpected out-dir or variable left in COMMON: {text!r}")
    return " ".join(text.split())


def read_reference(path: Path = REFERENCE_FILE) -> dict[str, list[str]]:
    entries: dict[str, list[str]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        key, sep, value = raw.partition("\t")
        if not sep:
            raise ValueError(f"{path}: line without a tab: {raw[:60]!r}")
        entries.setdefault(key, []).append(value)
    return entries


def prompt_catalog_sha256(prompts: list[str]) -> str:
    """sha256 of the ordered prompt texts: the UTF-8 JSON array of the texts,
    with ensure_ascii=False and no spaces."""
    blob = json.dumps(list(prompts), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def catalog_index(sample_id: str) -> int:
    """Position of a GSM8K prompt in the shuffled split ('gsm8k-<split>-<index>')."""
    head, _, tail = str(sample_id).rpartition("-")
    if not head or not tail.isdigit():
        raise ValueError(f"unexpected sample_id {sample_id!r}")
    return int(tail)


def git_tree_clean(repo: Path) -> bool | str:
    """True if `git status --short` outside RESULTS_DIR is empty; 'unknown' if git fails."""
    r = subprocess.run(["git", "status", "--short", *STATUS_PATHSPEC], cwd=str(repo),
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        return "unknown"
    return r.stdout.strip() == ""
