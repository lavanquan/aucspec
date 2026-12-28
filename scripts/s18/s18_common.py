"""Shared definitions of the s18 run kit: the runs, their tags, clients and prompts, the job lists,
the values that a run compares itself with, the targets of the timings and the state of the code.

Plain Python only, so that it imports on a login node without the environment of the jobs.

  python3 scripts/s18/s18_common.py --write-lists     writes scripts/s18/lists/*.txt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import math
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "s8"))
import s8_common as kc  # noqa: E402

LISTS_DIR = KIT_DIR / "lists"
FIXED_CLIENTS_FILE = KIT_DIR / "clients_fixed.csv"
FIXED_CLIENTS_SHA256 = "1ec9afa1e2c9fa4b18d183c547a1a6abcf911d01cdb511cfdeeb759fd7b366b3"
RESULTS_DIR = "results/s18"
CONFIG = "configs/capacity_frontier_v2_screen.yaml"  # models, engine arguments and dataset of the earlier runs
MAX_CLIENTS = 128

NATURAL = "natural"
FIXED96 = "fixed96"
LIMITS = {NATURAL: 512, FIXED96: 96}
# split, number of prompts of the catalog
CATALOGS = {NATURAL: ("test", 1280), FIXED96: ("train", 7424)}
TRAIN_SHUFFLE = 42
# workload, number of clients -> prompts of one client
PROMPTS_PER_CLIENT = {
    (NATURAL, 8): 80, (NATURAL, 16): 80, (NATURAL, 40): 20, (NATURAL, 64): 20, (NATURAL, 128): 10,
    (FIXED96, 64): 116, (FIXED96, 128): 58,
}
PILOT_SEED = 5200
MAIN_JOBS = (1, 2, 3, 4, 5)
SEEDS = {
    **{(NATURAL, n): tuple(PILOT_SEED + k for k in (0, *MAIN_JOBS)) for n in (8, 16, 40, 64, 128)},
    (FIXED96, 64): tuple(4010 + k for k in (0, *MAIN_JOBS)),
    (FIXED96, 128): tuple(4020 + k for k in MAIN_JOBS),
}

# sha256 of the ordered prompt texts (s8_common.prompt_catalog_sha256) by split and shuffle seed
CATALOG_SHA256 = {
    ("test", 5200): "bb6838311be6b376a1f7490360833ab480351ea2c2a69c37fdff8ec3ac800a9c",
    ("test", 5201): "70919b9f21e23b1a4940fb341d1099f84a30a83379694dca542645d7d92bdcfd",
    ("test", 5202): "1ca0c58f3ea0a6e41e52b73c4c0a125cc83320c0436b6e2fca36cbb1e20334cd",
    ("test", 5203): "a6c170080f86c83c044f38d36f84dc4133219be9701308d51614c5007688bb64",
    ("test", 5204): "4fc9969269fd4e8af0d3eb09fa65f3f814d916d742099cb622d7609aeafa5e7f",
    ("test", 5205): "f7984308ae4713632665b5f090a394a9b30c184e0f4f57964a7ea252ec2bb74e",
    ("train", TRAIN_SHUFFLE): "9c202eb67e222886db4d18b0ae0543b0786a0711da195b6ec98ccc327beb5750",
}
# sum of the first 64 round trips and of all 128, in ms
ROUND_TRIP_SUMS = {
    FIXED96: (3506.708732, 6945.281637),
    5200: (3973.355853, 7831.525733),
    5201: (3275.206264, 6832.797503),
    5202: (3433.802739, 7141.125907),
    5203: (3512.712670, 7007.922718),
    5204: (3475.533135, 7272.808259),
    5205: (3830.540283, 7371.328437),
}


# ---- one run ----

@dataclass(frozen=True)
class Run:
    """One run of ordinary_decoding.py. seed: the seed of the clients and prompts of a natural run; for the runs
    with 96 tokens a label that changes nothing in the run."""
    workload: str
    clients: int
    seed: int

    def __post_init__(self) -> None:
        if self.seed not in SEEDS.get((self.workload, self.clients), ()):
            raise ValueError(f"no run {self.workload} with {self.clients} clients and seed {self.seed}")

    @property
    def tag(self) -> str:
        return f"ordinary_{self.workload}_n{self.clients}_s{self.seed}"

    @property
    def limit(self) -> int:
        return LIMITS[self.workload]

    @property
    def catalog(self) -> tuple[str, int, int]:
        """split, shuffle seed, number of prompts"""
        split, count = CATALOGS[self.workload]
        return split, self.seed if self.workload == NATURAL else TRAIN_SHUFFLE, count

    @property
    def arguments(self) -> str:
        return f"--workload {self.workload} --clients {self.clients} --seed {self.seed}"


def prompt_indices(run: Run, client: int) -> list[int]:
    """Catalog positions of the prompts of a client, in the order in which it asks them."""
    count = PROMPTS_PER_CLIENT[run.workload, run.clients]
    if not 0 <= client < run.clients:
        raise ValueError(f"client {client} of {run.clients}")
    return list(range(count * client, count * (client + 1)))


# ---- clients ----

def drawn(seed: int, count: int) -> list[kc.Client]:
    """The clients of a seed: the stream of s8_common.drawn_clients, continued behind its 64 clients."""
    rng = random.Random(f"clients {seed}")
    clients = []
    for _ in range(count):
        trip = rng.uniform(15.0, 100.0)
        speed = rng.uniform(20.0, 60.0)
        fixed = rng.uniform(5.0, 20.0)
        clients.append(kc.Client(rtt_ms=trip, fixed_ms=fixed, tokens_per_second=speed))
    return clients


def fixed_clients(path: Path = FIXED_CLIENTS_FILE) -> list[kc.Client]:
    """The 128 clients of the runs with 96 tokens."""
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != FIXED_CLIENTS_SHA256:
        raise ValueError(f"{path.name} is not the expected file (sha256)")
    rows = list(csv.DictReader(blob.decode("utf-8").splitlines()))
    if [int(r["client_id"]) for r in rows] != list(range(MAX_CLIENTS)):
        raise ValueError(f"{path.name}: client_id is not 0 to {MAX_CLIENTS - 1}")
    return [kc.Client(rtt_ms=float(r["rtt_ms"]), fixed_ms=float(r["draft_fixed_latency_ms"]),
                      tokens_per_second=float(r["draft_tokens_per_second"])) for r in rows]


def all_clients(run: Run) -> list[kc.Client]:
    """The 128 clients that a run takes its first ones from."""
    return drawn(run.seed, MAX_CLIENTS) if run.workload == NATURAL else fixed_clients()


def clients_problem(run: Run, clients: list[kc.Client]) -> str | None:
    """None if the round trips have the expected sums over the first 64 and over all 128 clients."""
    expected = ROUND_TRIP_SUMS[run.seed if run.workload == NATURAL else FIXED96]
    if len(clients) != MAX_CLIENTS:
        return f"{len(clients)} clients, {MAX_CLIENTS} expected"
    for count, value in zip((64, MAX_CLIENTS), expected):
        found = math.fsum(c.rtt_ms for c in clients[:count])
        if abs(found - value) > 1e-6:
            return f"the round trips of the first {count} clients sum to {found:.6f} ms, expected {value:.6f}"
    return None


def catalog_problem(run: Run, prompts: list[str]) -> str | None:
    """None if the prompts are the expected catalog, in the expected order."""
    split, seed, count = run.catalog
    if len(prompts) != count:
        return f"catalog {split} with shuffle seed {seed} has {len(prompts)} prompts, {count} expected"
    found = kc.prompt_catalog_sha256(prompts)
    if found != CATALOG_SHA256[split, seed]:
        return f"catalog {split} with shuffle seed {seed} has sha256 {found}, expected {CATALOG_SHA256[split, seed]}"
    return None


# ---- targets of the timings ----

@dataclass(frozen=True)
class Target:
    models: tuple[str, ...]  # repository names or folders, in the order in which they are looked for
    dies: int
    memory_share: float


TARGETS = {
    "7b": Target(("Qwen/Qwen2.5-7B-Instruct",), 1, 0.70),
    "14b": Target(("/software/projects/pawsey1257/quanla/specplan-models/huggingface/Qwen2.5-14B-Instruct",), 1, 0.70),
    "32b": Target(("Qwen/Qwen2.5-32B-Instruct",
                   "/software/projects/pawsey1257/quanla/specplan-models/huggingface/Qwen2.5-32B-Instruct",
                   "/scratch/pawsey1257/quanla/models/Qwen2.5-32B-Instruct"), 2, 0.80),
}
DRAFT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _weights_problem(model: str, cache: str | None) -> str | None:
    """scripts/s8/preflight.py has the same file name as the one of this kit, so it is loaded by its path."""
    path = REPO_ROOT / "scripts" / "s8" / "preflight.py"
    if "s8_preflight" not in sys.modules:
        spec = importlib.util.spec_from_file_location("s8_preflight", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["s8_preflight"] = module
    return sys.modules["s8_preflight"].weights_problem(model, cache)


def find_weights(models: tuple[str, ...], cache: str | None) -> tuple[str, Path] | list[str]:
    """The first of the models whose files are all there, with their folder; else what is missing for each one."""
    problems = []
    for model in models:
        problem = _weights_problem(model, cache)
        if problem is None:
            folder = REPO_ROOT / model  # an absolute path stays as it is
            if not folder.is_dir():
                repo = Path(cache) / ("models--" + model.replace("/", "--"))
                folder = repo / "snapshots" / (repo / "refs" / "main").read_text(encoding="utf-8").strip()
            return model, folder
        problems.append(problem)
    return problems


# ---- jobs ----

ORDINARY_SCRIPT = "scripts/s18/ordinary_decoding.py"
TIMING_SCRIPT = "scripts/s18/step_timing.py"
SLOT_DEVICES = ("0", "2", "4", "6")
STAGES = {
    "s18_first": ("first.txt",),
    "s18_ordinary": tuple(f"ordinary_{k}.txt" for k in MAIN_JOBS),
    "s18_timing": ("timing.txt",),
    "s18_32b": ("timing_32b.txt",),
}
PILOT_RUNS = (Run(NATURAL, 128, PILOT_SEED), Run(FIXED96, 64, 4010))


@dataclass(frozen=True)
class Line:
    slot: int
    devices: str
    script: str
    arguments: str

    @property
    def tag(self) -> str:
        words = self.arguments.split()
        value = dict(zip(words[::2], words[1::2]))
        if self.script == TIMING_SCRIPT:
            return f"timing_{value['--target']}"
        return Run(value["--workload"], int(value["--clients"]), int(value["--seed"])).tag

    def text(self) -> str:
        return "\t".join((str(self.slot), self.devices, self.script, self.arguments))


def main_runs(job: int) -> list[Run]:
    natural, few, many = PILOT_SEED + job, 4010 + job, 4020 + job
    return [Run(NATURAL, 128, natural), Run(FIXED96, 128, many), Run(NATURAL, 64, natural), Run(FIXED96, 64, few),
            Run(NATURAL, 40, natural), Run(NATURAL, 16, natural), Run(NATURAL, 8, natural)]


def main_lines(job: int) -> list[Line]:
    """Run j of the job goes to slot (j + job) mod 4, so that no cell stays on one die in all jobs."""
    lines = []
    for place, run in enumerate(main_runs(job)):
        slot = (place + job) % len(SLOT_DEVICES)
        lines.append(Line(slot, SLOT_DEVICES[slot], ORDINARY_SCRIPT, run.arguments))
    return lines


def job_lists() -> dict[str, list[Line]]:
    """Name of each list file and its lines."""
    timing = [Line(1, "2,3", TIMING_SCRIPT, "--target 7b --contexts 300,2000,4000"),
              Line(2, "4,5", TIMING_SCRIPT, "--target 14b --contexts 300")]
    pilot = [Line(0, "0", ORDINARY_SCRIPT, run.arguments) for run in PILOT_RUNS]
    lists = {f"ordinary_{k}.txt": main_lines(k) for k in MAIN_JOBS}
    lists["first.txt"] = pilot + timing
    lists["timing.txt"] = timing
    lists["timing_32b.txt"] = [Line(0, "0,1,2", TIMING_SCRIPT, "--target 32b --contexts 300")]
    return lists


def list_text(lines: list[Line]) -> str:
    return "".join(line.text() + "\n" for line in lines)


def write_lists(folder: Path = LISTS_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, lines in job_lists().items():
        (folder / name).write_text(list_text(lines), encoding="utf-8")


def lists_problems(folder: Path = LISTS_DIR) -> list[str]:
    expected = job_lists()
    present = {p.name for p in folder.glob("*.txt")}
    problems = [f"list {name} is not in the kit" for name in sorted(set(expected) - present)]
    problems += [f"list {name} belongs to no job" for name in sorted(present - set(expected))]
    problems += [f"list {name} differs from s18_common.py" for name in sorted(present & set(expected))
                 if (folder / name).read_text(encoding="utf-8") != list_text(expected[name])]
    return problems


# ---- state of the code ----

def _git(repo: Path, *words: str) -> str | None:
    r = subprocess.run(["git", *words], cwd=str(repo), capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def git_commit(repo: Path = REPO_ROOT) -> str | None:
    """The commit of the worktree, None if git does not name one."""
    return _git(repo, "rev-parse", "HEAD") or None


def git_tree_clean(repo: Path = REPO_ROOT) -> bool | None:
    """True if nothing outside results/ is changed or untracked; None if git fails."""
    status = _git(repo, "status", "--short", "--", ".", ":(exclude)results")
    return None if status is None else status == ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-lists", action="store_true", required=True)
    ap.parse_args(argv)
    write_lists()
    return 0


if __name__ == "__main__":
    sys.exit(main())
