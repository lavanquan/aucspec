"""Write the list files of the stages in kc.PLANS, in an order that is balanced over the seeds.

A stage is given by its arms at every load, its seeds and the job of every seed. The runs of a job go into two slots of four GPUs that
run side by side. The order keeps these rules:

* Every run of a seed is in the job of the seed, and in each slot the seeds follow each other. A job that dies loses the last seeds only.
* The planned times of the two slots of a job differ by at most the longest run of the job.
* No arm runs in both slots at the same time, by the planned times. The same place in kc.Plan.arms is the same arm at every load.
* Over the seeds, each arm at each load is equally often in each slot, with a difference of one at most.
* The runs of a seed with a longer window (kc.LONG_WORDS) are divided between the two slots, with a difference of one at most.
* As far as the rules above allow: each arm at each load has many places in the order of its seed, and each two arms run side by side
  for about the same time. So no arm has the better hour or the better companion.

The order is found by a search that draws from random.Random(seed).random() only, so every version of Python finds the same one. If it
keeps a rule of the first five not, no list is written. A stage whose runs are not compared can give its order by hand (kc.Plan.order).
An arm that stands at two places of a load is run once (kc.Plan.places).

It also writes the config files with the clients and prompts of a seed, scripts/s8/configs/drawn_<seed>.yaml, for the runs with the word
kc.DRAWN.

Run, after a change of kc.PLANS:
    bash scripts/s8/python_env_s8.sh scripts/s8/balanced_lists.py     # or any Python from 3.10 on
"""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s12_lists  # noqa: E402
import s8_common as kc  # noqa: E402

STEPS, RESTARTS = 4000, 6
HARD = 1000.0   # cost of one break of a rule that must hold
Run = tuple[int, int]                 # load, place of the arm in Plan.arms
Block = tuple[list[Run], list[Run]]   # the runs of one seed in slot A and in slot B


class NoOrder(ValueError):
    """The search found no order that keeps the rules."""


def _timeline(plan: kc.Plan, blocks: list[Block], slot: int) -> list[tuple[float, float, int]]:
    """(start, end, arm) of the runs of one slot of a job, in planned minutes."""
    out, now = [], 0.0
    for block in blocks:
        for n, k in block[slot]:
            end = now + plan.arms[n][k].minutes
            out.append((now, end, k))
            now = end
    return out


def _side_by_side(plan: kc.Plan, blocks: list[Block]) -> tuple[dict[tuple[int, int], float], float]:
    """({two arms: minutes side by side}, difference of the two slots in minutes) of one job."""
    a, b = (_timeline(plan, blocks, slot) for slot in (0, 1))
    pairs: dict[tuple[int, int], float] = {}
    i = j = 0
    while i < len(a) and j < len(b):
        shared = min(a[i][1], b[j][1]) - max(a[i][0], b[j][0])
        if shared > 0:
            pair = (min(a[i][2], b[j][2]), max(a[i][2], b[j][2]))
            pairs[pair] = pairs.get(pair, 0.0) + shared
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return pairs, abs((a[-1][1] if a else 0.0) - (b[-1][1] if b else 0.0))


def _long_runs_apart(plan: kc.Plan, block: Block) -> int:
    """Difference of the numbers of runs with a longer window in the two slots."""
    a, b = (sum(bool(set(kc.LONG_WORDS) & set(plan.arms[n][k].words)) for n, k in slot) for slot in block)
    return abs(a - b)


def broken_rules(plan: kc.Plan, jobs: dict[str, list[Block]]) -> list[str]:
    """The rules of the first five that an order does not keep."""
    found = []
    everything = sorted((n, k) for n in plan.arms for k in plan.places(n))
    in_a = dict.fromkeys(everything, 0)
    longest = max(arm.minutes for arms in plan.arms.values() for arm in arms)
    for job, blocks in jobs.items():
        for seed, block in zip(plan.job_seeds[job], blocks, strict=True):
            if sorted(block[0] + block[1]) != everything:
                found.append(f"seed {seed} does not have every run once")
            if _long_runs_apart(plan, block) > 1:
                found.append(f"the long runs of seed {seed} are not divided between the slots")
            for run in block[0]:
                in_a[run] += 1
        pairs, difference = _side_by_side(plan, blocks)
        if difference > longest + 1e-6:
            found.append(f"the slots of job {job} differ by {difference:.0f} min")
        found += [f"arm {a} runs in both slots of job {job} together for {minutes:.0f} min" for (a, b), minutes in pairs.items()
                  if a == b and minutes > 1e-6]
    seeds = sum(map(len, plan.job_seeds.values()))
    return found + [f"the run {run} is {count} times of {seeds} in slot A" for run, count in in_a.items() if abs(2 * count - seeds) > 1]


def _cost(plan: kc.Plan, jobs: dict[str, list[Block]], seeds: int, longest: float) -> float:
    cost, in_a, places, together = 0.0, {}, {}, {}
    for blocks in jobs.values():
        pairs, difference = _side_by_side(plan, blocks)
        cost += HARD * max(0.0, difference - longest) / longest + difference / longest
        for (a, b), minutes in pairs.items():
            if a == b:
                cost += HARD * (1.0 + minutes / longest)
            together[a, b] = together.get((a, b), 0.0) + minutes
        for block in blocks:
            cost += HARD * max(0, _long_runs_apart(plan, block) - 1)
            for slot in (0, 1):
                for place, run in enumerate(block[slot]):
                    in_a[run] = in_a.get(run, 0) + (slot == 0)
                    places.setdefault(run, set()).add(place)
    cost += HARD * sum(max(0, abs(2 * count - seeds) - 1) for count in in_a.values())
    most = min(seeds, max(len(slot) for blocks in jobs.values() for block in blocks for slot in block))
    cost += 5.0 * sum(max(0, most - len(found)) for found in places.values())
    arms = max(map(len, plan.arms.values()))
    if arms > 2:   # with two arms there is only one pair
        times = [together.get(pair, 0.0) / longest for pair in itertools.combinations(range(arms), 2)]
        mean = sum(times) / len(times)
        cost += sum((t - mean) ** 2 for t in times)
    return cost


def balanced_order(plan: kc.Plan, search_seed: int = 1) -> dict[str, list[Block]]:
    """job -> one block per seed."""
    if plan.order is not None:
        jobs = {job: [tuple(map(list, plan.order[::-1] if k % 2 else plan.order)) for k in range(len(seeds))] for job, seeds in plan.job_seeds.items()}
        broken = [rule for rule in broken_rules(plan, jobs) if "every run once" in rule]
        if broken:
            raise NoOrder("; ".join(broken))
        return jobs
    draw = random.Random(search_seed).random

    def below(k: int) -> int:
        return int(draw() * k)
    runs = [(n, k) for n in plan.arms for k in plan.places(n)]
    seeds = sum(map(len, plan.job_seeds.values()))
    longest = max(arm.minutes for arms in plan.arms.values() for arm in arms)
    best: tuple[float, dict[str, list[Block]]] | None = None
    for _ in range(RESTARTS):
        jobs = {}
        for job, job_seeds in plan.job_seeds.items():
            jobs[job] = []
            for _ in job_seeds:
                rest = list(runs)
                mixed = [rest.pop(below(len(rest))) for _ in runs]
                half = len(mixed) // 2 + (below(2) if len(mixed) % 2 else 0)
                jobs[job].append((mixed[:half], mixed[half:]))
        blocks = [block for job_blocks in jobs.values() for block in job_blocks]
        cost = _cost(plan, jobs, seeds, longest)
        for _ in range(STEPS):
            block = blocks[below(len(blocks))]
            old = (list(block[0]), list(block[1]))
            source, target = below(2), below(2)
            if not block[source]:
                continue
            i = below(len(block[source]))
            if draw() < 0.7 and block[target]:   # two runs change places
                j = below(len(block[target]))
                block[source][i], block[target][j] = block[target][j], block[source][i]
            else:                                # one run moves
                run = block[source].pop(i)
                block[target].insert(below(len(block[target]) + 1), run)
            new = _cost(plan, jobs, seeds, longest)
            if new <= cost:
                cost = new
            else:
                block[0][:], block[1][:] = old
        if best is None or cost < best[0]:
            best = (cost, jobs)
    broken = broken_rules(plan, best[1])
    if broken:
        raise NoOrder("; ".join(broken))
    return best[1]


def stage_lists(reference: dict[str, list[str]], stage: str, plan: kc.Plan) -> dict[str, str]:
    """File name -> content. The lists of a stage with a setting that is not chosen yet hold no run."""
    if plan.unset:
        text = f"# No runs yet. Not chosen in NATURAL_SETTINGS of s8_common.py: {', '.join(plan.unset)}\n"
        return {f"{stage}_{job}{name}.txt": text for job in plan.job_seeds for name in "AB"}
    return {f"{stage}_{job}{name}.txt": "".join(s12_lists.format_line(reference, stage, n, plan.arms[n][k], seed) + "\n"
                                               for seed, block in zip(plan.job_seeds[job], blocks, strict=True) for n, k in block[slot])
            for job, blocks in balanced_order(plan).items() for slot, name in enumerate("AB")}


def all_lists(reference_file: Path = kc.PAPER_REFERENCE_FILE) -> dict[str, str]:
    reference = kc.read_reference(reference_file)
    return {name: content for stage, plan in kc.PLANS.items() for name, content in stage_lists(reference, stage, plan).items()}


def drawn_configs() -> dict[str, str]:
    """File name -> content: one config file for each seed whose runs have the word kc.DRAWN, also for the stages of kc.NATURAL_STAGES
    whose settings are not chosen yet."""
    seeds = sorted({int(tag.rsplit("_s", 1)[1]) for runs in kc.PLANNED_RUNS.values() for tag, (_, arm) in runs.items() if kc.DRAWN in arm.words}
                   | {seed for stage in kc.NATURAL_STAGES for job in kc.JOB_SEEDS[stage].values() for seed in job})
    out = {}
    for seed in seeds:
        cfg = yaml.safe_load((kc.REPO_ROOT / kc.BASE_CONFIG).read_text(encoding="utf-8"))
        for key, value in kc.drawn_settings(seed).items():
            *parents, leaf = key.split(".")
            node = cfg
            for name in parents:
                node = node.setdefault(name, {})
            node[leaf] = value
        out[Path(kc.drawn_config(seed)).name] = (f"# Written by scripts/s8/balanced_lists.py: {kc.BASE_CONFIG} with the clients and the prompts of seed {seed}\n"
                                                 f"# (drawn_settings in s8_common.py). Client CC has the class pPP-cCC.\n" + yaml.safe_dump(cfg, sort_keys=False))
    return out


def main() -> None:
    for name, content in drawn_configs().items():
        (kc.REPO_ROOT / kc.DRAWN_FOLDER / name).write_text(content, encoding="utf-8")
    lists = all_lists()
    for name, content in lists.items():
        (kc.LISTS_DIR / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(lists)} list files ({sum(not line.startswith('#') for content in lists.values() for line in content.splitlines())} runs total).")


if __name__ == "__main__":
    main()
