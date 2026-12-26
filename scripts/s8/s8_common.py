"""Shared definitions of the s8 run kit: stage table, list files, run tags,
the run layout and the hash of an ordered prompt catalog.

Used by preflight.py, package_runs.py and agreement_by_position.py. Plain
Python plus PyYAML only, so that it imports on a login node.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
STAGES_FILE = KIT_DIR / "stages.txt"
LISTS_DIR = KIT_DIR / "lists"
REFERENCE_FILE = KIT_DIR / "reference" / "arm_lines_2026-12-09.txt"
PAPER_REFERENCE_FILE = KIT_DIR / "reference" / "arm_lines_paper_rows.txt"
RESULTS_DIR = "results/s8"
# The kit writes its own output (job files, logs, runs) under RESULTS_DIR inside the repository,
# untracked. The clean-tree check leaves out that path and nothing else, so that a stray change or
# an untracked module anywhere else still shows. seq_slots_s8.sh uses the same pathspec.
STATUS_PATHSPEC = ("--", ".", f":(exclude){RESULTS_DIR}")

MODES = ("native", "fanout", "agreement")
# Gate of a stage in stages.txt. open: submit_s8.sh STAGE; go: submit_s8.sh STAGE go, after a go message;
# closed: the stage ran already from an earlier commit or is not sent, and its lists are still checked. repack: the stage ran already and is only packed again, from the
# worktree where it ran. Neither of the two is ever submitted.
GATES = ("open", "go", "closed", "repack")
REPACK = "repack"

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
DYN_WINDOW = {"warmup_seconds": 30.0, "measurement_seconds": 480.0}
DEPTHS_DEFAULT = list(range(5))
DEPTHS_WIDE = list(range(13))
TAILS = (3, 5, 7, 8, 9, 16)
# Stages whose every run has the shortest tail its depth set allows, largest depth + 1.
TIGHT_STAGES = ("depthpair_tight", "depthloads_tight", "pair2_batchtime", "slower_devices", "pair2_depths",
                "pair2_curve_n16", "pair2_depths_n32", "pair2_curve_n32")

# Stages with the settings of the rows of the paper: GSM8K test split, the x and the prompt layout of
# each load as in scripts/s7/b34_gen.py (commit 2fcb67b), tail 8 for every native run. The constants
# above belong to the other stages.
PAPER_STAGES = ("wisp_fanout_high_load", "wisp_native_n128", "wisp_fanout_grid", "wisp_native_rest", "wisp_fanout_mid_load",
                "wisp_fanout_wait")
PAPER_SPLIT = "test"
PAPER_X = {
    "fanout": {1: 20.0, 2: 11.3, 4: 11.2, 8: 10.6, 12: 10.3, 16: 9.7, 24: 7.9, 32: 7.6, 40: 6.3, 48: 5.8, 56: 5.4, 64: 5.1},
    "native": {16: 12.0, 64: 9.0, 128: 5.0},
}
# x of the runs with a fixed depth where it is another one than in PAPER_X, as in the run_config.json of the original runs.
PAPER_X_FIXED_DEPTH = {("fanout", 48): 4.6333, ("fanout", 64): 4.0}
# Second target rate of a wisp arm. It stands in the tag: _x<target>. An arm that is not named at a load runs
# there at the x of PAPER_X only.
WISP_SECOND_X = {
    ("fanout", 64): {"wisp_stop": 6.12, "wisp_nostop": 6.12},
    ("fanout", 48): {"wisp_stop": 10.44, "wisp_nostop": 6.96},
    ("native", 128): {"wisp_stop": 10.0, "wisp_nostop": 10.0},
    ("fanout", 56): {"wisp_stop": 9.72, "wisp_nostop": 9.72},
    ("fanout", 40): {"wisp_stop": 9.45},
    ("fanout", 32): {"wisp_stop": 11.4},
    ("fanout", 24): {"wisp_stop": 9.48},
}
# Second target rate of lift, in the tag in the same way. Lift runs there with its own settings otherwise.
LIFT_SECOND_X = {("fanout", 64): 6.12, ("fanout", 48): 6.96}
# Second target rate of lift in one stage only, by stage and load, in the tag in the same way. In such a stage lift has
# these and none of LIFT_SECOND_X; the other stages never have them. Each value is the exact decimal of its list line.
LIFT_STAGE_X = {
    "wisp_fanout_mid_load": {("fanout", 56): 6.48, ("fanout", 40): 9.45, ("fanout", 32): 9.12, ("fanout", 24): 11.85},
    "wisp_fanout_wait": {("fanout", 56): 6.48, ("fanout", 64): 6.12},
}
PAPER_DEPTH = 4
PAPER_TAIL = 8
PAPER_BUDGET = 100
PAPER_BATCH_LIMIT = 32
# Constants of scheduler wisp: the batch time c0 + cB * requests + cP * positions in ms, and the time of a
# full batch by verifier.
WISP_BATCH_TIME_MS = {"fanout": [42.0, 0.0, 2.15], "native": [20.0, 3.86, 0.03]}
WISP_FULL_BATCH_MS = {"fanout": 257, "native": 148}

# agreement_by_position.py runs: split -> number of prompts, and the response length
AGREEMENT_PROMPTS = {"train": 7424, "test": 1280}
AGREEMENT_MAX_TOKENS = 192
# The word for answers that end where the model ends them: at its end token, or at the limit of the stage, in new tokens. Every other run
# stops an answer at MAX_NEW_TOKENS, and every other agreement run at AGREEMENT_MAX_TOKENS. After a change, run balanced_lists.py; the list
# of s17_answers is written by hand.
NATURAL = "natural"
ANSWER_LIMITS = {
    "s17_pilot": 512,
    **dict.fromkeys(("s17_natural", "s17_light"), 512),   # the two stages with all methods have one limit
    "s17_answers": 1024,
}

# Emulated devices: the drafting speed of a client is drawn uniformly from this range, in tokens/s. It is the range of
# 9 December and of the population file, and the simulator's default.
STANDARD_DEVICES = (20.0, 60.0)


def slower_devices(factor: float) -> dict[str, object]:
    """Both ends of the range divided by the factor: every client then drafts slower by exactly this factor."""
    return {"clients.draft_tokens_per_second_range": [speed / factor for speed in STANDARD_DEVICES]}


# The second model pair, Llama-3.1-8B-Instruct with Llama-3.2-1B-Instruct: plain Hugging Face folders on the cluster,
# which are not in HF_HUB_CACHE. The same two paths are in configs/pair2.yaml.
PAIR2_FOLDER = "/software/projects/pawsey1257/quanla/specplan-models/huggingface"

# CNN/DailyMail under the fan-out verifier. The test split has 11490 articles. An article is cut at 12000 characters, the default of the
# program, written out here; no article of this split is longer, and its longest prompt has 3161 tokens with the chat template, of
# the 4096 that the target takes. streaming off: the runs read the split from the cache of the cluster and shuffle all of it.
CNN_DATASET = {
    "dataset.name": "cnn_dailymail",
    "dataset.split": "test",
    "dataset.max_article_chars": 12000,
    "dataset.max_new_tokens": MAX_NEW_TOKENS,
    "dataset.streaming": False,
}
# The parts that can be added to the lag rule, one word for each. All are off by default in the program.
# k0.3half: the depth reacts to 0.3 x (lag + half of the client's mean tokens per round); k0.15half and k0.6half: the same with 0.15 and
# with 0.6. first: the first request of a client that
# joins is served before the others that are not overdue, and has no draft. order: it is served first too, but with its usual draft.
# shared: until the first drafted token of a client that joined is judged, its depth is chosen with the acceptance of all clients
# together; under the fan-out verifier the program takes it only with first. stallfix: a client whose request does not arrive leaves the active set.
# ratio: the cost of depth is multiplied by the measured slowdown of the verifier against this profile of whole batches: ms per batch,
# per request and per position, measured on GSM8K under the fan-out verifier. natratio: the same with the profile of the native verifier.
# shorten: some drafts lose their last token if all waiting requests then fit into the batch and it gives at least as many expected
# tokens per ms of the same profile; the program takes it only with ratio. One stage of
# two short runs has it, with all parts that the added controller has in a stage with clients that join.
# For one more part, add its word with its settings here, its name to ADDED_SWITCHES if the added controller has it, and in
# package_runs.py its option to REPORTED_OPTIONS, and to OPTION_COLUMNS if it writes columns. Then run cnn_lists.py and
# balanced_lists.py.
SWITCHES = {
    "k0.3half": {"controller.lag_rule_depth_form.reaction": 0.3, "controller.lag_rule_depth_form.half_round": True},
    "k0.15half": {"controller.lag_rule_depth_form.reaction": 0.15, "controller.lag_rule_depth_form.half_round": True},
    "k0.6half": {"controller.lag_rule_depth_form.reaction": 0.6, "controller.lag_rule_depth_form.half_round": True},
    "first": {"controller.lag_rule_first_requests": True},
    "order": {"controller.lag_rule_first_requests": "order_only"},
    "shared": {"controller.lag_rule_shared_acceptance": True},
    "stallfix": {"controller.stall_repair": True},
    "ratio": {"controller.lag_rule_price_profile.fixed_ms": 45.72, "controller.lag_rule_price_profile.per_request_ms": 0.0,
              "controller.lag_rule_price_profile.per_position_ms": 1.701},
    "natratio": {"controller.lag_rule_price_profile.fixed_ms": 20.5, "controller.lag_rule_price_profile.per_request_ms": 3.86,
                 "controller.lag_rule_price_profile.per_position_ms": 0.028},
    "shorten": {"controller.lag_rule_shorten_to_fit": True},
}
# The added controller is the lag rule with all of these parts. This line is the only place where its contents stand. After a change,
# run cnn_lists.py and balanced_lists.py. Its word names the parts, so runs with other contents have other tags.
ADDED_SWITCHES = ("k0.3half", "first", "stallfix", "ratio")
# In a stage with clients that join, it can have the shared acceptance too. Without such clients this part changes no round, so the other
# stages do not have it.
JOIN_SWITCHES = tuple(part for name in ADDED_SWITCHES for part in ((name, "shared") if name == "first" else (name,)))
# Under the native verifier the added controller has the same parts, with the profile of this verifier.
NATIVE_SWITCHES = tuple("natratio" if part == "ratio" else part for part in JOIN_SWITCHES)
# Each of these parts can also be left out of the added controller, to see what it does.
LEFT_OUT = ("first",)


# And it can have another constant in place of 0.3.
OTHER_CONSTANTS = ("k0.15half", "k0.6half")


def added_word(left_out: str = "") -> str:
    """The word of the added controller, or of the same without one part."""
    return "add-" + "-".join(part for part in ADDED_SWITCHES if part != left_out)


def constant_switches(constant: str) -> tuple[str, ...]:
    """The parts of the added controller with another constant."""
    return tuple(constant if part == "k0.3half" else part for part in ADDED_SWITCHES)


def _constant_word(constant: str) -> str:
    return "add-" + "-".join(constant_switches(constant))


ADDED_WORD = added_word()
JOIN_WORD = "add-" + "-".join(JOIN_SWITCHES)
NATIVE_WORD = "add-" + "-".join(NATIVE_SWITCHES)
SHORTEN_SWITCHES = (*JOIN_SWITCHES, "shorten")
SHORTEN_WORD = "add-" + "-".join(SHORTEN_SWITCHES)
# word -> the parts that are on
ADDED_WORDS = {added_word(part): tuple(p for p in ADDED_SWITCHES if p != part) for part in ("", *LEFT_OUT)} | {
    JOIN_WORD: JOIN_SWITCHES, SHORTEN_WORD: SHORTEN_SWITCHES, NATIVE_WORD: NATIVE_SWITCHES} | {
    _constant_word(constant): constant_switches(constant) for constant in OTHER_CONSTANTS}
# mixed: the first half of the clients by number drafts twice as fast, the second half at half the speed. rtt200: every client has a
# round trip of 200 ms. late20: in its first round after 30 s, the request of client 20 comes 20 s late, inside the short window
# of 75 s. stall20never: in its first round after 60 s, the request of client 20 never comes.
CLIENT_WORDS = {
    "mixed": {"clients.draft_speed_factors": [2.0, 0.5]},
    "rtt200": {"clients.rtt_ms_range": [200.0, 200.0]},
    "late20": {"simulation.stall_event.client": 20, "simulation.stall_event.start_ms": 30000, "simulation.stall_event.delay_ms": 20000},
    "stall20never": {"simulation.stall_event.client": 20, "simulation.stall_event.start_ms": 60000, "simulation.stall_event.delay_ms": "never"},
}
# train: the long list of 116 questions per client from the train split, for a run at N <= 64 under the fan-out verifier. long300 and
# long450: 300 s and 450 s, a longer window after the usual warmup of 30 s, so that the usual window lies inside it. On the GPU a client at fan-out N = 40
# started at most 16 questions in 150 s, so at most about 48 in 450 s. The usual list has 20, and a client stops when its list ends.
RUN_WORDS = {
    "train": {"dataset.split": SPLIT, **{f"simulation.{key}": value for key, value in LAYOUT_SMALL.items()}},
    "long300": {"experiment.measurement_seconds": 270.0},
    "long450": {"experiment.measurement_seconds": 420.0},
    NATURAL: {},   # its setting depends on the stage, see word_settings
}
LONG_WORDS = ("long300", "long450")


# --- clients and prompts of a seed ---------------------------------------------------------------------------------------------------
# A new simulation.seed alone gives no new clients: vLLM sets the random state of Python to random.seed(0) when it starts, and one number
# of 32 bits is drawn before the clients are made. So each of the 128 clients had the same round trip, fixed delay and drafting speed in
# every run. The prompts were the same too, because dataset.seed is always 42. With the word drawn, a run has clients and prompts of its
# seed: every client has a class of its own in clients.client_classes, and the numbers with which the program chooses the class of each
# client are known from that state. DRAWN_FOLDER has one config file per seed, written by balanced_lists.py: the usual file with these
# settings.
DRAWN = "drawn"
DRAWN_CLIENTS = 64
DRAWN_SPEED = 40.0   # the common drafting speed in tokens/s, which the class of a client divides
DRAWN_FOLDER = "scripts/s8/configs"
BASE_CONFIG = "configs/capacity_frontier_v2_screen.yaml"


@dataclass(frozen=True)
class Client:
    rtt_ms: float
    fixed_ms: float
    tokens_per_second: float


def drawn_clients(seed: int) -> list[Client]:
    """The clients of a seed, from the ranges of the usual ones: round trip 15 to 100 ms, 20 to 60 tokens/s, fixed delay 5 to 20 ms. A
    load takes the first ones."""
    rng = random.Random(f"clients {seed}")
    drawn = [(rng.uniform(15.0, 100.0), rng.uniform(20.0, 60.0), rng.uniform(5.0, 20.0)) for _ in range(DRAWN_CLIENTS)]
    return [Client(rtt_ms=trip, fixed_ms=fixed, tokens_per_second=speed) for trip, speed, fixed in drawn]


def drawn_classes(seed: int) -> dict[str, dict]:
    """clients.client_classes for the clients of a seed. The class pPP-cCC belongs to client CC. The program draws one number in [0, 1)
    for each client in turn, and the class whose interval holds it is the class of the client. The intervals lie in the order of the
    names, and each border is halfway between two of the numbers."""
    state = random.Random(0)
    state.getrandbits(32)
    numbers = [state.random() for _ in range(DRAWN_CLIENTS)]
    order = sorted(range(DRAWN_CLIENTS), key=numbers.__getitem__)
    borders = [0.0, *((numbers[a] + numbers[b]) / 2 for a, b in zip(order, order[1:])), 1.0]
    clients = drawn_clients(seed)
    return {f"p{place:02d}-c{client:02d}": {
        "probability": borders[place + 1] - borders[place],
        "rtt_ms": [clients[client].rtt_ms] * 2,
        "draft_fixed_latency_ms_range": [clients[client].fixed_ms] * 2,
        "draft_slowdown": DRAWN_SPEED / clients[client].tokens_per_second,
    } for place, client in enumerate(order)}


def drawn_settings(seed: int) -> dict[str, object]:
    """The settings that the word drawn stands for in a run with this seed. The shuffle with dataset.seed gives every client other
    questions, but the sample ids are the same for all seeds: across seeds, a prompt is known by its text only."""
    classes = {f"clients.client_classes.{name}.{key}": value for name, settings in drawn_classes(seed).items() for key, value in settings.items()}
    return {"dataset.seed": seed, "clients.draft_tokens_per_second_range": [DRAWN_SPEED] * 2, **classes}


def drawn_config(seed: int) -> str:
    """The config file with the clients and prompts of a seed, relative to the repository."""
    return f"{DRAWN_FOLDER}/drawn_{seed}.yaml"


# The added controller once more, in the job of its rivals: the word only gives its run another tag than in the stage where it ran first.
BESIDE = "beside"


def words_problem(arm: str, words: list[str]) -> str | None:
    """What is wrong with the combination of words in a tag, None if it is known. Of the parts of the controller a run has none, one
    alone, or a word of ADDED_WORDS."""
    long = [word for word in words if word in LONG_WORDS]
    if len(long) > 1:
        return f"unknown combination {' + '.join(long)}: a run has one length"
    if long and "train" not in words:
        return f"the word {long[0]} needs the word train: the usual 20 questions of a client can end before the run"
    found = [word for word in words if word in SWITCHES or word in ADDED_WORDS]
    if len(found) > 1:
        return f"unknown combination {' + '.join(found)}: a run has one of {', '.join((*SWITCHES, *ADDED_WORDS))}"
    if found and (arm != "lag" or "sync" not in words):
        return f"the word {found[0]} needs the arm lag and the word sync"
    others = [word for word in words if word in ("rtt200", "slow1.5", "slow2")]   # mixed only multiplies the drafting speeds
    if DRAWN in words and others:
        return f"unknown combination {DRAWN} + {others[0]}: both set the clients"
    if NATURAL in words and "cnn" in words:
        return f"unknown combination {NATURAL} + cnn: both set the length of an answer"
    return None


# --- the settings of the rivals in the stages s15_* -------------------------------------------------------------------------------------
# One setting for each family, the same in every condition. windowed_fairness: the scale. target_lift and wisp: the target rate.
# fixed_depth: the depth and the target rate. After a change, run balanced_lists.py.
ONE_SETTING = {
    "windowed_fairness": 600000.0,
    "target_lift": 6.885,
    "wisp": 10.0,
    "fixed_depth": (3, 4.0),
}
# Windowed fairness tuned for one load: the scale at each load of s15_steady.
TUNED_SCALE = {
    8: 400000.0,
    16: 1250000.0,
    40: 1000000.0,
    64: 600000.0,
}


# --- the settings of the rivals in the stages s17_* -------------------------------------------------------------------------------------
# One setting for each family and load, tuned for answers that end by themselves. None: NOT CHOSEN YET. A stage with a None at one of its
# loads has no runs: its lists hold a comment only, and preflight.py refuses it, so submit_s8.sh sends nothing. fixed_depth_2,
# fixed_depth_3, wisp and target_lift: the target rate. windowed_fairness: the scale. goodspeed: the budget in tokens. FCFS has no setting,
# and the lag rule with and without the added parts keeps its constants. After a change, run balanced_lists.py.
NATURAL_SETTINGS: dict[int, dict[str, float | None]] = {
    8: {"fixed_depth_2": None, "fixed_depth_3": None, "wisp": None, "goodspeed": None, "target_lift": None, "windowed_fairness": None},
    16: {"fixed_depth_2": None, "fixed_depth_3": None, "wisp": None, "goodspeed": None, "target_lift": None, "windowed_fairness": None},
    40: {"fixed_depth_2": None, "fixed_depth_3": None, "wisp": None, "goodspeed": None, "target_lift": None, "windowed_fairness": None},
    64: {"fixed_depth_2": None, "fixed_depth_3": None, "wisp": None, "goodspeed": None, "target_lift": None, "windowed_fairness": None},
}


def natural_values(name: str) -> set[float]:
    """The settings of a family that are chosen, over all loads."""
    return {settings[name] for settings in NATURAL_SETTINGS.values() if settings[name] is not None}


def goodspeed_word(budget: float) -> str:
    """The word for GoodSpeed with this budget; none for 100, the budget of its line in the reference file."""
    return "" if budget == PAPER_BUDGET else f"gs{budget:g}"


# word -> budget. gs600 belongs to the stages s11_*.
BUDGETS = {goodspeed_word(budget): budget for budget in sorted(natural_values("goodspeed") - {PAPER_BUDGET, 600})}


def scale_word(scale: float) -> str:
    """The word for windowed fairness with a window of 60 s, an age weight of 0.1 and this scale."""
    mantissa, _, exponent = f"{scale:.6e}".partition("e")
    return "betatuned" if scale == 600000.0 else f"betatuned{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


# word -> scale. 1e6 and 3.5e5 belong to the stages s13_steady and s13_rtt200.
SCALES = {scale_word(scale): scale for scale in sorted({1000000.0, 350000.0, ONE_SETTING["windowed_fairness"], *TUNED_SCALE.values(), *natural_values("windowed_fairness")} - {600000.0})}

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
    # true: a batch waits until no client drafts; false: the default of the simulator, written out in the run YAML
    "waiton": lambda depth: {"verification_batching.wait_for_all_drafts": True},
    "waitoff": lambda depth: {"verification_batching.wait_for_all_drafts": False},
    # lag_rule evaluation stages: overlap-off and Stage 3 membership events (no "wait" in tag word)
    "sync": lambda depth: {"verification_batching.wait_for_all_drafts": True},
    "leave0": lambda depth: {"simulation.membership_event": "leave_0"},
    "join0": lambda depth: {"simulation.membership_event": "join_0"},
    # s10-ra-eval variants (no "wait" in any new non-wait tag word)
    "holdalways": lambda depth: {"controller.lag_rule_hold_back_mode": "always"},
    "holdnever": lambda depth: {"controller.lag_rule_hold_back_mode": "never"},
    "agingonly": lambda depth: {"controller.lag_rule_aging_only": True},
    "dyn510": lambda depth: {"simulation.membership_event": "fanout_dyn_510s"},
    "dynsmoke": lambda depth: {"simulation.membership_event": "fanout_dyn_smoke"},
    # s11-surplus-cap variants (no "wait" in any new non-wait tag word)
    "cap20": lambda depth: {"controller.lag_rule_surplus_cap": 20.0},
    "beta1e5": lambda depth: {
        "controller.beta_fair_scale": 100000.0,
        "controller.beta_fair_rate_window_ms": 10000.0,
        "controller.beta_fair_alpha_age": 1.0,
    },
    "betatuned": lambda depth: {
        "controller.beta_fair_scale": 600000.0,
        "controller.beta_fair_rate_window_ms": 60000.0,
        "controller.beta_fair_alpha_age": 0.1,
    },
    # betatuned at another scale
    **{word: lambda depth, scale=scale: {
        "controller.beta_fair_scale": scale,
        "controller.beta_fair_rate_window_ms": 60000.0,
        "controller.beta_fair_alpha_age": 0.1,
    } for word, scale in SCALES.items()},
    "natdyn510": lambda depth: {"simulation.membership_event": "native_dyn_510s"},
    "liftjoin": lambda depth: {"controller.lift_join_active_mean": True},
    "joinwarm3s": lambda depth: {"controller.beta_fair_join_warmup_ms": 3000.0},
    "gs600": lambda depth: {"controller.goodspeed_orig.budget_tokens": 600},
    **{word: lambda depth, budget=budget: {"controller.goodspeed_orig.budget_tokens": budget} for word, budget in BUDGETS.items()},
    "llama": lambda depth: {
        "models.target": f"{PAIR2_FOLDER}/Meta-Llama-3.1-8B-Instruct",
        "models.draft": f"{PAIR2_FOLDER}/Llama-3.2-1B-Instruct",
        "verification_batching.max_batch_size": 20,
    },
    "cyc": lambda depth: {"simulation.cycle_prompts": True},
    # words of S12_STAGES: at most this many requests in a batch, and a depth set of 0 to 8
    "max12": lambda depth: {"verification_batching.max_batch_size": 12},
    "max10": lambda depth: {"verification_batching.max_batch_size": 10},
    "max6": lambda depth: {"verification_batching.max_batch_size": 6},
    "gmax8": lambda depth: {"controller.gamma_choices": list(range(9)), "simulation.gamma_max": 8},
    # words of CNN_STAGES. gsm8kset: the target rate or the constants of the arm are those of GSM8K at this load; the word only names it.
    "cnn": lambda depth: dict(CNN_DATASET),
    "gsm8kset": lambda depth: {},
    DRAWN: lambda depth: {},   # its settings depend on the seed, see drawn_settings
    BESIDE: lambda depth: {},
    **{word: lambda depth, settings=settings: dict(settings) for word, settings in (SWITCHES | CLIENT_WORDS | RUN_WORDS).items()},
    **{word: lambda depth, parts=parts: {key: value for part in parts for key, value in SWITCHES[part].items()}
       for word, parts in ADDED_WORDS.items()},
}
# The words of VARIANTS that stand for the same setting with every arm. The others need an arm with a fixed depth.
WAIT_WORDS = ("waiton", "waitoff")
LAG_WORDS = ("sync", "leave0", "join0")
RA_WORDS = ("holdalways", "holdnever", "agingonly", "dyn510", "dynsmoke")
S11_WORDS = ("cap20", "beta1e5", "betatuned", "natdyn510", "liftjoin", "joinwarm3s", "gs600", "llama", "cyc")
SCALE_WORDS = (*SCALES, *BUDGETS)
S12_WORDS = ("max12", "max10", "max6", "gmax8")
CNN_WORDS = ("cnn", "gsm8kset")
# Words whose options a program without these parts ignores silently: preflight looks for the options in the source.
PROGRAM_WORDS = (*SWITCHES, *ADDED_WORDS, *CLIENT_WORDS)

# Target-free lag rule evaluation stages (Option A compact + co-scheduled Stage 3 at fanout/48).
LAG_SMOKE_STAGES = ("lag_fanout_smoke", "lag_native_smoke")
LAG_EVAL_STAGES = ("lag_fanout_eval", "lag_native_eval")
LAG_STAGES = LAG_SMOKE_STAGES + LAG_EVAL_STAGES
LAG_SMOKE_SEEDS = (3100,)
LAG_EVAL_SEEDS = (3101, 3102, 3103)
LAG_LIFT_TUNED_X = {
    ("fanout", 16): 19.4,
    ("fanout", 24): 15.8,
    ("fanout", 40): 12.6,
    ("fanout", 48): 8.7,
    ("fanout", 64): 6.885,
    ("native", 128): 6.0,
}

# Stage 3 paired GPU evaluation stages (s10-ra-eval).
RA_SMOKE_STAGES = ("ra_fanout_smoke", "ra_native_smoke")
RA_EVAL_STAGES = ("ra_core_fanout", "ra_core_native", "ra_wisp_diag", "ra_fanout_dyn")
RA_STAGES = RA_SMOKE_STAGES + RA_EVAL_STAGES
RA_SMOKE_SEEDS = (3200,)
RA_EVAL_SEEDS = (3201, 3202, 3203, 3204, 3205)
RA_DIAG_SEEDS = (3201, 3202, 3203)
RA_LIFT_DYN_X = {("fanout", 64): 9.7}

# Follow-up surplus-cap & tuned baselines evaluation (s11-surplus-cap).
S11_SMOKE_STAGES = ("s11_smoke", "s11_dyn_native_cyc_smoke")
S11_EVAL_STAGES = (
    "s11_core_native64",
    "s11_core_fanout16",
    "s11_dyn_fanout",
    "s11_dyn_native",
    "s11_gs_native128",
    "s11_llama_ra",
    "s11_dyn_native_cyc",
    "s11_g1_fanout40",
    "s11_g2_fanout64",
    "s11_g3_dynfair",
)
# Two stages with the lag rule at a surplus cap of 20 and its rivals: request limits and a larger depth set under the native
# verifier, fixed depths under the fan-out verifier. They are also in S11_STAGES, because package_runs.py and the general
# checks treat them as the stages with the same arms.
S12_LIMITS, S12_DEPTHS = "s12_limits_native64", "s12_depths_fanout"
S12_STAGES = (S12_LIMITS, S12_DEPTHS)
# CNN/DailyMail under the fan-out verifier: a short stage for the run time and the batch times, then the comparison.
CNN_SMOKE, CNN_EVAL = "s13_cnn_smoke", "s13_cnn_fanout"
CNN_STAGES = (CNN_SMOKE, CNN_EVAL)
S11_STAGES = S11_SMOKE_STAGES + S11_EVAL_STAGES + S12_STAGES + CNN_STAGES
S11_SMOKE_SEEDS = (3300,)
S11_EVAL_SEEDS = (3301, 3302, 3303, 3304, 3305)
S11_DYN_SEEDS = (3301, 3302, 3303)
S11_G12_SEEDS = (3401, 3402, 3403, 3404, 3405)
S11_G3_SEEDS = (3501, 3502, 3503, 3504, 3505)
S11_WISP_TUNED_X = {("native", 64): 10.8, ("fanout", 64): 10.8, ("native", 128): 10.8}
S11_LIFT_CONST_X = {("fanout", 64): 11.0, ("native", 128): 7.0}

# Every seed belongs to one job, with all runs of the seed.
S12_JOB_SEEDS = {
    S12_LIMITS: {"1": (3701,), "2": (3702,), "3": (3703,)},
    S12_DEPTHS: {"1": (3751, 3752, 3753), "2": (3754, 3755)},
}
# Tuned target rate of a fixed depth under the fan-out verifier, by load and depth
S12_FIXED_DEPTH_X = {
    (40, 2): 12.6,
    (40, 3): 5.04,
    (64, 2): 7.65,
    (64, 3): 5.61,
}


@dataclass(frozen=True)
class S12Arm:
    """One arm of a stage in PLANNED_STAGES at one load."""
    arm: str                     # as in the tag
    words: tuple[str, ...]
    x: float | None = None       # target rate, also in the tag; None: the rules of the arm use none, and its runs have the x of PAPER_X
    largest: int = PAPER_DEPTH   # the depth set is 0 to this depth
    minutes: float = 25.0        # planned wall time, for the order of the runs and the time limit of the job; about 59 for 450 s at N = 40

    @property
    def tail(self) -> int:
        """Native tail: that of the rows of the paper at depth 4, else the shortest that the depth set allows."""
        return PAPER_TAIL if self.largest == PAPER_DEPTH else self.largest + 1


S12_ARMS = {
    S12_LIMITS: {64: (
        S12Arm("lag", ("sync", "cap20")),
        S12Arm("lag", ("sync", "cap20", "max12")),
        S12Arm("lag", ("sync", "cap20", "max10")),
        S12Arm("wisp_stop", ("sync",), x=10.8),
        S12Arm("lag", ("sync", "cap20", "gmax8"), largest=8),
        S12Arm("lag", ("sync", "cap20", "gmax8", "max6"), largest=8),
        S12Arm("static_depth8", ("sync",), x=15.0, largest=8),
        S12Arm("wisp_stop", ("sync", "gmax8"), x=12.6, largest=8),
    )},
    S12_DEPTHS: {n: (
        S12Arm("lag", ("sync", "cap20")),
        *(S12Arm(f"static_depth{depth}", ("sync",), x=S12_FIXED_DEPTH_X[n, depth]) for depth in (2, 3)),
    ) for n in (40, 64)},
}


@dataclass(frozen=True)
class Plan:
    """A stage whose lists balanced_lists.py writes. arms: by load, with the same arms at the same places for every load; a load can have
    fewer arms than another one, and then lacks the last ones. order: the runs
    (load, place) of slots A and B, written by hand for a stage whose runs are not compared with each other. Every second seed of a job has
    the two slots exchanged."""
    mode: str
    arms: dict[int, tuple[S12Arm, ...]]
    job_seeds: dict[str, tuple[int, ...]]   # all runs of a seed are in one job
    short: bool = False                     # the short window of the first stages: 15 s warmup and 60 s
    order: tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]] | None = None
    names: tuple[str, ...] = ()             # what each place of arms is, for the stages in which two places can hold the same arm
    unset: tuple[str, ...] = ()             # the settings that are not chosen yet. Such a stage has no arms and is refused

    def places(self, n: int) -> list[int]:
        """The places at a load whose arm is run. If two places hold the same arm, it is run once, for the first of them."""
        arms = self.arms[n]
        return [k for k, arm in enumerate(arms) if arm not in arms[:k]]


# The stages that are planned with balanced_lists.py. A stage here also needs its jobs in stages.txt. After a change, run it.
# The first one shows that the new parts run: no rate of it is read. The planned minutes come from earlier runs at the same load.
_LAG = ("sync", "cap20")


def _arm(name: str, words: str, minutes: float, x: float | None = None) -> S12Arm:
    return S12Arm(name, tuple(words.split()), x=x, minutes=minutes)


def _lag(words: str, minutes: float) -> S12Arm:
    return _arm("lag", f"sync cap20 {words}", minutes)


SHORTEN_SMOKE = "s13_shorten_smoke"
PLANS: dict[str, Plan] = {
    "s13_fanout_smoke": Plan("fanout", {
        64: (S12Arm("lag", (*_LAG, ADDED_WORD, "dynsmoke"), minutes=15.0), S12Arm("lag", (*_LAG, ADDED_WORD, "mixed"), minutes=15.0)),
        32: (S12Arm("lag", (*_LAG, ADDED_WORD, "rtt200"), minutes=15.0),),
        40: (S12Arm("lag", (*_LAG, "stallfix", "late20"), minutes=15.0),),
    }, {"1": (3900,)}, short=True, order=(((64, 0), (40, 0)), ((32, 0), (64, 1)))),
    # clients join and leave: 16, 48, 64, 24. The arm without first requests first has no shared acceptance either.
    "s13_trace": Plan("fanout", {64: (
        _lag(f"{JOIN_WORD} dyn510", 68.0), _lag(f"{added_word('first')} dyn510", 68.0), _lag("dyn510", 68.0),
        _arm("beta1", "sync betatuned joinwarm3s dyn510", 68.0))}, {str(k): (3910 + k,) for k in range(1, 6)}),
    # a long round trip for every client
    "s13_rtt200": Plan("fanout", {32: (
        _lag(f"{ADDED_WORD} rtt200", 22.0), _lag("rtt200", 22.0), _arm("fcfs_depth4", "sync rtt200", 22.0),
        _arm("beta1", "sync betatuned3.5e5 rtt200", 22.0))}, {"1": (3921, 3922, 3923), "2": (3924, 3925)}),
    # fast and slow devices, 300 s
    "s13_mixed": Plan("fanout", {64: (_lag(f"{ADDED_WORD} mixed train long300", 48.0), _lag("mixed train long300", 48.0))},
                      {"1": (3931, 3932, 3933, 3934, 3935)}),
    # steady loads; at N = 40 three arms run for 450 s, and all four have the long question list
    "s13_steady": Plan("fanout", {
        24: (_lag(ADDED_WORD, 18.0), _lag("", 18.0), _arm("beta1", "sync betatuned1e6", 18.0), _arm("lift", "sync", 18.0, x=22.5)),
        32: (_lag(ADDED_WORD, 22.0), _lag("", 22.0), _arm("beta1", "sync betatuned1e6", 22.0), _arm("lift", "sync", 22.0, x=13.36)),
        40: (_lag(f"{ADDED_WORD} train long450", 59.0), _lag("train long450", 59.0), _arm("beta1", "sync betatuned train long450", 59.0),
             _arm("lift", "sync train", 24.0, x=12.6)),
    }, {str(k): (3940 + k,) for k in range(1, 6)}),
    # a client that never comes back
    "s13_stall": Plan("fanout", {40: (_lag("stall20never", 24.0), _lag("stallfix stall20never", 24.0))}, {"1": (3951, 3952, 3953)}),
    # the added controller with the batch rule that shortens drafts, in the condition of the first stage with clients that join: two
    # seeds, one in each slot. check_shortened_run.py reads them
    SHORTEN_SMOKE: Plan("fanout", {64: (_lag(f"{SHORTEN_WORD} dynsmoke", 15.0),)}, {"1": (3961, 3962)}, short=True, order=(((64, 0),), ())),
    # light load. With 16 clients a batch can hold every waiting request: 16 times 5 positions are 80 of 100. The target of the fixed
    # depth then never decides who is served, and both arms have the one of PAPER_X
    "s13_light": Plan("fanout", {16: (_lag("", 15.5), _arm("static_depth4", "sync", 15.5))}, {"1": (3971, 3972, 3973, 3974, 3975)}),
}


# --- the added controller, its base form and its constants ---------------------------------------------------------------------------------
def _own(name: str, words: str, minutes: float) -> S12Arm:
    """A run of these stages. words: of the clients, the prompts and the window. added and base: the lag rule with the added parts and
    without them. unheld: the added controller without its test that holds back a client that is ahead."""
    parts = {"added": ADDED_WORD, "base": "", "unheld": f"{ADDED_WORD} holdnever", **{constant: _constant_word(constant) for constant in OTHER_CONSTANTS}}
    return _arm("fcfs_depth4", f"sync {words}", minutes) if name == "fcfs" else _lag(f"{parts[name]} {words}", minutes)


# load -> (words of every run, planned minutes, arms). With 40 and 64 clients every seed has clients and prompts of its own.
_FEW = ("added", "base", "fcfs")
_OWN_LOADS = {8: ("", 11.0, _FEW), 16: ("", 15.5, (*_FEW, *OTHER_CONSTANTS)),
              40: (DRAWN, 23.5, (*_FEW, *OTHER_CONSTANTS, "unheld")), 64: (DRAWN, 26.5, (*_FEW, *OTHER_CONSTANTS, "unheld"))}


def _native(words: str, minutes: float) -> tuple[S12Arm, ...]:
    """The added controller and its base form under the native verifier with the depth set 0 to 8."""
    return tuple(replace(_lag(f"{word} gmax8 {words}", minutes), largest=8) for word in (NATIVE_WORD, ""))


PLANS |= {
    "s15_own": Plan("fanout", {n: tuple(_own(name, words, minutes) for name in names) for n, (words, minutes, names) in _OWN_LOADS.items()},
                    {str(job): (5010 + job,) for job in range(1, 6)}),
    # fast and slow devices, 300 s, with clients and prompts of the seed
    "s15_mixed_own": Plan("fanout", {64: tuple(_own(name, f"mixed {DRAWN} train long300", 56.0) for name in ("added", "base"))},
                          {"1": (5051, 5052, 5053, 5054, 5055), "2": (5056, 5057, 5058, 5059, 5060)}),
    # clients join and leave under the native verifier: 16, 64, 128, 32. A client starts its questions again after the last one
    "s15_native_trace": Plan("native", {128: _native("natdyn510 cyc", 185.0)}, {str(job): (5070 + job,) for job in range(1, 6)}),
    "s15_native_steady": Plan("native", {n: _native("", 73.0) for n in (64, 128)}, {"1": (5081, 5082), "2": (5083, 5084), "3": (5085,)}),
}

# --- the added controller beside its rivals ----------------------------------------------------------------------------------------------------
# Each rival has one setting. In s15_steady there is also windowed fairness tuned for the load; FCFS is in s15_own.
RIVALS = ("windowed_fairness", "target_lift", "wisp", "fixed_depth", "fcfs")
TUNED = "windowed_fairness_tuned"
# The option of a rival for clients that join. WISP, a fixed depth and FCFS have none in the program.
JOIN_OPTIONS = {"windowed_fairness": "joinwarm3s", "target_lift": "liftjoin"}


def _rival(name: str, n: int, words: str, minutes: float) -> S12Arm:
    """words: of the clients, the prompts and the window."""
    join = JOIN_OPTIONS.get(name, "") if "dyn510" in words.split() else ""
    if name in ("windowed_fairness", TUNED):
        return _arm("beta1", f"sync {scale_word(TUNED_SCALE[n] if name == TUNED else ONE_SETTING[name])} {join} {words}", minutes)
    if name == "fcfs":   # it has no setting: its depth is the largest of the depth set
        return _arm("fcfs_depth4", f"sync {words}", minutes)
    if name == "fixed_depth":
        depth, x = ONE_SETTING[name]
        return _arm(f"static_depth{depth}", f"sync {words}", minutes, x=x)
    return _arm({"target_lift": "lift", "wisp": "wisp_stop"}[name], f"sync {join} {words}", minutes, x=ONE_SETTING[name])


def _rival_stage(loads: dict[int, tuple[str, float]], job_seeds: dict[str, tuple[int, ...]], word: str = ADDED_WORD, rivals: tuple[str, ...] = RIVALS) -> Plan:
    """loads: load -> (words of every run, planned minutes of a run). word: the word of the added controller, and others for it alone."""
    return Plan("fanout", {n: (_lag(f"{word} {words}", minutes), *(_rival(name, n, words, minutes) for name in rivals)) for n, (words, minutes) in loads.items()},
                job_seeds, names=("added_controller", *rivals))


PLANS |= {
    # the seeds, clients and prompts of s15_own
    "s15_steady": _rival_stage({n: (words, minutes) for n, (words, minutes, _) in _OWN_LOADS.items()}, PLANS["s15_own"].job_seeds,
                               word=f"{ADDED_WORD} {BESIDE}", rivals=(TUNED, "windowed_fairness", "target_lift", "wisp", "fixed_depth")),
    "s15_rtt200": _rival_stage({32: ("rtt200", 20.0)}, {"1": (5021, 5022, 5023), "2": (5024, 5025)}),
    # clients join and leave: 16, 48, 64, 24
    "s15_trace": _rival_stage({64: ("dyn510", 68.0)}, {str(k): (5030 + k,) for k in range(1, 6)}, word=JOIN_WORD),
    "s15_cnn": _rival_stage({64: ("cnn", 17.0)}, {"1": (5041,), "2": (5042,), "3": (5043,)}),
    # the first five seeds of s15_mixed_own, with their clients and prompts
    "s15_mixed": _rival_stage({64: (f"mixed {DRAWN} train long300", 56.0)}, {str(job): (5050 + job,) for job in range(1, 6)}, word=f"{ADDED_WORD} {BESIDE}"),
}
# Two stages with the same seeds on purpose: stage -> the stage that has all of its seeds, with the same clients and prompts.
SAME_SEEDS = {"s15_steady": "s15_own", "s15_mixed": "s15_mixed_own", "s17_light": "s17_natural"}

# --- answers that end by themselves -----------------------------------------------------------------------------------------------------------
# Every run has the words drawn and natural. The pilot has the lag rule and a fixed depth of 2 side by side, and shows that answers end as
# they should. s17_answers has the answers of the model alone, over the prompts of both splits (agreement_by_position.py).
NATURAL_PILOT, NATURAL_ANSWERS = "s17_pilot", "s17_answers"
NATURAL_STAGES = (NATURAL_PILOT, "s17_natural", "s17_light")
NATURAL_WORDS = f"{DRAWN} {NATURAL}"
NATURAL_MINUTES = {8: 11.0, 16: 15.5, 40: 23.5, 64: 26.5}
NATURAL_ARMS = ("lag_rule", "added_controller", "fcfs", "fixed_depth_2", "fixed_depth_3", "wisp", "goodspeed", "target_lift", "windowed_fairness")
NATURAL_JOB_SEEDS = {str(job): (5200 + job,) for job in range(1, 6)}


def _natural_arm(name: str, n: int) -> S12Arm:
    words, minutes, value = NATURAL_WORDS, NATURAL_MINUTES[n], NATURAL_SETTINGS[n].get(name)
    if name in ("lag_rule", "added_controller"):
        return _lag(words if name == "lag_rule" else f"{ADDED_WORD} {words}", minutes)
    if name == "fcfs":
        return _arm("fcfs_depth4", f"sync {words}", minutes)
    if name == "goodspeed":
        return _arm("goodspeed", f"sync {goodspeed_word(value)} {words}", minutes)
    if name == "windowed_fairness":
        return _arm("beta1", f"sync {scale_word(value)} {words}", minutes)
    arm = {"fixed_depth_2": "static_depth2", "fixed_depth_3": "static_depth3", "wisp": "wisp_stop", "target_lift": "lift"}[name]
    return _arm(arm, f"sync {words}", minutes, x=value)


def _natural_stage(loads: tuple[int, ...]) -> Plan:
    unset = tuple(f"{name} at N = {n}" for n in loads for name, value in NATURAL_SETTINGS[n].items() if value is None)
    arms = {} if unset else {n: tuple(_natural_arm(name, n) for name in NATURAL_ARMS) for n in loads}
    return Plan("fanout", arms, NATURAL_JOB_SEEDS, names=NATURAL_ARMS, unset=unset)


PLANS |= {
    NATURAL_PILOT: Plan("fanout", {40: (_natural_arm("lag_rule", 40), _arm("static_depth2", f"sync {NATURAL_WORDS}", NATURAL_MINUTES[40], x=S12_FIXED_DEPTH_X[40, 2]))},
                        {"1": (5200,)}, order=(((40, 0),), ((40, 1),)), names=("lag_rule", "fixed_depth_2")),
    "s17_natural": _natural_stage((40, 64)),
    "s17_light": _natural_stage((8, 16)),
}


def arm_names(stage: str, tag: str) -> list[str]:
    """What a run of a stage with Plan.names is: two names if two places of the load hold the same arm."""
    if stage not in PLANS or tag not in PLANNED_RUNS.get(stage, {}):
        return []
    plan, arm = PLANS[stage], PLANNED_RUNS[stage][tag][1]
    return [name for name, other in zip(plan.names, plan.arms[int(TAG_RE.match(tag)["n"])]) if other == arm]


# The longest slot of a job takes at most this share of the time limit of the job, by the planned minutes.
LIMIT_SHARE = 2 / 3


def stage_mode(stage: str) -> str:
    """The verifier of a stage in PLANNED_STAGES."""
    return PLANS[stage].mode if stage in PLANS else "native" if stage == S12_LIMITS else "fanout"


def long_list(mode: str, words: tuple[str, ...] | list[str]) -> bool:
    """True if a run of a stage in PLANNED_STAGES has the long question list from the train split and not that of the paper's rows."""
    return mode == "native" or bool({"train", "dyn510", "dynsmoke"} & set(words))


def run_window(stage: str, words: tuple[str, ...] | list[str]) -> dict[str, float]:
    """Warmup and window of a run of a stage in PLANNED_STAGES."""
    if stage == CNN_SMOKE or (stage in PLANS and PLANS[stage].short):
        return SMOKE_WINDOW
    if {"dyn510", "natdyn510"} & set(words):
        return DYN_WINDOW
    long = [RUN_WORDS[word]["experiment.measurement_seconds"] for word in words if word in LONG_WORDS]
    return {**WINDOW, "measurement_seconds": long[0]} if long else WINDOW


def s12_tag(stage: str, n: int, arm: S12Arm, seed: int) -> str:
    head = f"native_{arm.arm}_n{n}_tail{arm.tail}" if stage_mode(stage) == "native" else f"fanout_{arm.arm}_n{n}"
    x = "" if arm.x is None else f"_x{arm.x:g}"
    return f"{head}_{'_'.join(arm.words)}{x}_s{seed}"


# The main controller in the stages with CNN/DailyMail: LIFT-RA. For another rule change this line, then run cnn_lists.py. A setting
# that no word stands for yet first needs a word in VARIANTS and in CNN_WORDS.
CNN_MAIN_ARM = S12Arm("lag", ("sync", "cap20"))
# A second target rate of the target-rate controller, by load, beside the one for GSM8K.
CNN_LOWER_X = {48: 4.0, 64: 3.0}
# Windowed fairness with its constants of GSM8K as one more arm of the comparison. After a change, run cnn_lists.py.
CNN_WINDOWED_FAIRNESS = False
CNN_JOB_SEEDS = {
    CNN_SMOKE: {"1": (4000,)},
    CNN_EVAL: {str(job): (4000 + job,) for job in range(1, 6)},
}


def cnn_arms(n: int) -> tuple[S12Arm, ...]:
    """All arms, also the one that is switched off: the main controller, the same with the added parts, target-only decoding, the
    target-rate controller at its target for GSM8K and at a lower one, and windowed fairness. Target-only decoding is depth 0 in
    arrival order."""
    arms = (
        replace(CNN_MAIN_ARM, words=(*CNN_MAIN_ARM.words, "cnn")),
        replace(CNN_MAIN_ARM, words=(*CNN_MAIN_ARM.words, ADDED_WORD, "cnn")),
        S12Arm("fcfs_depth0", ("sync", "cnn")),
        S12Arm("lift", ("sync", "cnn", "gsm8kset"), x=PAPER_X["fanout"][n]),
        S12Arm("lift", ("sync", "cnn"), x=CNN_LOWER_X[n]),
        S12Arm("beta1", ("sync", "betatuned", "cnn", "gsm8kset")),
    )
    # planned: a run without drafts is much shorter; the articles make every other run longer than on GSM8K
    return tuple(replace(arm, minutes=8.0 if arm.arm == "fcfs_depth0" else 35.0) for arm in arms)


def on_gsm8k(arm: S12Arm) -> S12Arm:
    """The same arm with the prompts of GSM8K, the dataset of a run without a word for it."""
    return replace(arm, words=tuple(word for word in arm.words if word not in ("cnn", "gsm8kset")))


# The runs of the first stage whose batch times are compared between the two datasets: load and place in cnn_arms. Each is made with
# both datasets. The added controller is in the first stage too, to show that it runs, and not in this comparison.
CNN_TIMED_RUNS = ((64, 0), (64, 2), (64, 3), (48, 0))
CNN_ARMS = {
    CNN_SMOKE: {n: (*(arm for load, k in CNN_TIMED_RUNS if load == n for arm in (cnn_arms(n)[k], on_gsm8k(cnn_arms(n)[k]))),
                    *((cnn_arms(n)[1],) if n == 64 else ())) for n in (48, 64)},
    CNN_EVAL: {n: tuple(arm for arm in cnn_arms(n) if CNN_WINDOWED_FAIRNESS or arm.arm != "beta1") for n in (48, 64)},
}

# The stages whose arms and jobs stand above. In each of them, every run is in the job of its seed.
PLANNED_STAGES = S12_STAGES + CNN_STAGES + tuple(PLANS)
S11_STAGES += tuple(PLANS)
JOB_SEEDS = S12_JOB_SEEDS | CNN_JOB_SEEDS | {stage: plan.job_seeds for stage, plan in PLANS.items()}
ARMS = S12_ARMS | CNN_ARMS | {stage: plan.arms for stage, plan in PLANS.items()}
# stage -> tag -> (number of its job, arm)
PLANNED_RUNS = {stage: {s12_tag(stage, n, arm, seed): (job, arm) for job, seeds in JOB_SEEDS[stage].items() for seed in seeds
                        for n, arms in ARMS[stage].items() for arm in arms} for stage in PLANNED_STAGES}

# The only tags that a stage with words in its tags may hold. Every other stage refuses every word. The word pair2,
# and with it the second model pair, is in every tag of the stages pair2_* and in no other.
STAGE_TAGS = {
    "pair2_agreement": {"agreement_train_pair2"},
    NATURAL_ANSWERS: {f"agreement_{split}_{NATURAL}" for split in AGREEMENT_PROMPTS},
    "pair2_batchtime": {f"native_static_{arm}_pair2_s{seed}" for seed in (1, 2) for arm in (
        "depth4_n8_tail5", "depth4_n48_tail5", "depth4_n96_tail5", "depth8_n96_tail9")},
    "slower_devices": {f"native_static_{arm}_s{seed}" for seed in (1, 2, 3) for arm in (
        "depth4_n16_tail5_max128", "depth8_n16_tail9_max128", "depth4_n16_tail5_max128_slow2",
        "depth8_n16_tail9_max128_slow2", "depth4_n128_tail5_max128_slow2", "depth8_n128_tail9_max128_slow2")},
    # The second pair with devices that draft 1.5 times slower. The two runs of depth 4 at N = 16 with seeds 1 and 2 are
    # in pair2_depths and in pair2_curve_n16, with the same settings; the stage in their path keeps them apart.
    "pair2_depths": {f"native_static_depth{depth}_n{n}_tail{depth + 1}_pair2_slow1.5_s{seed}"
                     for n in (128, 16) for depth in (4, 8) for seed in (1, 2, 3)},
    "pair2_curve_n16": {f"native_static_depth{depth}_n16_tail{depth + 1}_pair2_slow1.5_s{seed}"
                        for depth in (2, 6) for seed in (1, 2, 3)}
                       | {f"native_static_depth4_n16_tail5_pair2_slow1.5_s{seed}" for seed in (1, 2)},
    "pair2_depths_n32": {f"native_static_depth{depth}_n32_tail{depth + 1}_pair2_slow1.5_s{seed}"
                         for depth in (4, 8) for seed in (1, 2, 3)},
    "pair2_curve_n32": {f"native_static_depth{depth}_n32_tail{depth + 1}_pair2_slow1.5_s{seed}"
                        for depth in (2, 6) for seed in (1, 2, 3)},
    # Every arm with the setting wait_for_all_drafts on and off
    "wisp_fanout_wait": {f"fanout_{arm}_n{n}_{word}{x}_s{seed}" for n, lift_x, wisp_x in ((56, "6.48", "9.72"), (64, "6.12", "6.12"))
                         for arm, x in (("lift", ""), ("lift", f"_x{lift_x}"), ("wisp_stop", f"_x{wisp_x}"))
                         for word in WAIT_WORDS for seed in (1, 2, 3)},
    # Target-free lag rule evaluation (Option A compact + co-scheduled Stage 3)
    "lag_fanout_smoke": {"fanout_lag_n24_sync_s3100"},
    "lag_native_smoke": {"native_lag_n64_tail8_sync_s3100"},
    "lag_fanout_eval": (
        {f"fanout_lag_n{n}_sync_s{s}" for n in (16, 24, 40, 48, 64) for s in LAG_EVAL_SEEDS}
        | {f"fanout_lift_n{n}_sync_s{s}" for n in (16, 24, 40, 48, 64) for s in LAG_EVAL_SEEDS}
        | {f"fanout_lift_n{n}_sync_x{LAG_LIFT_TUNED_X[('fanout', n)]:g}_s{s}" for n in (16, 24, 40, 48, 64) for s in LAG_EVAL_SEEDS}
        | {f"fanout_wisp_stop_n16_sync_s{s}" for s in LAG_EVAL_SEEDS}
        | {f"fanout_wisp_stop_n{n}_sync_x{WISP_SECOND_X[('fanout', n)]['wisp_stop']:g}_s{s}" for n in (24, 40, 48, 64) for s in LAG_EVAL_SEEDS}
        | {f"fanout_lag_n48_sync_{ev}_s{s}" for ev in ("leave0", "join0") for s in LAG_EVAL_SEEDS}
    ),
    "lag_native_eval": (
        {f"native_lag_n{n}_tail8_sync_s{s}" for n in (64, 128) for s in LAG_EVAL_SEEDS}
        | {f"native_lift_n{n}_tail8_sync_s{s}" for n in (64, 128) for s in LAG_EVAL_SEEDS}
        | {f"native_lift_n128_tail8_sync_x6_s{s}" for s in LAG_EVAL_SEEDS}
        | {f"native_wisp_stop_n64_tail8_sync_s{s}" for s in LAG_EVAL_SEEDS}
        | {f"native_wisp_stop_n128_tail8_sync_x10_s{s}" for s in LAG_EVAL_SEEDS}
    ),
    # Stage 3 paired GPU evaluation (s10-ra-eval)
    "ra_fanout_smoke": {
        "fanout_beta1_n40_sync_s3200",
        "fanout_lag_n64_sync_dynsmoke_s3200",
    },
    "ra_native_smoke": {
        "native_lag_n64_tail8_sync_holdalways_s3200",
    },
    "ra_core_fanout": (
        {f"fanout_{arm}_n{n}_sync_s{s}" for n in (40, 64) for arm in ("lag", "lift", "goodspeed", "beta1") for s in RA_EVAL_SEEDS}
        | {f"fanout_lift_n{n}_sync_x{LAG_LIFT_TUNED_X[('fanout', n)]:g}_s{s}" for n in (40, 64) for s in RA_EVAL_SEEDS}
        | {f"fanout_wisp_stop_n{n}_sync_x{WISP_SECOND_X[('fanout', n)]['wisp_stop']:g}_s{s}" for n in (40, 64) for s in RA_EVAL_SEEDS}
        | {f"fanout_lag_n64_sync_{w}_s{s}" for w in ("holdalways", "holdnever") for s in RA_DIAG_SEEDS}
    ),
    "ra_core_native": (
        {f"native_{arm}_n{n}_tail8_sync_s{s}" for n in (64, 128) for arm in ("lag", "lift", "goodspeed", "beta1") for s in RA_EVAL_SEEDS}
        | {f"native_lift_n128_tail8_sync_x6_s{s}" for s in RA_EVAL_SEEDS}
        | {f"native_wisp_stop_n64_tail8_sync_s{s}" for s in RA_EVAL_SEEDS}
        | {f"native_wisp_stop_n128_tail8_sync_x10_s{s}" for s in RA_EVAL_SEEDS}
        | {f"native_lag_n64_tail8_sync_{w}_s{s}" for w in ("holdalways", "holdnever", "agingonly") for s in RA_DIAG_SEEDS}
    ),
    "ra_wisp_diag": (
        {f"fanout_wisp_stop_n64_{w}{x}_s{s}" for w in WAIT_WORDS for x in ("", "_x6.12") for s in RA_DIAG_SEEDS}
    ),
    "ra_fanout_dyn": (
        {f"fanout_{arm}_n64_sync_dyn510_s{s}" for arm in ("lag", "beta1") for s in RA_DIAG_SEEDS}
        | {f"fanout_lift_n64_sync_dyn510_x9.7_s{s}" for s in RA_DIAG_SEEDS}
    ),
    # Follow-up surplus-cap & tuned baselines evaluation (s11-surplus-cap)
    "s11_smoke": {
        "fanout_lag_n16_sync_cap20_s3300",
        "fanout_lift_n64_sync_liftjoin_dynsmoke_x11_s3300",
        "native_goodspeed_n64_tail8_sync_gs600_s3300",
        "native_beta1_n64_tail8_sync_betatuned_joinwarm3s_s3300",
    },
    "s11_core_native64": (
        {f"native_lag_n64_tail8_sync_s{s}" for s in S11_EVAL_SEEDS}
        | {f"native_lag_n64_tail8_sync_cap20_s{s}" for s in S11_EVAL_SEEDS}
        | {f"native_beta1_n64_tail8_sync_betatuned_s{s}" for s in S11_EVAL_SEEDS}
        | {f"native_wisp_stop_n64_tail8_sync_x10.8_s{s}" for s in S11_EVAL_SEEDS}
        | {f"native_goodspeed_n64_tail8_sync_gs600_s{s}" for s in S11_EVAL_SEEDS}
    ),
    "s11_core_fanout16": (
        {f"fanout_lag_n16_sync_s{s}" for s in S11_EVAL_SEEDS}
        | {f"fanout_lag_n16_sync_cap20_s{s}" for s in S11_EVAL_SEEDS}
        | {f"fanout_beta1_n16_sync_betatuned_s{s}" for s in S11_EVAL_SEEDS}
        | {f"fanout_beta1_n16_sync_beta1e5_s{s}" for s in S11_EVAL_SEEDS}
    ),
    "s11_dyn_fanout": (
        {f"fanout_lag_n64_sync_dyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"fanout_lag_n64_sync_cap20_dyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"fanout_beta1_n64_sync_beta1e5_dyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"fanout_beta1_n64_sync_betatuned_dyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"fanout_wisp_stop_n64_sync_dyn510_x10.8_s{s}" for s in S11_DYN_SEEDS}
        | {f"fanout_lift_n64_sync_liftjoin_dyn510_x11_s{s}" for s in S11_DYN_SEEDS}
    ),
    "s11_dyn_native": (
        {f"native_lag_n128_tail8_sync_natdyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_lag_n128_tail8_sync_cap20_natdyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_beta1_n128_tail8_sync_beta1e5_natdyn510_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_wisp_stop_n128_tail8_sync_natdyn510_x10.8_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_lift_n128_tail8_sync_liftjoin_natdyn510_x7_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_beta1_n128_tail8_sync_betatuned_joinwarm3s_natdyn510_s{s}" for s in S11_DYN_SEEDS}
    ),
    "s11_gs_native128": (
        {f"native_lag_n128_tail8_sync_cap20_s{s}" for s in S11_EVAL_SEEDS}
        | {f"native_goodspeed_n128_tail8_sync_gs600_s{s}" for s in S11_EVAL_SEEDS}
    ),
    "s11_llama_ra": (
        {f"native_lag_n{n}_tail8_sync_cap20_llama_s{s}" for n in (16, 64) for s in S11_DYN_SEEDS}
        | {f"native_lift_n{n}_tail8_sync_llama_s{s}" for n in (16, 64) for s in S11_DYN_SEEDS}
    ),
    "s11_dyn_native_cyc_smoke": {
        "native_lag_n128_tail8_sync_cap20_natdyn510_cyc_s3300",
        "native_lift_n128_tail8_sync_liftjoin_natdyn510_cyc_x7_s3300",
    },
    "s11_dyn_native_cyc": (
        {f"native_lag_n128_tail8_sync_natdyn510_cyc_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_lag_n128_tail8_sync_cap20_natdyn510_cyc_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_beta1_n128_tail8_sync_beta1e5_natdyn510_cyc_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_wisp_stop_n128_tail8_sync_natdyn510_cyc_x10.8_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_lift_n128_tail8_sync_liftjoin_natdyn510_cyc_x7_s{s}" for s in S11_DYN_SEEDS}
        | {f"native_beta1_n128_tail8_sync_betatuned_joinwarm3s_natdyn510_cyc_s{s}" for s in S11_DYN_SEEDS}
    ),
    "s11_g1_fanout40": (
        {f"fanout_lag_n40_sync_s{s}" for s in S11_G12_SEEDS}
        | {f"fanout_lag_n40_sync_cap20_s{s}" for s in S11_G12_SEEDS}
        | {f"fanout_lag_n40_sync_holdnever_s{s}" for s in S11_G12_SEEDS}
        | {f"fanout_beta1_n40_sync_betatuned_s{s}" for s in S11_G12_SEEDS}
    ),
    "s11_g2_fanout64": (
        {f"fanout_lag_n64_sync_s{s}" for s in S11_G12_SEEDS}
        | {f"fanout_lag_n64_sync_cap20_s{s}" for s in S11_G12_SEEDS}
        | {f"fanout_beta1_n64_sync_betatuned_s{s}" for s in S11_G12_SEEDS}
    ),
    "s11_g3_dynfair": (
        {f"fanout_lag_n64_sync_cap20_dyn510_s{s}" for s in S11_G3_SEEDS}
        | {f"fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510_s{s}" for s in S11_G3_SEEDS}
    ),
    **{stage: set(runs) for stage, runs in PLANNED_RUNS.items()},
}
# Config file of an agreement run, by the word in its tag
AGREEMENT_CONFIGS = {None: BASE_CONFIG, "pair2": "scripts/s8/configs/pair2.yaml", NATURAL: BASE_CONFIG}


def agreement_tokens(stage: str) -> int:
    """The largest number of new tokens of the agreement runs of a stage."""
    return ANSWER_LIMITS.get(stage, AGREEMENT_MAX_TOKENS)


def word_settings(stage: str, word: str, depth: int | None) -> dict[str, object]:
    """The settings that a word of a tag stands for in a stage. Only the word natural means another value in another stage. Outside the
    stages of ANSWER_LIMITS it means none, and preflight.py refuses it there."""
    if word == NATURAL:
        return {"dataset.max_new_tokens": ANSWER_LIMITS[stage]} if stage in ANSWER_LIMITS else {}
    return VARIANTS[word](depth)


def seeds_of_other_stages(stage: str) -> dict[int, str]:
    """Seed -> a stage that has it already, over all other stages with the same verifier. A stage without its tags in STAGE_TAGS has the
    seeds 1, 2 and 3. A stage of SAME_SEEDS and its partner do not count for each other."""
    out = dict.fromkeys((1, 2, 3), "the first stages")
    for other, tags in STAGE_TAGS.items():
        if other != stage and SAME_SEEDS.get(stage) != other and SAME_SEEDS.get(other) != stage:
            out |= {int(tag.rsplit("_s", 1)[1]): other for tag in tags if tag.startswith(f"{stage_mode(stage)}_")}
    return out


_WORDS = "|".join(map(re.escape, VARIANTS))
TAG_RE = re.compile(
    r"^(?P<mode>native|fanout)_(?:(?P<fixed>static|fcfs)_depth(?P<depth>\d+)|(?P<lift>lift)|(?P<lag>lag)|(?P<beta1>beta1)|(?P<goodspeed>goodspeed)|(?P<wisp>wisp_stop|wisp_nostop))"
    r"_n(?P<n>\d+)(?:_tail(?P<tail>\d+))?(?P<words>(?:_(?:" + _WORDS + r"))*)"
    r"(?:_x(?P<x>\d+(?:\.\d+)?))?_s(?P<seed>\d+)(?P<repeat>_repeat)?$"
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


def paper_layout_for_n(n: int) -> dict[str, int]:
    """Questions per client and catalog size of the rows of the paper."""
    for largest, questions in ((16, 80), (24, 50), (64, 20), (128, 10)):
        if n <= largest:
            return {"questions_per_client": questions, "population_n_max": largest}
    raise ValueError(f"no layout for N = {n}")


def paper_x(mode: str, n: int, arm: str) -> float | None:
    """Target rate x of an arm in the rows of the paper. None if there is no row at this load."""
    fixed = arm.startswith(("static_", "fcfs_"))
    return PAPER_X_FIXED_DEPTH.get((mode, n), PAPER_X[mode].get(n)) if fixed else PAPER_X[mode].get(n)


def second_x(mode: str, n: int, arm: str, stage: str | None = None) -> float | None:
    """Second target rate of an arm at a load, in the given stage. None if the arm has none there."""
    if arm == "lift":
        return LIFT_STAGE_X[stage].get((mode, n)) if stage in LIFT_STAGE_X else LIFT_SECOND_X.get((mode, n))
    return WISP_SECOND_X.get((mode, n), {}).get(arm)


def paper_reference_key(mode: str, arm: str) -> str:
    """Key of an arm in PAPER_REFERENCE_FILE. The two wisp arms share one line; lag/beta1 share lift."""
    if arm in ("wisp_stop", "wisp_nostop"):
        return f"{mode}_wisp"
    if arm in ("lag", "beta1"):
        return f"{mode}_lift"
    return f"{mode}_{arm}"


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
        if gate not in GATES:
            raise ValueError(f"{path}:{number}: gate must be {', '.join(GATES[:-1])} or {GATES[-1]}, got {gate!r}")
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


def split_name(dataset: str, split: str) -> str:
    """Name of a split in --split-rows and in messages. The splits of GSM8K have no dataset in their name."""
    return split if dataset == "gsm8k" else f"{dataset}/{split}"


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
