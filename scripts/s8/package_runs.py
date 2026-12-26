"""Package the runs of one s8 stage into sealed tarballs.

For every run of the stage (scripts/s8/stages.txt and its lists) found in
results/s8/<stage>/runs/:

* v2_smoke runs: the raw rounds CSV is reduced to REDUCED_COLUMNS (plus
  TOKEN_COLUMNS for the native stages in TOKEN_STAGES, PAPER_COLUMNS for
  the stages in PAPER_STAGES, WAIT_COLUMNS for those in WAIT_STAGES,
  the columns of OPTION_COLUMNS for a run with their option or
  whose rounds file has them, and STALL_COLUMNS for a run with
  simulation.stall_event) and
  gzipped, one line per round. The written file is then read back with the csv module and compared with the raw file,
  cell by cell: the same text, or the same double bit for bit. If one cell
  differs, the stage gets no tarball at all (exit 4), and the run and the
  columns are named, without any value. sanity.txt
  records the layout of the run (LAYOUT ONLY: exit code, commit, clean tree,
  job, slot, companion runs, tail, split, prompt catalog hash, population
  fingerprint, client parameters, run-out counts, static depth check, and the
  models, limits, target x and device speeds of the run YAML), and at the
  end the pandas version and the sha256 of this file. It holds
  no rate, goodput, batch size, wait, accepted length or question count
  (runs with the word natural: see below).
* runs with an option in REPORTED_OPTIONS or with simulation.stall_event:
  sanity.txt has a problem if the program did not report the option with its
  value at the start (lag_rule_startup in run_config.json), or if the run does
  not have exactly one late round, of the client that was set. A program without
  these options ignores them silently.
  In summary.json, stall_removed_events is a part of expired_events: a reader
  that adds the two lists counts every removal by the repair twice.
* runs of the stages in PLANS and CNN_STAGES of s8_common: these are problems
  too, and not only lines of sanity.txt: exit is not 0, tree_clean is not yes,
  the run YAML differs from the list line of the tag, the rounds were made with
  another window than that of the YAML, the rounds file does not have the number
  of rounds that the run log says, the run log has bytes that are not text,
  summary.json or run_config.json is missing or cannot be read, the clients of
  the run were not all checked against the population file (with the word drawn
  in the tag: against the clients of the seed, s8_common.drawn_clients), a client
  differs from it, a client had no question left, a prompt is not in the catalog, the
  commit is not that of the other runs of the stage, lag_price_ratio is empty in a
  run with lag_rule_price_profile, the columns of the shared acceptance are empty
  in the first round of a client that joined, or are not empty for a client that
  was there from the start, the columns of lag_rule_shorten_to_fit are empty or
  do not fit the positions of a batch, a round of a run with that option accepted
  more tokens than were verified, or the repair for a client whose
  request does not arrive removed another client than that of
  simulation.stall_event, or did not remove that one exactly once.
* a run whose rounds file has no rounds, or ends inside a line, is a problem. It
  is packed without rounds, and the other runs of the stage as usual.
* if anything else goes wrong while a run is packed, the run and the error are
  named, its package holds what could be packed, and the other runs follow.
* native runs of the lag rule in the stages of s8_common.PLANS: the number of
  rounds that are not at full depth, and a problem if there is one in a run with
  the depth set 0 to 4. With controller.lag_rule_first_requests the first round of
  each client that joins later has depth 0 instead.
* runs with the wisp scheduler: wisp_decisions.csv, gzipped as written. A run
  without it, or with another number of rows than rounds, is a problem.
* agreement runs: the output CSV and meta.json as written, plus sanity.txt.
* runs with the word natural (the stages in NATURAL_STAGES of s8_common, and the agreement runs of s17_answers): sanity.txt also has the
  number of answers, how many ended at the end token and how many at the limit, and their lengths in tokens. These are properties of the
  model and the prompts. For the simulator runs it has the number of new questions in a batch after the warmup, too. It is a problem if an
  answer stops anywhere else, if a token stands behind the end token, if a question does not start fresh, or if a column with the time of
  the server's own computations (WORK_COLUMNS) is missing or empty.

The run log, run YAML, run_config.json, summary.json and smoke_summary.json go
into the tarball as they are. Nothing about the content is printed: the output is
one line per run (packaged or missing, with its exit code) and one per tarball
(path and sha256 of the tarball). Nothing is written into the output folder of
the stage: the raw rounds CSVs stay where they are, as they are.

  bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py STAGE [--population FILE]
      [--outdir OUTPUT_FOLDER_OF_THE_STAGE] [--dest FOLDER]

Tarballs: results/s8/packages/s8_<stage>_<group>.tar.gz, one group per stage
except loadsweep, whose *_repeat run is packed alone in its own tarball.
Exit codes: 0 packed; 1 a run has a problem (in its sanity.txt); 3 a run is
missing; 4 a written rounds file differs from its raw file, no tarball written.
In the stages of PLANS and CNN_STAGES code 4 is not used: such a run is a problem
like any other, without rounds in the package.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_run_config as crc  # noqa: E402
import s8_common as kc  # noqa: E402

REDUCED_COLUMNS = [
    # identity
    "N", "seed", "client_id", "sample_id", "round_id", "population_fingerprint",
    # batch
    "verification_batch_id", "verification_batch_size", "verification_batch_token_cost",
    "verification_batch_service_ms", "verification_batch_measured_service_ms",
    # round
    "selected_gamma", "gamma", "accepted_length", "acceptance_right_censored", "useful_tokens",
    "generated_for_sample", "max_new_tokens", "reached_eos",
    # times
    "draft_latency_ms", "upload_ms", "download_ms", "server_arrival_ms", "batch_ready_ms",
    "batch_start_ms", "verify_finish_ms", "client_receive_ms", "wall_clock_time_ms",
    # client
    "rtt_ms", "draft_tokens_per_second", "draft_fixed_latency_ms",
    # window
    "experiment_warmup_end_ms", "experiment_measurement_end_ms", "in_measurement_window",
]
# The stages in PAPER_STAGES also name the policy and the batch order in every round, so that the rounds of one arm
# can be read without the run YAML.
PAPER_COLUMNS = ["controller_policy", "verification_scheduler"]
# The stages in WAIT_STAGES also keep the state of the verifier's queue and of the clients when the batch was formed. In
# check_draft_overlap.py every run needs both columns.
WAIT_STAGES = {"wisp_fanout_wait"}
WAIT_COLUMNS = ["verification_batch_eligible", "verification_batch_clients_drafting"]
# Diagnostics retained on controller.lag_rule=true runs (G8.3 + server_queue_before for Q4).
LAG_COLUMNS = [
    "draft_start_ms",
    "server_queue_before",
    "lag_decision_time_ms",
    "lag_batch_complete_time_ms",
    "lag_skipped_batches",
    "lag_guard_fired",
    "lag_guard_overdue_placed",
    "lag_pre_trunc_depth",
    "lag_active_set_size",
    "lag_batch_active_set_size",
    "lag_hold_evaluated",
    "lag_hold_applied",
    "lag_hold_chosen_g",
    "lag_g1",
    "lag_g0",
    "lag_z",
    "lag_L_i",
    "lag_d",
    "lag_n_i",
    "lag_fill",
    "lag_Pi_i",
    "lag_Tbar",
    "lag_Pbar",
    "lag_kbar",
    "lag_obs_n",
]
# The program writes these only in a run with controller.lag_rule_depth_form, and in one with controller.lag_rule_price_profile. They
# are kept if the option is set or the rounds file has at least one of its columns, and then all of them must be there.
LAG_FORM_COLUMNS = ["lag_y", "lag_term", "lag_form_reaction", "lag_form_half_round"]
LAG_PRICE_COLUMNS = ["lag_price_ratio"]
# With controller.lag_rule_shared_acceptance: text, one number per position joined by commas, and empty in a round whose depth was
# chosen with the client's own estimate.
LAG_SHARED_COLUMNS = ["lag_shared_up", "lag_shared_accepted", "lag_shared_rejected"]
# With controller.lag_rule_shorten_to_fit: whether the batch of the round was shortened, how many drafted tokens it lost, and how many of
# them are of this round. gamma stays the drafted number; verification_batch_token_cost counts the verified positions.
LAG_SHORTEN_COLUMNS = ["lag_shorten_acted", "lag_shorten_dropped", "lag_shorten_own_dropped"]
OPTION_COLUMNS = {"lag_rule_depth_form": LAG_FORM_COLUMNS, "lag_rule_price_profile": LAG_PRICE_COLUMNS,
                  "lag_rule_shared_acceptance": LAG_SHARED_COLUMNS, "lag_rule_shorten_to_fit": LAG_SHORTEN_COLUMNS}
# Option of the controller -> its name in the record that the program writes at its start
REPORTED_OPTIONS = {"stall_repair": "stall_repair", "lag_rule_depth_form": "depth_form", "lag_rule_first_requests": "first_requests",
                    "lag_rule_price_profile": "price_profile", "lag_rule_shared_acceptance": "shared_acceptance",
                    "lag_rule_shorten_to_fit": "shorten_to_fit"}
# Every run with simulation.stall_event also keeps the delay of the request of every round.
STALL_COLUMNS = ["stall_delay_ms"]
# How long the server's own computations took in a round, elapsed and as processor time of the thread: the choice of a draft length, the
# weight of a request, the updates after a receipt, the choice of a batch and the update after it. The last two are those of the whole
# batch, repeated in each of its rounds. None of them enters the virtual clock.
WORK_COLUMNS = [f"work_{part}_{kind}" for part in ("depth", "request", "receipt", "batch", "batch_update") for kind in ("ms", "cpu_ms")]
TOKEN_COLUMNS = ["committed_token_ids", "proposed_token_ids"]
TOKEN_STAGES = {"smoke", "tailcheck", "tailscan", "depthpair_tight", "depthloads_tight", "pair2_batchtime",
                "slower_devices", "pair2_depths", "pair2_curve_n16", "pair2_depths_n32", "pair2_curve_n32"}
DERIVED_COLUMNS = ("N", "seed")   # filled from the run YAML when the rounds file lacks them (reduce_rounds)
RUN_OUT_GAP_MS = 5000.0
PARAM_TOLERANCE = 0.001  # the population file has three decimals
UNREAD_FILES = ("summary.json", "run_config.json")
DECISION_LOG = "wisp_decisions.csv"
# The packager as it runs, named in every sanity.txt
PACKAGER_SHA256 = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


class RoundsDiffer(Exception):
    """The written rounds file differs from the raw one. The message holds column names only, never a value."""


def group_of(stage: str, tag: str) -> str:
    if stage == "loadsweep":
        return "repeat" if tag.endswith("_repeat") else "main"
    return "all"


def stall_event_of(run_cfg: dict | None) -> dict | None:
    """simulation.stall_event of a run, None if it has none."""
    event = (run_cfg or {}).get("simulation", {}).get("stall_event")
    return None if event in (None, "none") else event


def option_problems(cfg: dict, df: pd.DataFrame, run_config: Path) -> list[str]:
    """What was set against what the program did: the options that it reported at its start, and its late rounds."""
    problems = []
    ctl = cfg.get("controller", {})
    wanted = {option: ctl[option] for option in REPORTED_OPTIONS if ctl.get(option) not in (None, False)}
    if wanted:
        try:
            report = json.loads(run_config.read_text(encoding="utf-8"))
        except (OSError, ValueError):   # missing, or cut off: no report
            report = None
        startup = report.get("lag_rule_startup") if isinstance(report, dict) else None
        for option, value in wanted.items():
            if not isinstance(startup, dict) or startup.get(REPORTED_OPTIONS[option]) != value:
                shown = str(value).lower() if isinstance(value, bool) else value
                problems.append(f"controller.{option} is {shown}, but the program did not report it at its start")
    event = stall_event_of(cfg)
    if event is not None:
        late = df[df["stall_delay_ms"] > 0]["client_id"].tolist() if "stall_delay_ms" in df.columns else []
        if late != [event["client"]]:
            problems.append(f"stall event: expected one late round, of client {event['client']}, "
                            f"found late rounds of clients: {', '.join(map(str, late)) or 'none'}")
    return problems


def is_main_stage(stage: str) -> bool:
    return stage in kc.PLANS or stage in kc.CNN_STAGES


def commits_of(outdir: Path, tags: list[str]) -> dict[str, str]:
    """tag -> commit of the job that made it, over the runs that are there and whose .meta file can be read."""
    found = {}
    for tag in tags:
        path = outdir / "runs" / f"{tag}.meta"
        if path.is_file():
            try:
                meta = read_keyvalues(path)
                found[tag] = slot_meta(outdir, meta.get("job", ""), meta.get("slot", "")).get("commit", "missing")
            except (OSError, ValueError):   # package_run names this run and the error; it is no reason to doubt the others
                continue
    return found


def commit_problems(tag: str, commits: dict[str, str]) -> list[str]:
    """A run whose commit is not the one of most runs of its stage. Without a most frequent one, every run has the problem."""
    counts = Counter(commits.values()).most_common()
    if len(counts) < 2 or tag not in commits or (commits[tag] == counts[0][0] and counts[0][1] > counts[1][1]):
        return []
    others = ", ".join(sorted(commit for commit, _ in counts if commit != commits[tag]))
    return [f"commit={commits[tag]}, other runs of the stage have {others}"]


def main_stage_problems(fields: dict, cfg: dict, summary: Path) -> list[str]:
    """What makes a run of the stages in PLANS and CNN_STAGES unusable or doubtful, from its sanity fields and its summary.json."""
    problems = [f"{key}={fields[key]}" for key, good in (("exit", "0"), ("tree_clean", "yes")) if fields[key] != good]
    clients = int(cfg["simulation"]["num_clients"])
    if "clients_checked" not in fields:
        problems.append("the clients were not checked: no population file")
    else:
        if fields["clients_checked"] != clients:
            problems.append(f"clients_checked={fields['clients_checked']} of {clients}")
        if fields["clients_param_mismatch"]:
            problems.append(f"clients_param_mismatch={fields['clients_param_mismatch']}")
    # with cycle_prompts a client starts its questions again after the last one
    if fields.get("clients_catalog_ran_out", 0) and cfg["simulation"].get("cycle_prompts") is not True:
        problems.append(f"clients_catalog_ran_out={fields['clients_catalog_ran_out']}")
    outside = fields.get("rows_prompt_not_in_catalog", "not checked")
    if outside != 0:
        problems.append(f"rows_prompt_not_in_catalog={outside}")
    if cfg.get("controller", {}).get("stall_repair") is True:
        event = stall_event_of(cfg)
        expected = [] if event is None else [event["client"]]
        try:
            removed = [int(entry[0]) for entry in json.loads(summary.read_text(encoding="utf-8"))["lag_rule"]["stall_removed_events"]]
        except (OSError, ValueError, KeyError, TypeError, IndexError):   # missing, cut off, or of another program
            problems.append("stall repair: summary.json has no list of the removed clients")
        else:
            if removed != expected:
                problems.append(f"stall repair: expected removed clients: {', '.join(map(str, expected)) or 'none'}, "
                                f"found: {', '.join(map(str, removed)) or 'none'}")
    return problems


def settings_problems(stage: str, tag: str, cfg: dict, df: pd.DataFrame) -> list[str]:
    """The run YAML against the one that the shipped list line of the tag builds, key by key, and the window of the rounds against that of
    the YAML. preflight.py compares the same lines with the words of the tag."""
    try:
        _, mode, line = crc.line_of_tag(tag, stage)
        wanted = crc.pf.flatten(crc.config_of_line(mode, line))
    except SystemExit as exc:   # the tag is in no list, or the line cannot be built
        return [f"the settings were not compared: {exc}"]
    have = crc.pf.flatten(cfg)
    # the program writes the size of the catalog over dataset.num_questions when it starts, and the packager checks the output path itself
    skipped = {"simulation.output_csv", "dataset.num_questions"}
    problems = [f"{key} is {have.get(key, crc.ABSENT)}, the list line says {wanted.get(key, crc.ABSENT)}"
                for key in sorted((have.keys() | wanted.keys()) - skipped) if have.get(key, crc.ABSENT) != wanted.get(key, crc.ABSENT)]
    window = cfg.get("experiment", {})
    start = 1000.0 * float(window.get("warmup_seconds", 0.0))
    end = start + 1000.0 * float(window.get("measurement_seconds", 0.0))
    for column, time in (("experiment_warmup_end_ms", start), ("experiment_measurement_end_ms", end)):
        if column in df.columns and not (df[column] == time).all():
            problems.append(f"{column} of the rounds is not {time:g}, as in the run YAML")
    return problems


def ratio_problems(cfg: dict, df: pd.DataFrame) -> list[str]:
    """The program writes the measured ratio of the price into every round of a run with a price profile."""
    if cfg.get("controller", {}).get("lag_rule_price_profile") is None or "lag_price_ratio" not in df.columns:
        return []   # option_problems and the list of missing columns name a run without the column
    empty = int(df["lag_price_ratio"].isna().sum())
    return [f"lag_price_ratio is empty in {empty} of {len(df)} rounds"] if empty else []


def shared_problems(cfg: dict, df: pd.DataFrame) -> list[str]:
    """With the shared acceptance, the first round of every client that joined was chosen with it, and no round of a client that was there
    from the start. Its later rounds have empty cells once its own estimate is used."""
    if cfg.get("controller", {}).get("lag_rule_shared_acceptance") is not True or not set(LAG_SHARED_COLUMNS) <= set(df.columns):
        return []   # the list of missing columns names a run without them
    filled = df[LAG_SHARED_COLUMNS].notna()
    first = df.sort_values("draft_start_ms", kind="stable").groupby("client_id").head(1)
    joined = first[first["draft_start_ms"] > 0.0]
    empty = int((~filled.loc[joined.index].all(axis=1)).sum())
    others = int(filled[~df["client_id"].isin(joined["client_id"])].any(axis=1).sum())
    return ([f"shared acceptance: not used in the first round of {empty} of {len(joined)} clients that joined"] if empty else []) + \
        ([f"shared acceptance: used in {others} rounds of clients that were there from the start"] if others else [])


def shorten_problems(cfg: dict, df: pd.DataFrame) -> list[str]:
    """With the option that shortens drafts, every round says what its batch lost, and the positions of a batch are the drafted tokens
    less the lost ones, plus one for each request. A batch of which some rounds are not in the file is not summed. No round accepts
    more tokens than were verified: a server that verifies whole drafts and logs the shorter ones would show tokens that no batch
    paid for, and every sum would still fit."""
    needed = {*LAG_SHORTEN_COLUMNS, "verification_batch_id", "verification_batch_size", "verification_batch_token_cost", "gamma",
              "accepted_length"}
    if cfg.get("controller", {}).get("lag_rule_shorten_to_fit") is not True or not needed <= set(df.columns):
        return []   # the list of missing columns names a run without them
    empty = int(df[LAG_SHORTEN_COLUMNS].isna().any(axis=1).sum())
    if empty:
        return [f"shortened drafts: empty cells in {empty} of {len(df)} rounds"]
    verified = df["gamma"] - df["lag_shorten_own_dropped"]
    acted = df["lag_shorten_acted"].astype(str) == "True"
    batches = df[sorted(needed)].assign(positions=verified + 1, acted=acted).groupby("verification_batch_id")
    whole = batches.size() == batches["verification_batch_size"].first()
    sums, said = batches[["positions", "lag_shorten_own_dropped"]].sum(), batches[["verification_batch_token_cost", "lag_shorten_dropped", "acted"]].first()
    wrong = whole & ((sums["positions"] != said["verification_batch_token_cost"]) | (sums["lag_shorten_own_dropped"] != said["lag_shorten_dropped"])
                     | (said["acted"] != (said["lag_shorten_dropped"] > 0)))
    problems = [f"shortened drafts: the lost tokens do not fit the positions of {int(wrong.sum())} batches"] if wrong.any() else []
    over = int((df["accepted_length"] > verified).sum())
    if over:
        problems.append(f"shortened drafts: {over} rounds accepted more tokens than were verified")
    return problems


def record_problems(artifacts: Path) -> list[str]:
    """summary.json and run_config.json, which the program writes in every run: missing, or cut off or damaged."""
    problems = []
    for name in UNREAD_FILES:
        path = artifacts / name
        if not path.is_file():
            problems.append(f"{name} missing")
            continue
        try:
            whole = isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        except (OSError, ValueError):
            whole = False
        problems += [] if whole else [f"{name} cannot be read"]
    return problems


def log_problems(rounds: int, log: Path) -> list[str]:
    """A run log with bytes that are not text, and another number of rounds than the program wrote. It puts that number into the run log
    after the rounds file."""
    content = log.read_bytes() if log.is_file() else b""
    text = content.decode("utf-8", errors="replace")
    problems = ["the run log has bytes that are not text"] if text.encode("utf-8") != content or b"\0" in content else []
    said = re.findall(r"^Wrote (\d+) records to ", text, re.M)
    if len(said) != 1:
        return [*problems, "the run log does not say once how many rounds were written"]
    return problems if rounds == int(said[0]) else [*problems, f"the rounds file has {rounds} rounds, the run log says {said[0]}"]


def unreadable(path: Path) -> str | None:
    """Why the rounds of a file cannot be packed: it has no line after its header, or it was cut off inside a line."""
    lines, last = 0, b""
    with path.open("rb") as handle:
        for line in handle:
            lines += bool(line.strip())
            last = line
    if lines < 2:
        return "the rounds file has no rounds"
    return None if last.endswith(b"\n") else "the rounds file ends inside a line"


def native_depth_violations(df: pd.DataFrame, cfg: dict) -> int:
    """Rounds of a native run of the lag rule at another depth than the largest of its set. With controller.lag_rule_first_requests, the
    first round of a client that was not there from the start has depth 0, and any other depth of it counts too."""
    full = max(cfg["controller"]["gamma_choices"])
    expected = pd.Series(full, index=df.index)
    if cfg["controller"].get("lag_rule_first_requests") is True:
        first = df.sort_values("draft_start_ms", kind="stable").groupby("client_id").head(1)
        expected[first.index[first["draft_start_ms"] > 0.0]] = 0
    return int((df["selected_gamma"].astype(int) != expected).sum())


# --- answers that end by themselves -------------------------------------------------

def _length_fields(lengths: pd.Series, ended: pd.Series) -> dict[str, object]:
    """How many answers there are, how they ended, and their lengths in tokens."""
    count, cut = len(lengths), int((~ended).sum())
    out: dict[str, object] = {"answers_ended_by_end_token": count - cut, "answers_cut_at_limit": cut,
                              "answers_share_cut": f"{cut / count:.4f}" if count else "no answer"}
    if count:
        out["answer_tokens_min_median_mean_max"] = f"{lengths.min():g}, {lengths.median():g}, {lengths.mean():.1f}, {lengths.max():g}"
    return out


def _ids(cell: object) -> list[int]:
    """Token ids of one cell of the rounds file."""
    return [int(token) for token in json.loads(str(cell))]


def natural_answers(df: pd.DataFrame, limit: int) -> tuple[dict[str, object], list[str]]:
    """The answers of a run with the word natural, from its raw rounds: (lines of sanity.txt, problems). limit: of its stage. An answer is a group of rounds of
    one client with one sample id. It is finished if its last round has the end token or reaches the limit, and only the last answer of a
    client may be unfinished: the run stops during it."""
    needed = {"client_id", "sample_id", "prompt", "round_id", "useful_tokens", "generated_for_sample", "max_new_tokens", "reached_eos",
              "accepted_length", "gamma", "draft_start_ms", "batch_start_ms", "experiment_warmup_end_ms", "verification_batch_id",
              "history_token_ids", *TOKEN_COLUMNS}
    if lacking := sorted(needed - set(df.columns)):
        return {}, [f"the answers were not checked, columns missing: {','.join(lacking)}"]
    rounds = df[sorted(needed)].sort_values(["client_id", "draft_start_ms"], kind="stable").reset_index(drop=True)
    end = _bool(rounds["reached_eos"])
    start = (rounds["client_id"] != rounds["client_id"].shift()) | (rounds["sample_id"] != rounds["sample_id"].shift())
    answers = rounds.assign(answer=start.cumsum(), end=end).groupby("answer")
    last = answers.tail(1)
    at_limit = last["generated_for_sample"] >= limit
    finished = last[last["end"] | at_limit]
    committed, history = rounds["committed_token_ids"].map(_ids), rounds["history_token_ids"].map(_ids)
    proposed = rounds["proposed_token_ids"].map(_ids)

    problems = []

    def check(wrong: pd.Series | int, what: str) -> None:
        if count := int(wrong if isinstance(wrong, int) else wrong.sum()):
            problems.append(f"answers: {what}: {count}")

    check(rounds["max_new_tokens"] != limit, f"rounds with a limit other than {limit}")
    check(rounds["round_id"] != answers.cumcount(), "rounds whose number is not their place in the answer")
    check(rounds["generated_for_sample"] != answers["useful_tokens"].cumsum(), "rounds whose tokens do not add up to the length so far")
    check(rounds["generated_for_sample"] > limit, "rounds beyond the limit")
    check(committed.map(len) != rounds["useful_tokens"], "rounds with another number of tokens than they count")
    # the history is written after the round: the tokens of this answer so far, and none of the question before
    check(sum(now != ([] if fresh else earlier) + new for now, earlier, new, fresh in zip(history, [[], *history[:-1]], committed, start)),
          "rounds that did not start from the tokens of this answer alone")
    check(sum(a[:k] != p[:k] for a, p, k in zip(committed, proposed, rounds["accepted_length"].astype(int))),
          "rounds that accepted other tokens than were drafted")
    check(rounds["accepted_length"] > rounds["gamma"], "rounds that accepted more tokens than were drafted")
    # what follows the end of an answer: another question, with another prompt, or nothing
    inside = ~rounds.index.isin(last.index)
    check(inside & (end | (rounds["generated_for_sample"] >= limit)), "rounds after which a finished answer went on")
    not_last_of_client = last["client_id"] == last["client_id"].shift(-1)
    check(not_last_of_client & ~(last["end"] | at_limit), "answers that stopped before the end token and the limit")
    first = rounds[start]
    check(first.duplicated("sample_id"), "questions that came twice")
    check((first["client_id"] == first["client_id"].shift()) & (first["prompt"] == first["prompt"].shift()), "questions with the prompt of the one before")
    # the end token itself: one token id, last in its round, and nowhere else
    ids = {tokens[-1] for tokens in committed[end] if tokens}
    if len(ids) > 1:
        problems.append(f"answers: the end token has {len(ids)} ids")
    check(sum(not tokens for tokens in committed[end]), "rounds that ended an answer without a token")
    check(sum(bool(ids & set(tokens[:-1] if stop else tokens)) for tokens, stop in zip(committed, end)),
          "rounds with the end token before their last token")
    for column in WORK_COLUMNS:
        if column in df.columns and (empty := int(pd.to_numeric(df[column], errors="coerce").isna().sum())):
            problems.append(f"{column} is empty in {empty} rounds")

    fields: dict[str, object] = {"answers_started": int(start.sum()), "answers_finished": len(finished),
                                 **_length_fields(finished["generated_for_sample"], finished["end"])}
    later = rounds[rounds["batch_start_ms"] >= rounds["experiment_warmup_end_ms"]]
    new = (later["round_id"] == 0).groupby(later["verification_batch_id"]).sum()
    fields["batches_after_warmup"] = len(new)
    fields["batches_with_a_new_question"] = int((new > 0).sum())
    fields["new_questions_in_such_a_batch_mean"] = f"{new[new > 0].mean():.3f}" if (new > 0).any() else "no such batch"
    return fields, problems


def natural_lengths(rows: pd.DataFrame, info: dict, limit: int) -> tuple[dict[str, object], list[str]]:
    """The same for the answers of the model alone, from the output of agreement_by_position.py, one row per position."""
    problems = [] if info.get("max_tokens") == limit else [f"max_tokens={info.get('max_tokens')}, not {limit}"]
    end, lengths = rows["target_is_eos"] == 1, rows["continuation_tokens"]
    last = rows["pos"] == lengths - 1
    answers = rows[last]
    if len(answers) != info.get("num_prompts") or len(rows) != int(answers["continuation_tokens"].sum()):
        problems.append(f"answers: {len(answers)} of {info.get('num_prompts')} prompts, or positions are missing")
    ended = end[last]
    for wrong, what in ((end & ~last, "positions with the end token before the last one"),
                        (~ended & (answers["continuation_tokens"] < limit), "answers that stopped before the end token and the limit"),
                        (answers["continuation_tokens"] > limit, "answers beyond the limit")):
        if count := int(wrong.sum()):
            problems.append(f"answers: {what}: {count}")
    return {"answers": len(answers), **_length_fields(answers["continuation_tokens"], ended)}, problems


# --- reduction ---------------------------------------------------------------

def reduce_rounds(df: pd.DataFrame, run_cfg: dict | None, with_tokens: bool,
                  paper_stage: bool = False, wait_stage: bool = False,
                  lag_run: bool = False, natural_stage: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Every round, with a fixed column list. N and seed come from the run YAML when the rounds
    file lacks them. Returns the reduced frame and the missing columns."""
    df = df.copy()
    if run_cfg is not None:
        sim = run_cfg["simulation"]
        if "N" not in df.columns:
            df["N"] = int(sim["num_clients"])
        if "seed" not in df.columns:
            df["seed"] = int(sim["seed"])
    wanted = REDUCED_COLUMNS + (PAPER_COLUMNS if paper_stage else [])
    wanted += (WAIT_COLUMNS if wait_stage else []) + (LAG_COLUMNS if lag_run else [])
    for option, columns in OPTION_COLUMNS.items():
        # an option that is written as false is off, and the program then writes no column of it
        if lag_run and (set(columns) & set(df.columns) or (run_cfg or {}).get("controller", {}).get(option) not in (None, False)):
            wanted += columns
    wanted += STALL_COLUMNS if stall_event_of(run_cfg) is not None else []
    wanted += WORK_COLUMNS if natural_stage else []
    wanted += TOKEN_COLUMNS if with_tokens else []
    missing = [c for c in wanted if c not in df.columns]
    return df[[c for c in wanted if c in df.columns]], missing


def read_raw_rounds(path: Path) -> pd.DataFrame:
    """The raw rounds CSV with every float the exact double of its text. The default parser of pandas before 3 can
    read a number one or two ULP away from what the simulator wrote."""
    with warnings.catch_warnings():
        # pandas 3 parses exactly by default and only warns that the argument is no longer needed
        warnings.filterwarnings("ignore", message=".*float_precision.*deprecated")
        return pd.read_csv(path, low_memory=False, float_precision="round_trip")


def _same_cell(written: str, raw: str) -> bool:
    """The same text, or two numbers that parse to the same double bit for bit. An empty cell equals only an empty
    cell, and NaN only NaN."""
    if written == raw:
        return True
    if not written or not raw:
        return False
    try:
        return struct.pack("<d", float(written)) == struct.pack("<d", float(raw))
    except ValueError:
        return False


def rounds_differences(raw_csv: Path, written_gz: Path, run_cfg: dict | None) -> list[str]:
    """Columns of the written rounds file in which a cell differs from the raw rounds file, read with the csv module and
    not with pandas. A derived column is compared with the value of the run YAML. Empty if the two agree."""
    csv.field_size_limit(2**31 - 1)   # token ids and prompts can be long
    sim = (run_cfg or {}).get("simulation", {})
    derived = {"N": sim.get("num_clients"), "seed": sim.get("seed")}
    differ: dict[str, None] = {}
    try:
        with raw_csv.open(newline="", encoding="utf-8") as raw_handle, \
                gzip.open(written_gz, "rt", newline="", encoding="utf-8") as written_handle:
            raw_rows = (row for row in csv.reader(raw_handle) if row)
            written_rows = (row for row in csv.reader(written_handle) if row)
            raw_header, header = next(raw_rows, []), next(written_rows, [])
            position = {}
            for index, name in enumerate(raw_header):
                position.setdefault(name, index)
            sources = []
            for name in header:
                if name in position:
                    sources.append((name, position[name], None))
                elif name in DERIVED_COLUMNS and derived[name] is not None:
                    sources.append((name, None, str(int(derived[name]))))
                else:
                    differ[f"{name} (not in the raw file)"] = None
            if len(set(header)) != len(header):
                differ["the header (a column twice)"] = None
            for raw_row, row in itertools.zip_longest(raw_rows, written_rows):
                if raw_row is None or row is None:
                    differ["the number of rows"] = None
                    break
                for column, (name, index, fixed) in enumerate(sources):
                    cell = row[column] if column < len(row) else ""
                    expected = fixed if index is None else (raw_row[index] if index < len(raw_row) else "")
                    if not _same_cell(cell, expected):
                        differ[name] = None
    except (OSError, UnicodeDecodeError, csv.Error, EOFError) as exc:
        return [f"the files could not be read for the comparison ({type(exc).__name__})"]
    return list(differ)


# --- layout checks for sanity.txt -----------------------------------------------

def _bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin(["true", "1"])


def run_out_counts(df: pd.DataFrame, n: int, qpc: int) -> tuple[int, int]:
    """(clients that finished the last question of their catalog block, clients whose last in-window
    receive is more than 5 s before the window end or who have none)."""
    ran_out = 0
    for _, g in df.groupby("client_id"):
        g = g.sort_values("client_receive_ms", kind="stable")   # not round_id, which begins at 0 again with each question
        last = g.iloc[-1]
        finished = str(last["reached_eos"]).lower() in ("true", "1") or \
            int(last["generated_for_sample"]) >= int(last["max_new_tokens"])
        if g["sample_id"].nunique() >= qpc and finished:
            ran_out += 1
    win = df[_bool(df["in_measurement_window"])]
    end = float(df["experiment_measurement_end_ms"].iloc[0])
    last_receive = win.groupby("client_id")["client_receive_ms"].max()
    early = int((end - last_receive > RUN_OUT_GAP_MS).sum()) + (n - int(last_receive.size))
    return ran_out, early


def static_depth_violations(df: pd.DataFrame, depth: int) -> int:
    """Rounds of a static arm whose depth is neither the fixed depth nor the
    simulator's cut of the last round, min(depth, remaining - 1)."""
    before = df["generated_for_sample"].astype(int) - df["useful_tokens"].astype(int)
    expected = (df["max_new_tokens"].astype(int) - before - 1).clip(upper=depth, lower=0)
    bad = (df["gamma"].astype(int) != expected) | (df["selected_gamma"].astype(int) != depth)
    return int(bad.sum())


def device_settings(cfg: dict) -> tuple[tuple[float, float], float | None]:
    """(range of the drafting speed, factor by which every device is slower than the standard one).
    The speeds are drawn uniformly from the range, so a range with both ends divided by one factor
    slows every client by exactly that factor. None if the two ends give different factors."""
    low, high = map(float, cfg.get("clients", {}).get("draft_tokens_per_second_range", kc.STANDARD_DEVICES))
    if low <= 0.0 or high <= 0.0:
        return (low, high), None
    factor = kc.STANDARD_DEVICES[0] / low
    same = math.isclose(factor, kc.STANDARD_DEVICES[1] / high, rel_tol=1e-9)
    return (low, high), round(factor, 9) if same else None


def client_settings(cfg: dict) -> tuple[float | None, list[float]]:
    """(round trip of every client in ms, None if it is drawn as for the standard clients; factor of the drafting speed of each client
    by number, empty without clients.draft_speed_factors). The clients of a factor are a block by number, and all blocks are equal."""
    clients, n = cfg.get("clients", {}), int(cfg["simulation"]["num_clients"])
    low, high = map(float, clients.get("rtt_ms_range", (0.0, 1.0)))
    factors = clients.get("draft_speed_factors") or []
    return low if low == high else None, [float(factors[i * len(factors) // n]) for i in range(n)] if factors else []


def population_check(df: pd.DataFrame, population: pd.DataFrame, device_factor: float | None = 1.0, rtt_ms: float | None = None,
                     speed_factors: list[float] | None = None) -> dict[str, int]:
    """Client parameters of the run against a population file with columns
    client_id, rtt, dfix, tau_d (ms): rtt_ms, draft_fixed_latency_ms and
    1000 / draft_tokens_per_second, per client. The file holds the standard
    devices, so the measured time per token is divided by device_factor first.
    (The file times the factor would also multiply its rounding error.) With no
    single factor (None) every client counts as different. rtt_ms: the round trip
    that every client must have in place of the one in the file. speed_factors:
    by client, how much faster it drafts than in the file."""
    pop = population.set_index("client_id")
    per = df.groupby("client_id").agg(rtt=("rtt_ms", "first"), dfix=("draft_fixed_latency_ms", "first"),
                                      tps=("draft_tokens_per_second", "first"))
    per["tau_d"] = 1000.0 / per["tps"] / (1.0 if device_factor is None else device_factor)
    if speed_factors:
        per["tau_d"] *= [speed_factors[cid] for cid in per.index]
    if rtt_ms is not None:
        pop = pop.assign(rtt=rtt_ms)
    common = per.index.intersection(pop.index)
    mismatch = 0
    for cid in common:
        if device_factor is None or any(
                abs(float(per.at[cid, c]) - float(pop.at[cid, c])) > PARAM_TOLERANCE for c in ("rtt", "dfix", "tau_d")):
            mismatch += 1
    return {"clients_checked": int(len(common)), "clients_param_mismatch": mismatch,
            "clients_not_in_population_file": int(len(per.index.difference(pop.index)))}


def drawn_population(seed: int) -> pd.DataFrame:
    """The clients that a run with the word drawn must have, in the form of a population file."""
    return pd.DataFrame([{"client_id": k, "rtt": client.rtt_ms, "dfix": client.fixed_ms, "tau_d": 1000.0 / client.tokens_per_second}
                         for k, client in enumerate(kc.drawn_clients(seed))])


class Catalog(list):
    """The prompts in order, for a dataset whose sample ids do not end in the place of the prompt. positions: sample id -> place."""

    def __init__(self, samples) -> None:
        super().__init__(s.prompt for s in samples)
        self.positions = {s.sample_id: k for k, s in enumerate(samples)}
        if len(self.positions) != len(self):
            raise ValueError(f"{len(self) - len(self.positions)} sample id(s) stand in the catalog twice")


def prompt_mismatch_rows(df: pd.DataFrame, catalog: list[str]) -> int | str:
    if "prompt" not in df.columns:
        return "prompt column missing"
    pairs = df[["sample_id", "prompt"]].drop_duplicates()
    bad = 0
    for sample_id, prompt in pairs.itertuples(index=False):
        index = catalog.positions.get(str(sample_id)) if isinstance(catalog, Catalog) else kc.catalog_index(sample_id)
        if index is None or index >= len(catalog) or catalog[index] != prompt:
            bad += 1
    return bad


def load_catalog(dataset_cfg: dict, count: int) -> list[str]:
    sys.path.insert(0, str(kc.REPO_ROOT / "legacy" / "src"))
    from edge_specsim.dataset import load_samples

    samples = load_samples(dict(dataset_cfg, num_questions=count))
    return [s.prompt for s in samples] if dataset_cfg.get("name", "gsm8k") == "gsm8k" else Catalog(samples)


def read_keyvalues(path: Path, errors: str = "strict") -> dict[str, str]:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors=errors).splitlines():
            key, sep, value = line.partition("=")
            if sep:
                out.setdefault(key, value)
    return out


def slot_meta(outdir: Path, job: str, slot: str) -> dict[str, str]:
    path = outdir / "logs" / f"run_meta_{job}_{slot}.txt"
    meta = read_keyvalues(path)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        status = text.split("status_short_begin\n", 1)[-1].split("status_short_end", 1)[0].strip()
        if meta.get("status_rc") != "0":
            meta["tree_clean"] = "unknown"  # git failed or did not report: never read as clean
        else:
            meta["tree_clean"] = "yes" if not status else "no"
    return meta


def companions(outdir: Path, meta: dict[str, str]) -> list[str]:
    """Runs of the other slot of the same job whose time overlaps this run. The .meta file of another run may hold bytes that are not text:
    that costs this run nothing, and package_run names the other one."""
    try:
        start, end = int(meta["start_epoch"]), int(meta["end_epoch"])
    except (KeyError, ValueError):
        return []
    found = []
    for path in sorted((outdir / "runs").glob("*.meta")):
        try:
            other = read_keyvalues(path, errors="replace")
        except OSError:
            continue
        if other.get("job") != meta.get("job") or other.get("slot") == meta.get("slot"):
            continue
        try:
            o_start, o_end = int(other["start_epoch"]), int(other["end_epoch"])
        except (KeyError, ValueError):
            continue
        if o_start < end and start < o_end:
            found.append(path.stem)
    return found


def v2_sanity(df: pd.DataFrame, cfg: dict, tag: str, catalog_fn, population: pd.DataFrame | None) -> dict:
    sim, ds, models, ctl = cfg["simulation"], cfg["dataset"], cfg.get("models", {}), cfg["controller"]
    batching = cfg.get("verification_batching", {})
    device_range, device_factor = device_settings(cfg)
    m = kc.TAG_RE.match(tag)
    drawn = m is not None and kc.DRAWN in kc.tag_words(m)
    n, qpc, n_max = int(sim["num_clients"]), int(sim["questions_per_client"]), int(sim["population_n_max"])
    out: dict[str, object] = {
        "verify_mode": models.get("target_verify_mode"),
        "tail": models.get("target_native_tail", "not set"),
        "split": ds.get("split"),
        "require_full_catalog": sim.get("require_full_catalog", False),
        "num_clients": n,
        "questions_per_client": qpc,
        "population_n_max": n_max,
        "seed": sim.get("seed"),
        "target_model": models.get("target", "not set"),
        "draft_model": models.get("draft", "not set"),
        "max_requests": batching.get("max_batch_size", "not set"),
        "verify_token_budget": batching.get("verify_token_budget", "not set"),
        "target_x": sim.get("min_interactivity_tps", "not set"),
        "device_range": "drawn by the seed" if drawn else ",".join(map(repr, device_range)),
        "device_factor": "drawn by the seed" if drawn else "ends differ" if device_factor is None else f"{device_factor:.9g}",
    }
    if drawn:
        out["dataset_seed"] = ds.get("seed", "not set")
    if ds.get("name", "gsm8k") != "gsm8k":   # gsm8k is the default of the loader
        out["dataset"] = ds["name"]
        out["max_article_chars"] = ds.get("max_article_chars", "not set")
        out["told_price_ms"] = batching.get("theta_f_fixed_ms", "not set")
    rtt_ms, speed_factors = client_settings(cfg)
    if rtt_ms is not None:
        out["rtt_of_every_client_ms"] = f"{rtt_ms:g}"
    if speed_factors:
        out["draft_speed_factors"] = ",".join(f"{factor:g}" for factor in cfg["clients"]["draft_speed_factors"])
    if "wait_for_all_drafts" in batching:   # only a run that sets the key has this line
        out["all_drafts_first"] = batching["wait_for_all_drafts"]
    if "lag_rule" in ctl:
        out["lag_rule_enabled"] = bool(ctl["lag_rule"])
    if "beta_fair_ra" in ctl:
        out["beta_fair_ra_enabled"] = bool(ctl["beta_fair_ra"])
    if "lag_rule_hold_back_mode" in ctl:
        out["hold_back_mode"] = ctl["lag_rule_hold_back_mode"]
    if "lag_rule_aging_only" in ctl:
        out["aging_only"] = bool(ctl["lag_rule_aging_only"])
    if "lag_rule_surplus_cap" in ctl:
        out["surplus_cap"] = ctl["lag_rule_surplus_cap"]
    if "stall_repair" in ctl:
        out["stall_repair"] = bool(ctl["stall_repair"])
    form, profile = ctl.get("lag_rule_depth_form"), ctl.get("lag_rule_price_profile")
    if form is not None:
        out["depth_form"] = ", ".join(f"{key} {form[key]}" for key in ("reaction", "half_round"))
    if "lag_rule_first_requests" in ctl:
        out["first_requests"] = ctl["lag_rule_first_requests"]   # true, false or order_only
    if "lag_rule_shared_acceptance" in ctl:
        out["shared_acceptance"] = ctl["lag_rule_shared_acceptance"]
    if "lag_rule_shorten_to_fit" in ctl:
        out["shorten_to_fit"] = ctl["lag_rule_shorten_to_fit"]
    if profile is not None:
        out["price_profile"] = ", ".join(f"{key} {profile[key]}" for key in ("fixed_ms", "per_request_ms", "per_position_ms"))
    if "beta_fair_scale" in ctl:
        out["beta_fair_scale"] = ctl["beta_fair_scale"]
    if "beta_fair_rate_window_ms" in ctl:
        out["beta_fair_window_ms"] = ctl["beta_fair_rate_window_ms"]
    if "beta_fair_alpha_age" in ctl:
        out["beta_fair_alpha_age"] = ctl["beta_fair_alpha_age"]
    if "beta_fair_join_warmup_ms" in ctl:
        out["beta_fair_join_warmup_ms"] = ctl["beta_fair_join_warmup_ms"]
    if "lift_join_active_mean" in ctl:
        out["lift_join_active_mean"] = bool(ctl["lift_join_active_mean"])
    gs_orig = ctl.get("goodspeed_orig")
    if isinstance(gs_orig, dict) and "budget_tokens" in gs_orig:
        out["goodspeed_budget_tokens"] = gs_orig["budget_tokens"]
    if "membership_event" in sim:
        out["membership_event"] = sim["membership_event"]
    event = stall_event_of(cfg)
    if event is not None:
        out["stall_event"] = ", ".join(f"{key} {event[key]}" for key in ("client", "start_ms", "delay_ms"))
    if "cycle_prompts" in sim:
        out["cycle_prompts"] = bool(sim["cycle_prompts"])
    try:
        catalog = catalog_fn(ds, n_max * qpc)
        out["catalog_prompts"] = len(catalog)
        out["prompt_catalog_sha256"] = kc.prompt_catalog_sha256(catalog)
        out["rows_prompt_not_in_catalog"] = prompt_mismatch_rows(df, catalog)
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal: the tarball must still be made
        out["prompt_catalog_sha256"] = f"unavailable ({type(exc).__name__}: {exc})"
    prints = sorted(df["population_fingerprint"].dropna().astype(str).unique()) \
        if "population_fingerprint" in df.columns else []
    out["population_fingerprint"] = ",".join(prints) if prints else "missing"
    if drawn:   # the clients of the seed, and not those of the population file
        out.update(population_check(df, drawn_population(int(m["seed"])), speed_factors=speed_factors))
    elif population is not None:
        out.update(population_check(df, population, device_factor, rtt_ms, speed_factors))
    ran_out, early = run_out_counts(df, n, qpc)
    out["clients_catalog_ran_out"] = ran_out
    out["clients_last_receive_over_5s_before_window_end"] = early
    if m and m["depth"] is not None and ctl.get("policy") == "fixed_gamma":
        out["static_depth"] = int(m["depth"])
        out["static_rounds_not_fixed_depth_or_last_round_cut"] = static_depth_violations(df, int(m["depth"]))
    else:
        out["static_depth"] = "n/a"
    return out


# --- packaging ---------------------------------------------------------------

def _write_sanity(path: Path, fields: dict) -> None:
    path.write_text("".join(f"{k}={v}\n" for k, v in fields.items()), encoding="utf-8")


def package_decisions(source: Path, dest: Path, rounds: int) -> tuple[dict[str, object], list[str]]:
    """Copy the decision log of a wisp run into the package. It has one row per served request, and every
    served request is one round of the rounds CSV."""
    if not source.is_file():
        return {"decision_rows": "missing", "served_requests": rounds}, [f"{DECISION_LOG} missing"]
    rows = len(pd.read_csv(source))
    with source.open("rb") as handle, gzip.open(dest / f"{DECISION_LOG}.gz", "wb") as out:
        shutil.copyfileobj(handle, out)
    problems = [] if rows == rounds else [f"{DECISION_LOG} has {rows} rows for {rounds} served requests"]
    return {"decision_rows": rows, "served_requests": rounds}, problems


def package_run(stage: str, mode: str, tag: str, outdir: Path, staging: Path, catalog_fn,
                population: pd.DataFrame | None, commits: dict[str, str] | None = None) -> tuple[dict, list[str]]:
    """Copy and reduce one run into staging/<tag>/; returns its sanity fields
    and the problems found (missing files or columns)."""
    run_dir, dest = outdir / "runs" / tag, staging / tag
    dest.mkdir(parents=True)
    meta = read_keyvalues(outdir / "runs" / f"{tag}.meta")
    slot = slot_meta(outdir, meta.get("job", ""), meta.get("slot", ""))
    fields: dict[str, object] = {
        "tag": tag, "stage": stage, "mode": mode,
        "exit": meta.get("exit", "missing"),
        "commit": slot.get("commit", "missing"),
        "tree_clean": slot.get("tree_clean", "unknown"),
        "job": meta.get("job", "missing"), "slot": meta.get("slot", "missing"),
        "node": meta.get("node", "missing"),
        "companion_runs": ",".join(companions(outdir, meta)) or "none",
    }
    names = kc.arm_names(stage, tag)
    if names:   # two names if two arms of the stage have the same settings at this load: the run is made once, for both
        fields["arm_names"] = ",".join(names)
    tail = {"pandas_version": pd.__version__, "packager_sha256": PACKAGER_SHA256}   # after every key of the old format
    problems = commit_problems(tag, commits) if commits else []
    for name in (f"{tag}.log", f"{tag}.meta"):
        src = outdir / "runs" / name
        if src.is_file():
            shutil.copy2(src, dest / name.replace(tag, "run"))
        else:
            problems.append(f"{name} missing")
    if mode == "agreement":
        meta_json = run_dir / "meta.json"
        outputs = sorted(run_dir.glob("gsm8k_*_agreement_by_position.csv.gz"))
        for src in outputs + ([meta_json] if meta_json.is_file() else []):
            shutil.copy2(src, dest / src.name)
        if len(outputs) != 1 or not meta_json.is_file():
            problems.append("agreement output or meta.json missing")
        else:
            info = json.loads(meta_json.read_text(encoding="utf-8"))
            for key in ("split", "num_prompts", "prompt_catalog_sha256", "max_tokens"):
                fields[key] = info.get(key)
            clean = info.get("tree_clean")
            fields["tree_clean"] = {True: "yes", False: "no"}.get(clean, "unknown")
            if stage == kc.NATURAL_ANSWERS:
                problems += [f"{key}={fields[key]}" for key, good in (("exit", "0"), ("tree_clean", "yes")) if fields[key] != good]
                counts, found = natural_lengths(pd.read_csv(outputs[0]), info, kc.ANSWER_LIMITS[stage])
                fields.update(counts)
                problems += found
    else:
        csvs = sorted(p for p in (run_dir / "raw").glob("*.csv"))
        if len(csvs) != 1:
            problems.append(f"{len(csvs)} rounds CSV files in {run_dir / 'raw'}")
        elif (reason := unreadable(csvs[0])) is not None:
            problems.append(reason)
            for src, name in ((csvs[0].with_suffix(".yaml"), "run.yaml"),
                              *((csvs[0].parent / f"{csvs[0].stem}_artifacts" / name, name) for name in UNREAD_FILES)):
                if src.is_file():
                    shutil.copy2(src, dest / name)
        else:
            csv_path = csvs[0]
            cfg_path = csv_path.with_suffix(".yaml")
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None
            if cfg is None:
                problems.append("run YAML missing")
            else:
                shutil.copy2(cfg_path, dest / "run.yaml")
                # a tag is unique within a stage only: a run of another stage must not enter this package
                written_to = str(cfg["simulation"].get("output_csv") or "")
                if written_to and f"/{stage}/runs/{tag}/" not in f"/{written_to}":
                    problems.append(f"the run was not written for stage {stage}")
            df = read_raw_rounds(csv_path)
            is_lag_stage = stage in kc.LAG_STAGES
            is_ra_stage = stage in kc.RA_STAGES
            is_s11_stage = stage in kc.S11_STAGES
            is_lag_run = bool(
                cfg is not None
                and (
                    cfg.get("controller", {}).get("lag_rule") is True
                    or cfg.get("controller", {}).get("beta_fair_ra") is True
                )
            )
            is_natural_stage = stage in kc.NATURAL_STAGES
            reduced, missing = reduce_rounds(df, cfg, with_tokens=(mode == "native" and stage in TOKEN_STAGES) or stage == kc.NATURAL_PILOT,
                                             paper_stage=(stage in kc.PAPER_STAGES or is_lag_stage or is_ra_stage or is_s11_stage),
                                             wait_stage=(stage in WAIT_STAGES or is_lag_stage or is_ra_stage or is_s11_stage),
                                             lag_run=is_lag_run, natural_stage=is_natural_stage)
            if missing:
                problems.append(f"columns missing: {','.join(missing)}")
            fields["missing_columns"] = ",".join(missing) or "none"
            written = dest / "rounds_reduced.csv.gz"
            try:
                with gzip.open(written, "wt", newline="", encoding="utf-8") as handle:
                    reduced.to_csv(handle, index=False)
                differ = rounds_differences(csv_path, written, cfg)
                if differ:
                    raise RoundsDiffer(", ".join(differ))
            except Exception:   # rounds that were not compared, or that differ, are in no package
                written.unlink(missing_ok=True)
                raise
            if cfg is not None:
                fields.update(v2_sanity(df, cfg, tag, catalog_fn, population))
                if is_lag_stage:
                    fields.setdefault("lag_rule_enabled", False)
                    fields.setdefault("membership_event", "none")
                    fields["stage3_enabled"] = True
                    fields["stage3_mode"] = "coscheduled"
                if is_ra_stage or is_s11_stage:
                    fields.setdefault("lag_rule_enabled", False)
                    fields.setdefault("beta_fair_ra_enabled", False)
                    fields.setdefault("hold_back_mode", "deployed")
                    fields.setdefault("aging_only", False)
                    fields.setdefault("membership_event", "none")
                if is_s11_stage:
                    fields.setdefault("surplus_cap", "none")
            artifacts = csv_path.parent / f"{csv_path.stem}_artifacts"
            for name in UNREAD_FILES:
                if (artifacts / name).is_file():
                    shutil.copy2(artifacts / name, dest / name)
            if cfg is not None:
                problems += option_problems(cfg, df, artifacts / "run_config.json")
                if is_main_stage(stage):
                    problems += main_stage_problems(fields, cfg, artifacts / "summary.json")
                    problems += settings_problems(stage, tag, cfg, df)
                    problems += ratio_problems(cfg, df)
                    problems += shared_problems(cfg, df)
                    problems += shorten_problems(cfg, df)
                    problems += record_problems(artifacts)
                    problems += log_problems(len(df), outdir / "runs" / f"{tag}.log")
                if is_natural_stage:
                    counts, found = natural_answers(df, kc.ANSWER_LIMITS[stage])
                    fields.update(counts)
                    problems += found
                if stage in kc.PLANS and mode == "native" and cfg["controller"].get("lag_rule") is True:
                    count = native_depth_violations(df, cfg)
                    fields["native_rounds_not_at_full_depth"] = count
                    if max(cfg["controller"]["gamma_choices"]) == kc.PAPER_DEPTH:   # with a larger depth set, another depth is no fault
                        problems += [f"{count} native rounds are not at full depth"] if count else []
            if cfg is not None and cfg.get("verification_batching", {}).get("scheduler") == "wisp":
                counts, found = package_decisions(artifacts / DECISION_LOG, dest, len(df))
                fields.update(counts)
                problems += found
        if (run_dir / "smoke_summary.json").is_file():
            shutil.copy2(run_dir / "smoke_summary.json", dest / "smoke_summary.json")
    fields["problems"] = "; ".join(problems) or "none"
    _write_sanity(dest / "sanity.txt", {**fields, **tail})
    return fields, problems


def package_rest(stage: str, mode: str, tag: str, outdir: Path, staging: Path, error: Exception) -> tuple[dict[str, object], list[str]]:
    """After an error in package_run: the small files of the run as they are beside what is in the package already, and a sanity.txt with
    the error. Nothing of the run is read here, except its exit code."""
    dest = staging / tag
    dest.mkdir(parents=True, exist_ok=True)
    raw = outdir / "runs" / tag / "raw"
    sources = [(outdir / "runs" / f"{tag}.log", "run.log"), (outdir / "runs" / f"{tag}.meta", "run.meta"), *((p, "run.yaml") for p in raw.glob("*.yaml")),
               *((folder / name, name) for folder in raw.glob("*_artifacts") for name in UNREAD_FILES),
               (outdir / "runs" / tag / "smoke_summary.json", "smoke_summary.json")]
    lost = []
    for source, name in sources:
        try:
            if source.is_file():
                shutil.copy2(source, dest / name)
        except OSError as exc:
            lost.append(f"{name} was not copied: {type(exc).__name__}")
    try:
        code = read_keyvalues(outdir / "runs" / f"{tag}.meta").get("exit", "missing")
    except (OSError, ValueError):
        code = "missing"
    text = " ".join(str(error).split())[:300].encode("ascii", "backslashreplace").decode()
    rounds = "" if (dest / "rounds_reduced.csv.gz").is_file() else ", without its rounds"
    problems = [f"packed only in part{rounds}: {type(error).__name__}: {text}", *lost]
    fields: dict[str, object] = {"tag": tag, "stage": stage, "mode": mode, "exit": code, "problems": "; ".join(problems),
                                 "pandas_version": pd.__version__, "packager_sha256": PACKAGER_SHA256}
    _write_sanity(dest / "sanity.txt", fields)
    return fields, problems


def stage_runs(stage: str, stages_file: Path, lists_dir: Path) -> tuple[str, list[str]]:
    jobs = [j for j in kc.read_stages(stages_file) if j.stage == stage]
    if not jobs:
        raise SystemExit(f"unknown stage {stage!r}")
    tags = []
    for job in jobs:
        for name in (job.list_a, job.list_b):
            if name:
                tags += [kc.tag_of(kc.split_words(line)) for line in kc.read_list(lists_dir / name)]
    return jobs[0].mode, tags


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_stage(stage: str, outdir: Path, dest_dir: Path, population: Path | None = None,
                  stages_file: Path = kc.STAGES_FILE, lists_dir: Path = kc.LISTS_DIR,
                  catalog_fn=None) -> int:
    mode, tags = stage_runs(stage, stages_file, lists_dir)
    mode_by_tag: dict[str, str] = {}
    for job in (j for j in kc.read_stages(stages_file) if j.stage == stage):
        for name in (job.list_a, job.list_b):
            if name:
                for line in kc.read_list(lists_dir / name):
                    mode_by_tag[kc.tag_of(kc.split_words(line))] = job.mode
    pop = pd.read_csv(population) if population else None
    if pop is not None and not {"client_id", "rtt", "dfix", "tau_d"} <= set(pop.columns):
        raise SystemExit(f"{population}: needs columns client_id, rtt, dfix, tau_d")
    catalog_cache: dict[tuple, list[str]] = {}

    def cached_catalog(ds: dict, count: int) -> list[str]:
        key = (json.dumps(ds, sort_keys=True), count)
        if key not in catalog_cache:
            catalog_cache[key] = (catalog_fn or load_catalog)(ds, count)
        return catalog_cache[key]

    groups: dict[str, list[str]] = {}
    for tag in tags:
        groups.setdefault(group_of(stage, tag), []).append(tag)
    dest_dir.mkdir(parents=True, exist_ok=True)
    targets = {g: dest_dir / f"s8_{stage}_{g}.tar.gz" for g in groups}
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing:
        raise SystemExit(f"tarball exists, not overwritten: {', '.join(existing)}")
    status, differ = 0, 0
    commits = commits_of(outdir, tags) if is_main_stage(stage) else None
    # every run of every group is staged and compared before the first tarball is written
    with tempfile.TemporaryDirectory() as tmp:
        roots = {}
        for group, group_tags in groups.items():
            root = roots[group] = Path(tmp) / f"s8_{stage}_{group}"
            root.mkdir()
            for tag in group_tags:
                if not (outdir / "runs" / f"{tag}.meta").is_file() and not (outdir / "runs" / tag).is_dir():
                    print(f"{tag} missing")
                    status = max(status, 3)
                    continue
                try:
                    fields, problems = package_run(
                        stage, mode_by_tag.get(tag, mode), tag, outdir, root, cached_catalog, pop, commits
                    )
                except Exception as exc:  # noqa: BLE001 - one run must not stop the package of its stage
                    if isinstance(exc, RoundsDiffer):
                        print(f"{tag} differs from its raw rounds file in: {exc}")
                        if not is_main_stage(stage):
                            differ += 1
                            continue
                    fields, problems = package_rest(stage, mode_by_tag.get(tag, mode), tag, outdir, root, exc)
                    print(f"!! {tag}: {problems[0]}")
                print(f"{tag} packaged exit={fields['exit']}" + (" problems" if problems else ""))
                if problems:
                    status = max(status, 1)
            for sub in ("logs", "jobs"):
                if (outdir / sub).is_dir():
                    shutil.copytree(outdir / sub, root / sub)
        if differ:
            print(f"no tarball written: {differ} run(s) differ from their raw rounds file")
            return 4
        for group, root in roots.items():
            partial = targets[group].with_name(targets[group].name + ".partial")
            with tarfile.open(partial, "w:gz") as tar:
                tar.add(root, arcname=root.name)
            partial.replace(targets[group])
            digest = _sha256(targets[group])
            targets[group].with_name(targets[group].name + ".sha256").write_text(
                f"{digest}  {targets[group].name}\n", encoding="utf-8")
            print(f"wrote {targets[group]} sha256={digest}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage")
    ap.add_argument("--outdir", type=Path, help="stage output (default results/s8/<stage>)")
    ap.add_argument("--dest", type=Path, default=kc.REPO_ROOT / kc.RESULTS_DIR / "packages")
    ap.add_argument("--population", type=Path, help="CSV with client_id, rtt, dfix, tau_d, if available")
    args = ap.parse_args(argv)
    outdir = args.outdir or kc.REPO_ROOT / kc.RESULTS_DIR / args.stage
    if not (outdir / "runs").is_dir():
        raise SystemExit(f"no runs directory in {outdir}")
    return package_stage(args.stage, outdir, args.dest, args.population)


if __name__ == "__main__":
    sys.exit(main())
