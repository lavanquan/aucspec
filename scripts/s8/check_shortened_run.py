"""Five checks of each short run in which the batch rule may shorten drafts (controller.lag_rule_shorten_to_fit). No GPU.

  bash scripts/s8/python_env_s8.sh scripts/s8/check_shortened_run.py results/s8/packages/s8_s13_shorten_smoke_all.tar.gz

It reads the package with both runs of the stage and unpacks nothing to the disk. Away from the cluster, any Python from 3.10 on with numpy, pandas and pyyaml can run
it, from the commit of the runs. One line per check of each run, with PASS, FAIL or NO EVIDENCE:

1. The run ended without an error, and the packager found no problem. The package was made by the packager of this commit, which refuses a
   round that accepted more tokens than were verified.
2. At least MIN_SHORTENED batches were shortened. With fewer, the run shows nothing about the rule: NO EVIDENCE.
3. No round accepted more tokens than were verified, and the positions of every batch add up to its logged cost and to the token budget
   at most. A shortened batch has exactly the budget.
4. The shortened batches take the time that the price profile of the run gives for their verified positions, as the other full batches
   do. For each batch without a new question: time minus profile time. The median over the shortened batches must lie between the 10th
   and the 90th percentile of the other batches that use at least FULL of the budget. With fewer than MIN_TIMED batches on one of the two
   sides: NO EVIDENCE. The time of a batch varies much, so a correct run can fail this check by chance. A FAIL here alone does not fail the
   run: the run has no evidence, and somebody has to look at the times.
5. Replayed by the program, every batch has the same requests, and every request loses the same tokens. The replay forms the batches again
   from the logged requests, with the rule on. The surplus cap makes the state depend on the order of receipts and depth choices, so
   every depth choice of the run must also be found again with its logged lag, to SAME_LAG tokens.

A run passes if all five checks pass, it fails if one check other than 4 fails, and otherwise it has no evidence. The stage passes if at least one run
passes and no run fails; a run without evidence does not stop the other. If no run fails and none passes, the stage has no evidence. A run
that is not in the package, or that cannot be read, fails: nobody can say that it has no fault. Exit codes: 0 the stage passes; 1 a run
fails; 2 no evidence; 3 the package cannot be read, or holds a run that is not of the stage.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import io
import json
import math
import sys
import tarfile
import zlib
from collections import defaultdict, deque
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "legacy" / "src")]
import package_runs as pr  # noqa: E402
import s8_common as kc  # noqa: E402
from edge_specsim import lag_rule as rules  # noqa: E402
from edge_specsim.models import ClientProfile, DraftResult  # noqa: E402
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest  # noqa: E402

STAGE = kc.SHORTEN_SMOKE
MIN_SHORTENED, MIN_TIMED, FULL = 10, 10, 0.9
# A lag is found again if it is this close, in tokens. One receipt in another place changes a lag by 1/64 or more. While clients join, the
# place of their choices is sought with the second, closer number: each of them cuts a count at the surplus cap once more, by less each time.
SAME_LAG, CLOSE_LAG = 1e-6, 1e-9
PASS, FAIL, NONE = "PASS", "FAIL", "NO EVIDENCE"
TIMES = f"{NONE}, look at the times"   # of a run that fails check 4 only
Result = tuple[str, str]   # one of the three words, reason
Row = dict[str, Any]


class CannotRead(ValueError):
    """The package, or a run in it, does not hold what the checks read."""


class NoReplay(ValueError):
    """The log does not hold every round, so the queue of a batch cannot be formed again."""


@dataclass
class Run:
    tag: str
    sanity: dict[str, str]
    meta: dict[str, str]
    cfg: dict[str, Any]
    summary: dict[str, Any]
    rounds: pd.DataFrame


def read_package(path: Path) -> dict[str, dict[str, bytes]]:
    """Tag -> name -> content of the files of every run in the package. It must hold no run of another stage. The packager also puts folders
    with the output of the jobs into it: a folder is a run if it has the name of one or a sanity.txt."""
    folders: dict[str, dict[str, bytes]] = defaultdict(dict)
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            parts = member.name.split("/")
            if member.isfile() and len(parts) == 3:
                if parts[2] in folders[parts[1]]:
                    raise CannotRead(f"{member.name} is twice in the package")
                folders[parts[1]][parts[2]] = tar.extractfile(member).read()
    runs = {name: files for name, files in folders.items() if name in kc.STAGE_TAGS[STAGE] or "sanity.txt" in files}
    other = sorted(set(runs) - kc.STAGE_TAGS[STAGE])
    if other or not runs:
        raise CannotRead(f"{other[0]} is not a run of {STAGE}" if other else "there is no run in the package")
    return runs


def read_run(tag: str, files: dict[str, bytes]) -> Run:
    missing = [name for name in ("sanity.txt", "run.meta", "run.yaml", "summary.json", "rounds_reduced.csv.gz") if name not in files]
    if missing:
        raise CannotRead(f"{', '.join(missing)} not in the package" if files else "the run is not in the package")

    def keyvalues(name: str) -> dict[str, str]:
        return dict(line.split("=", 1) for line in files[name].decode("utf-8").splitlines() if "=" in line)

    return Run(tag, keyvalues("sanity.txt"), keyvalues("run.meta"), yaml.safe_load(files["run.yaml"]), json.loads(files["summary.json"]),
               pr.read_raw_rounds(io.BytesIO(gzip.decompress(files["rounds_reduced.csv.gz"]))))


# --- checks 1 to 4 -------------------------------------------------------------------------------------------------------

def check_run(run: Run, packager: str) -> Result:
    """packager: the sha256 of package_runs.py in this commit."""
    wrong = [f"{name} is {value.get(key, 'missing')}, expected {want}" for name, value, key, want in (
        ("exit", run.meta, "exit", "0"), ("problems", run.sanity, "problems", "none"), ("missing_columns", run.sanity, "missing_columns", "none"),
        ("tree_clean", run.sanity, "tree_clean", "yes"), ("shorten_to_fit", run.sanity, "shorten_to_fit", "True"),
        ("packager_sha256", run.sanity, "packager_sha256", packager)) if value.get(key) != want]
    return (FAIL, "; ".join(wrong)) if wrong else (PASS, "exit 0, no problem found by the packager")


def batches_of(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per batch: logged cost, positions of its rounds, lost tokens, whether it was shortened, new questions, and its time."""
    rows = rounds[["verification_batch_id", "verification_batch_token_cost", "verification_batch_service_ms", "verification_batch_size", "gamma",
                   "lag_shorten_own_dropped"]].assign(
        positions=rounds["gamma"] - rounds["lag_shorten_own_dropped"] + 1, starts=rounds["round_id"] == 0,
        acted=rounds["lag_shorten_acted"].astype(str) == "True")
    groups = rows.groupby("verification_batch_id", sort=True)
    table = groups[["verification_batch_token_cost", "verification_batch_service_ms", "verification_batch_size", "acted"]].first()
    return table.join(groups[["positions", "starts", "lag_shorten_own_dropped"]].sum()).assign(rounds=groups.size())


def check_number(batches: pd.DataFrame) -> Result:
    found = int(batches["acted"].sum())
    text = f"{found} of {len(batches)} batches were shortened and lost {int(batches['lag_shorten_own_dropped'].sum())} tokens"
    return (PASS, text) if found >= MIN_SHORTENED else (NONE, f"{text}; at least {MIN_SHORTENED} shortened batches are needed")


def check_positions(run: Run, batches: pd.DataFrame) -> Result:
    budget = int(run.cfg["verification_batching"]["verify_token_budget"])
    wrong = []
    over = int((run.rounds["accepted_length"] > run.rounds["gamma"] - run.rounds["lag_shorten_own_dropped"]).sum())
    if over:
        wrong.append(f"{over} rounds accepted more tokens than were verified")
    for text, bad in (("have not all their rounds in the log", batches["rounds"] != batches["verification_batch_size"]),
                      ("have another cost than the positions of their rounds", batches["positions"] != batches["verification_batch_token_cost"]),
                      (f"have more than {budget} positions", batches["positions"] > budget),
                      (f"were shortened and do not have {budget} positions", batches["acted"] & (batches["positions"] != budget))):
        if bad.any():
            wrong.append(f"{int(bad.sum())} batches {text}")
    return (FAIL, "; ".join(wrong)) if wrong else (PASS, f"at most {int(batches['positions'].max())} of {budget} positions in a batch")


def check_times(run: Run, batches: pd.DataFrame) -> Result:
    profile = rules.PriceProfile(**run.cfg["controller"]["lag_rule_price_profile"])
    quiet = batches[batches["starts"] == 0]
    gap = quiet["verification_batch_service_ms"] - (
        profile.fixed_ms + profile.per_request_ms * quiet["verification_batch_size"] + profile.per_position_ms * quiet["positions"])
    acted = gap[quiet["acted"]]
    other = gap[~quiet["acted"] & (quiet["positions"] >= FULL * int(run.cfg["verification_batching"]["verify_token_budget"]))]
    if min(len(acted), len(other)) < MIN_TIMED:
        return NONE, (f"{len(acted)} shortened and {len(other)} other full batches without a new question; at least {MIN_TIMED} of each "
                      "are needed")
    middle, (low, high) = float(np.median(acted)), np.percentile(other, [10, 90])
    text = (f"time minus profile time: median {middle:.1f} ms over {len(acted)} shortened batches; {low:.1f} to {high:.1f} ms, median "
            f"{float(np.median(other)):.1f} ms, over {len(other)} other full batches")
    return PASS if low <= middle <= high else FAIL, text


# --- check 5: the replay -------------------------------------------------------------------------------------------------

def _client(number: int, learning: dict[str, Any]) -> ClientProfile:
    """A client with the settings of its acceptance estimate, as the simulator makes it. The other fields are not read here."""
    empty = {f.name: 0.0 for f in fields(ClientProfile) if f.default is MISSING and f.default_factory is MISSING}
    return ClientProfile(**{
        **empty, "client_id": number, "prompt_queue": deque(), "draft_model_id": "", "draft_device_class": "",
        "alpha_prior_success": float(learning.get("alpha_prior_success", 1.0)), "alpha_prior_failure": float(learning.get("alpha_prior_failure", 1.0)),
        "alpha_ucb_scale": float(learning.get("ucb_coefficient", learning.get("alpha_ucb_scale", 1.0))),
        "alpha_discount": float(learning.get("discount", 1.0)),
        "alpha_learning_mode": str(learning.get("mode", "bernstein_censored")).lower().replace("discounted_ucb", "bernstein_censored_discounted"),
        "alpha_profile_mode": str(learning.get("profile_mode", "position")).lower(), "alpha_window_size": int(learning.get("window_size", 0)),
        "alpha_confidence_delta": float(learning.get("confidence_delta", 0.05)), "alpha_min_value": float(learning.get("alpha_min", 1e-6)),
        "alpha_max_value": float(learning.get("alpha_max", 1.0 - 1e-6))})


def _copy(state: rules.LagRuleState) -> rules.LagRuleState:
    """A copy that a receipt and a depth choice can change without changing the state."""
    new = copy.copy(state)
    for name, value in vars(state).items():
        if isinstance(value, (dict, set, list)):
            setattr(new, name, value.copy())
    return new


class Replay:
    """The state of the lag rule, driven by the logged rounds of one run.

    Between two batches the clients of the last one receive their tokens, in the order of their logged real times, and every client then
    chooses the depth of its next round. A client whose question goes on chooses right after its receipt. A client that starts a question
    or joins the run may choose later: such a choice is placed where its logged lag is the lag of the state. The lag of a client that is
    not in the active set is 0, so it does not show the place. Such a client chooses last, or earlier if only that explains the next lag.
    """

    def __init__(self, cfg: dict[str, Any], rounds: pd.DataFrame) -> None:
        control, batching, simulation = cfg["controller"], cfg["verification_batching"], cfg["simulation"]
        self.choices = [int(g) for g in control["gamma_choices"]]
        self.budget, self.bmax, self.gmax = int(batching["verify_token_budget"]), int(batching["max_batch_size"]), max(self.choices)
        self.shorten = control.get("lag_rule_shorten_to_fit") is True
        clients = range(int(simulation["num_clients"]))
        rows = rounds.sort_values(["client_id", "draft_start_ms"], kind="stable").to_dict("records")
        self.own: dict[int, deque[Row]] = defaultdict(deque)
        self.batches: dict[int, list[Row]] = defaultdict(list)
        for row in rows:
            self.own[int(row["client_id"])].append(row)
            self.batches[int(row["verification_batch_id"])].append(row)
        _, self.join, self.leave = rules.membership_event_setting(simulation, batching)
        profile = rules.lag_rule_price_profile_setting(control, True, batching)
        self.state = rules.LagRuleState(
            client_ids=list(clients), theta=float(batching["theta_f_fixed_ms"]), gmax=self.gmax, budget=self.budget, bmax=self.bmax,
            client_draft_profiles={c: (max(0.0, float(self.own[c][0]["draft_fixed_latency_ms"])),
                                       1000.0 / max(1e-6, float(self.own[c][0]["draft_tokens_per_second"]))) for c in clients if self.own[c]},
            join_at=self.join, leave_at=self.leave, hold_back_mode=rules.lag_rule_hold_back_mode_setting(control, True),
            surplus_cap=rules.lag_rule_surplus_cap_setting(control, True), stall_repair=rules.stall_repair_setting(control, batching),
            depth_form=rules.lag_rule_depth_form_setting(control, True), first_requests=rules.lag_rule_first_requests_setting(control, True),
            price_profile=profile, shorten_to_fit=self.shorten)
        self.clients = {c: _client(c, control.get("learning", {})) for c in clients}
        self.waiting: list[tuple[Row, VerificationRequest]] = []
        self.free = 0.0
        self.lost_lags = 0      # depth choices whose logged lag was not found
        self.other_batches: list[int] = []
        self.other_drops: list[int] = []

    def _choose(self, state: rules.LagRuleState, row: Row, near: float = SAME_LAG) -> bool:
        """The depth choice of a round. Returns whether the state gives its logged lag."""
        _, terms = state.choose_depth(
            client_id=int(row["client_id"]), now=float(row["draft_start_ms"]), fill=float(row["lag_fill"]), q_s=float(row["server_queue_before"]),
            profile_up=self.clients[int(row["client_id"])].positional_acceptance_profile(self.gmax, True), gamma_choices=self.choices)
        return abs(terms["lag_L_i"] - float(row["lag_L_i"])) <= near

    def _receive(self, state: rules.LagRuleState, row: Row) -> None:
        client, received = int(row["client_id"]), float(row["client_receive_ms"])
        state.on_receipt(client, int(row["useful_tokens"]), received, float(row["server_arrival_ms"]),
                         float(row["rtt_ms"]) / 2.0 + float(row["upload_ms"]))
        if received >= self.leave.get(client, math.inf):
            state.stays(client, received)

    def _send(self, row: Row) -> None:
        """The request of a round reaches the queue, with the acceptance estimate of its client after its last receipt."""
        client, depth = int(row["client_id"]), int(row["gamma"])
        # generated_for_sample is the count after the round
        remaining = int(row["max_new_tokens"]) - int(row["generated_for_sample"]) + int(row["useful_tokens"])
        self.waiting.append((row, VerificationRequest(
            client_id=client, arrival_time=float(row["server_arrival_ms"]), gamma=depth, candidate_token_ids=[1] * depth, weight=1.0,
            deadline=None, expected_acceptance_rate=0.5, context_token_ids=[1],
            expected_acceptance_profile=self.clients[client].positional_acceptance_profile(depth, False),
            draft=DraftResult(client, [1] * depth, [], "", 0.0, 0, "delta_proposal"), remaining_tokens=remaining, future=None)))

    def _try(self, row: Row, received: Row | None = None, near: float = SAME_LAG) -> bool:
        """Take the receipt, if one is given, and the depth choice of a round if the state then gives its logged lag."""
        trial = _copy(self.state)
        if received is not None:
            self._receive(trial, received)
        if not self._choose(trial, row, near):
            return False
        self.state = trial
        self._send(row)
        return True

    def _between(self, received: list[Row], joining: list[Row]) -> None:
        """All receipts of one batch and the depth choices that follow, up to the next batch."""
        starts: list[Row] = []

        def place_starts() -> None:
            starts[:] = [row for row in starts if not self._try(row, near=CLOSE_LAG if joining else SAME_LAG)]

        for row in sorted(received, key=lambda r: float(r["wall_clock_time_ms"])):
            client = int(row["client_id"])
            depth, accepted = int(row["gamma"]) - int(row.get("lag_shorten_own_dropped", 0)), int(row["accepted_length"])
            if int(row["gamma"]) > 0:   # a round that ends at the end of its question judges no token after the last accepted one
                judged = accepted if int(row["useful_tokens"]) == accepted < depth else min(depth, accepted + 1)
                self.clients[client].observe_acceptance_feedback(depth, accepted, judged)
            self.clients[client].refresh_learning_stats(0)
            following = self.own[client].popleft() if self.own[client] else None
            if following is not None and int(following["round_id"]) > 0:
                while not self._try(following, row, CLOSE_LAG if joining else SAME_LAG):
                    if not joining:
                        self.lost_lags += 1
                        self._receive(self.state, row)
                        self._choose(self.state, following)
                        self._send(following)
                        break
                    early = joining.pop(0)
                    self.lost_lags += not self._choose(self.state, early)
                    self._send(early)
            else:
                self._receive(self.state, row)
                if following is not None:
                    starts.append(following)
            place_starts()
        for row in (*joining, *starts):
            self.lost_lags += not self._choose(self.state, row)
            self._send(row)

    def _batch(self, number: int) -> None:
        """Form one batch and compare it with the logged one, which then goes on."""
        logged = self.batches[number]
        self.waiting.sort(key=lambda w: w[1].arrival_time)
        head = self.waiting[0][1].arrival_time if self.waiting else math.inf
        queue = [w for w in self.waiting if w[1].arrival_time <= max(head, self.free)]
        requests = [request for _, request in queue]
        real = {int(row["client_id"]): row for row in logged}
        served = [w for w in queue if w[1].client_id in real]
        if len(served) != len(real):
            raise NoReplay(f"batch {number} has a request that was not waiting, so the log does not hold every round")
        now = max(self.free, *(request.arrival_time for request in requests))
        plan = self.state.plan_batch(requests, now, self.budget, self.bmax, VerificationQueue()._select_knapsack)
        tokens = [r.gamma for r in plan.selected] if plan.verified_tokens is None else plan.verified_tokens
        dropped = {r.client_id: r.gamma - t for r, t in zip(plan.selected, tokens, strict=True)}
        if set(dropped) != set(real):
            self.other_batches.append(number)
        elif self.shorten and any(dropped[c] != int(row["lag_shorten_own_dropped"]) for c, row in real.items()):
            self.other_drops.append(number)
        self.state.commit_batch(plan, requests, [request for _, request in served])
        taken = {id(request) for _, request in served}
        self.waiting = [w for w in self.waiting if id(w[1]) not in taken]
        self.free = float(logged[0]["verify_finish_ms"])
        self.state.on_batch_end(number, len(logged), int(logged[0]["verification_batch_token_cost"]), float(logged[0]["batch_start_ms"]), self.free,
                                sum(int(row["round_id"]) == 0 for row in logged))

    def run(self) -> None:
        self._between([], [rows.popleft() for c, rows in sorted(self.own.items()) if rows and c not in self.join])
        numbers = sorted(self.batches)
        for number, following in zip(numbers, [*numbers[1:], None], strict=True):
            self._batch(number)
            next_start = math.inf if following is None else float(self.batches[following][0]["batch_start_ms"])
            ready = [c for c in sorted(self.join) if self.join[c] <= next_start and self.own[c]
                     and float(self.own[c][0]["draft_start_ms"]) == self.join[c]]
            self._between(self.batches[number], [self.own[c].popleft() for c in ready])


def check_replay(run: Run) -> Result:
    replay = Replay(run.cfg, run.rounds)
    try:
        replay.run()
    except NoReplay as exc:
        return FAIL, str(exc)
    wrong = [text for text, found in (
        (f"{len(replay.other_batches)} batches have other requests, the first is batch {min(replay.other_batches, default=0)}", replay.other_batches),
        (f"{len(replay.other_drops)} batches lost other tokens, the first is batch {min(replay.other_drops, default=0)}", replay.other_drops),
        (f"{replay.lost_lags} depth choices were not found again with their logged lag", replay.lost_lags)) if found]
    told = {key: run.summary.get("lag_rule", {}).get(key) for key in ("shortened_batches", "dropped_tokens")}
    have = {"shortened_batches": replay.state.shortened_batches, "dropped_tokens": replay.state.dropped_tokens}
    if told != have:
        wrong.append(f"the run reports {told}, the replay {have}")
    return (FAIL, "; ".join(wrong)) if wrong else (PASS, f"all {len(replay.batches)} batches and every lost token are the same")


def check(run: Run, packager: str) -> list[Result]:
    batches = batches_of(run.rounds)
    return [check_run(run, packager), check_number(batches), check_positions(run, batches), check_times(run, batches), check_replay(run)]


def check_files(tag: str, files: dict[str, bytes], packager: str) -> list[Result]:
    """The five results of one run. A run that cannot be read fails, and does not stop the check of the other."""
    try:
        return check(read_run(tag, files), packager)
    except (OSError, EOFError, zlib.error, yaml.YAMLError, ValueError, KeyError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, CannotRead) else f"{type(exc).__name__}: {exc}"
        return [(FAIL, f"the run cannot be checked: {reason}"), *[(NONE, "the run cannot be checked")] * 4]


def verdict_of_run(results: list[Result]) -> str:
    """PASS, FAIL, NONE or TIMES."""
    words = [word for word, _ in results]
    if FAIL in words[:3] + words[4:]:
        return FAIL
    return TIMES if words[3] == FAIL else NONE if NONE in words else PASS


def verdict_of_stage(runs: list[str]) -> str:
    """One run that passes is enough, if no run fails."""
    return FAIL if FAIL in runs else PASS if PASS in runs else NONE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", type=Path, help=f"s8_{STAGE}_all.tar.gz")
    args = ap.parse_args(argv)
    try:
        package = read_package(args.package)
    except (OSError, EOFError, zlib.error, tarfile.TarError, CannotRead) as exc:
        print(f"!! the package cannot be checked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    packager, runs = pr._sha256(HERE / "package_runs.py"), []
    for tag in sorted(kc.STAGE_TAGS[STAGE]):
        results = check_files(tag, package.get(tag, {}), packager)
        runs.append(verdict_of_run(results))
        print(tag)
        for number, (word, reason) in enumerate(results, 1):
            print(f"{number}. {word}: {reason}")
        print(f"run: {runs[-1]}\n")
    verdict = verdict_of_stage(runs)
    print(f"stage: {verdict}, " + {
        PASS: f"{runs.count(PASS)} of {len(runs)} runs pass and none fails", FAIL: f"{runs.count(FAIL)} of {len(runs)} runs fail",
        NONE: "no run fails, but none shows enough; " + ("look at the times" if TIMES in runs else "the stage has to be repeated at a fuller load")}[verdict])
    return {PASS: 0, FAIL: 1, NONE: 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
