"""scripts/s8/check_shortened_run.py and the check of the packager, on whole runs of the program with controller.lag_rule_shorten_to_fit.

The runs have the settings of the short GPU runs of this option, 64 clients of which some join and leave, but a budget of 90 positions, so
that the rule acts more often. Fixed formulas and random numbers of a fixed seed stand in for the two models.
"""

from __future__ import annotations

import dataclasses
import gzip
import io
import json
import random
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest
import test_stall_event as program  # the whole program; it also puts stand-ins for missing packages
import yaml

KIT = Path(__file__).resolve().parents[2] / "scripts" / "s8"
if not (KIT / "check_shortened_run.py").is_file():
    pytest.skip("the launch kit is not in this copy", allow_module_level=True)
sys.path.insert(0, str(KIT))

import check_shortened_run as check  # noqa: E402
import package_runs as pr  # noqa: E402

from edge_specsim import lag_rule as rules  # noqa: E402
from edge_specsim.models import VerificationResult  # noqa: E402
from edge_specsim.verification_queue import VerificationRequest  # noqa: E402

PASS, FAIL, NONE = check.PASS, check.FAIL, check.NONE
TAGS = sorted(check.kc.STAGE_TAGS[check.STAGE])
PROFILE = {"fixed_ms": 45.72, "per_request_ms": 0.0, "per_position_ms": 1.701}
SANITY = {"exit": "0", "problems": "none", "missing_columns": "none", "tree_clean": "yes", "shorten_to_fit": "True", "packager_sha256": "a1"}


def _target(seed):
    draw = random.Random(seed)

    class Target(program._Target):
        """Accepts each drafted token with probability 0.93. A batch takes the time of the profile, 0 to 8 ms more, and 50 ms more if a
        question starts in it."""

        @staticmethod
        def verify_batch_sync(payload):
            batch_ms = 45.72 + 1.701 * sum(len(draft.token_ids) + 1 for _, draft, _ in payload) + draw.uniform(0.0, 8.0)
            batch_ms += 50.0 * any(len(context) == 3 for context, _, _ in payload)
            results = []
            for _, draft, remaining in payload:
                judged = []
                while len(judged) < len(draft.token_ids) and (not judged or judged[-1]):
                    judged.append(float(draw.random() < 0.93))
                accepted = min(int(sum(judged)), remaining)
                results.append(VerificationResult(
                    accepted_length=accepted, committed_token_ids=[9] * min(accepted + 1, remaining), committed_text="",
                    target_latency_ms=batch_ms / len(payload), acceptance_probabilities=judged))
            return results
    return Target


def _run(folder, seed=1, budget=90, **parts):
    """A run of the program, as the packager would hand it to the check."""
    def settings(cfg):
        cfg["simulation"].update(membership_event="fanout_dyn_smoke", num_clients=64, population_n_max=64)
        cfg["dataset"]["num_questions"] = 64 * 40
        cfg["experiment"].update(warmup_seconds=15.0, measurement_seconds=60.0)
        cfg["verification_batching"].update(max_batch_size=32, verify_token_budget=budget)
        cfg["controller"].update({
            "lag_rule_first_requests": True, "lag_rule_depth_form": {"reaction": 0.3, "half_round": True}, "stall_repair": True,
            "lag_rule_price_profile": dict(PROFILE), "lag_rule_shorten_to_fit": True, "lag_rule_shared_acceptance": True, **parts})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(program, "_Target", _target(seed))
        sim = program._run(program._simulator(patch, folder, "lag_rule", change=settings))
    text = pd.DataFrame(sim.records).to_csv(index=False)
    return check.Run(TAGS[0], dict(SANITY), {"exit": "0"}, sim.cfg, json.loads((folder / "run_artifacts" / "summary.json").read_text()),
                     pr.read_raw_rounds(io.StringIO(text)))


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("good"))


@pytest.fixture(scope="module")
def without(tmp_path_factory):
    """A budget that is never full."""
    return _run(tmp_path_factory.mktemp("without"), budget=200)


def _words(run):
    return [word for word, _ in check.check(run, "a1")]


def _changed(run, **columns):
    """The run with other columns: name -> function of the rounds."""
    rounds = run.rounds.copy()
    for name, change in columns.items():
        rounds[name] = change(rounds)
    return dataclasses.replace(run, rounds=rounds)


def _slower(run):
    """12 ms more for each shortened batch."""
    return _changed(run, verification_batch_service_ms=lambda d: d["verification_batch_service_ms"] + 12.0 * d["lag_shorten_acted"])


def test_a_correct_run_passes(good):
    results = check.check(good, "a1")
    assert [word for word, _ in results] == [PASS] * 5, results
    assert pr.shorten_problems(good.cfg, good.rounds) == []
    acted = good.rounds.groupby("verification_batch_id")["lag_shorten_acted"].first().sum()
    assert acted == good.summary["lag_rule"]["shortened_batches"] >= 10 and results[1][1].startswith(f"{acted} of ")


@pytest.mark.parametrize("seed, parts", [(2, {"lag_rule_shared_acceptance": False}), (3, {"lag_rule_shared_acceptance": False, "lag_rule_first_requests": "order_only"})])
def test_the_replay_finds_every_batch_of_other_runs(tmp_path, seed, parts):
    run = _run(tmp_path, seed, **parts)
    assert check.check_replay(run)[0] == PASS, check.check_replay(run)


# --- runs that must not pass ---------------------------------------------------------------------------------------------

def test_a_server_that_verifies_whole_drafts_and_charges_the_shorter_ones(tmp_path, monkeypatch):
    """The cost of the batch counts the shorter drafts, so all sums fit. Only the accepted tokens show that whole drafts were verified."""
    shorter = VerificationRequest.verify_only

    def charge_only(self, tokens):
        whole = self.draft
        shorter(self, tokens)
        self.draft = whole
    monkeypatch.setattr(VerificationRequest, "verify_only", charge_only)
    run = _run(tmp_path)
    over = int((run.rounds["accepted_length"] > run.rounds["gamma"] - run.rounds["lag_shorten_own_dropped"]).sum())
    assert over > 5
    assert pr.shorten_problems(run.cfg, run.rounds) == [f"shortened drafts: {over} rounds accepted more tokens than were verified"]
    word, reason = check.check_positions(run, check.batches_of(run.rounds))
    assert (word, reason) == (FAIL, f"{over} rounds accepted more tokens than were verified")


def test_too_few_shortened_batches_are_no_evidence(without):
    """No check fails, and the run does not pass."""
    run = without
    assert _words(run) == [PASS, NONE, PASS, NONE, PASS]
    batches = check.batches_of(run.rounds)
    assert check.check_number(batches)[1].startswith(f"0 of {len(batches)} batches were shortened and lost 0 tokens")
    for count, word in ((9, NONE), (10, PASS)):
        some = batches.assign(acted=[k < count for k in range(len(batches))])
        assert check.check_number(some)[0] == word


@pytest.mark.parametrize("fields, meta, reason", [
    ({"problems": "stall_repair: 1 clients removed"}, {}, "problems is stall_repair: 1 clients removed, expected none"),
    ({"tree_clean": "no"}, {}, "tree_clean is no, expected yes"), ({}, {"exit": "1"}, "exit is 1, expected 0"),
    ({"packager_sha256": "b2"}, {}, "packager_sha256 is b2, expected a1"), ({"shorten_to_fit": "False"}, {}, "shorten_to_fit is False, expected True")])
def test_a_run_with_an_error_or_a_problem(good, fields, meta, reason):
    assert check.check_run(dataclasses.replace(good, sanity={**SANITY, **fields}, meta={"exit": "0", **meta}), "a1") == (FAIL, reason)


def test_other_positions_than_the_logged_ones(good):
    """One round of a shortened batch without its lost token: the batch has 91 positions, one more than the budget and than its cost."""
    first = good.rounds.index[good.rounds["lag_shorten_own_dropped"] == 1][0]
    run = _changed(good, lag_shorten_own_dropped=lambda d: d["lag_shorten_own_dropped"].where(d.index != first, 0))
    word, reason = check.check_positions(run, check.batches_of(run.rounds))
    assert word == FAIL and "1 batches have more than 90 positions" in reason and "1 batches have another cost" in reason


def test_shortened_batches_that_take_longer_than_the_others(good):
    """12 ms more for each shortened batch leaves the 0 to 8 ms of the others."""
    assert [check.check_times(run, check.batches_of(run.rounds))[0] for run in (good, _slower(good))] == [PASS, FAIL]


@pytest.mark.parametrize("results, word", [
    ((PASS, PASS, PASS, PASS, PASS), PASS), ((PASS, NONE, PASS, NONE, PASS), NONE), ((PASS, PASS, PASS, NONE, PASS), NONE),
    ((PASS, PASS, PASS, FAIL, PASS), check.TIMES), ((PASS, NONE, PASS, FAIL, PASS), check.TIMES),
    ((FAIL, PASS, PASS, FAIL, PASS), FAIL), ((PASS, PASS, FAIL, FAIL, PASS), FAIL), ((PASS, PASS, PASS, FAIL, FAIL), FAIL),
    ((PASS, PASS, PASS, PASS, FAIL), FAIL), ((FAIL, NONE, NONE, NONE, NONE), FAIL)])
def test_a_fail_of_the_times_alone_is_no_evidence(results, word):
    """A correct run can fail check 4 by chance. It never hides a FAIL of another check, and it is never a PASS."""
    assert check.verdict_of_run([(one, "") for one in results]) == word


@pytest.mark.parametrize("shortened, others, word", [(9, 30, NONE), (30, 9, NONE), (10, 10, PASS)])
def test_the_times_need_ten_batches_on_each_side(good, shortened, others, word):
    batches = pd.DataFrame({"acted": [True] * shortened + [False] * others, "starts": 0, "positions": 90, "verification_batch_size": 20,
                            "verification_batch_service_ms": 45.72 + 1.701 * 90})
    assert check.check_times(good, batches)[0] == word


def test_another_batch_and_another_lost_token_are_found(good):
    """The lost token of one round goes to another round of the same batch. The acceptance estimates of the two clients then change too, so
    later batches can follow."""
    rounds = good.rounds
    batch = rounds[rounds["lag_shorten_acted"].astype(bool)].groupby("verification_batch_id").get_group(
        rounds.loc[rounds["lag_shorten_acted"].astype(bool), "verification_batch_id"].iloc[0])
    loser = batch.index[batch["lag_shorten_own_dropped"] == 1][0]
    other = batch.index[(batch["lag_shorten_own_dropped"] == 0) & (batch["gamma"] > batch["accepted_length"])][0]
    run = _changed(good, lag_shorten_own_dropped=lambda d: d["lag_shorten_own_dropped"].where(d.index != loser, 0).where(d.index != other, 1))
    word, reason = check.check_replay(run)
    number = int(batch["verification_batch_id"].iloc[0])
    assert word == FAIL and f"batches lost other tokens, the first is batch {number}" in reason, reason


@pytest.mark.parametrize("change", ["never", "wrong value"])
def test_a_run_of_another_rule_is_found(tmp_path, monkeypatch, change):
    """The run used the batch as it was before the rule, or shortened the drafts with the largest values; the replay has the right rule."""
    right = rules.shorten_to_fit
    wrong = {"never": lambda *a, **k: None,
             "wrong value": lambda requests, weights, *a, **k: right(requests, [5000.0 - w for w in weights], *a, **k)}[change]
    with monkeypatch.context() as patch:
        patch.setattr(rules, "shorten_to_fit", wrong)
        run = _run(tmp_path)
    word, reason = check.check_replay(run)
    assert word == FAIL and "batches have other requests" in reason and "the run reports" in reason


def test_a_choice_that_is_not_found_again_is_named(good):
    row = good.rounds.index[good.rounds["round_id"] == 5][20]
    run = _changed(good, lag_L_i=lambda d: d["lag_L_i"].where(d.index != row, d["lag_L_i"] + 1.0))
    assert check.check_replay(run) == (FAIL, "1 depth choices were not found again with their logged lag")


def test_a_log_without_one_round_cannot_be_replayed(good):
    row = good.rounds.index[good.rounds["round_id"] == 5][20]
    word, reason = check.check_replay(dataclasses.replace(good, rounds=good.rounds.drop(index=row)))
    assert word == FAIL and ("so the log does not hold every round" in reason or "were not found again" in reason)


# --- the package and the stage -------------------------------------------------------------------------------------------

def _files(run):
    """The files of a run in the package, made by the packager of this commit."""
    sanity = {**run.sanity, "packager_sha256": pr._sha256(KIT / "package_runs.py")}
    return {"sanity.txt": "".join(f"{k}={v}\n" for k, v in sanity.items()).encode(), "run.meta": b"exit=0\n",
            "run.yaml": yaml.safe_dump(run.cfg).encode(), "summary.json": json.dumps(run.summary).encode(),
            "rounds_reduced.csv.gz": gzip.compress(run.rounds.to_csv(index=False).encode())}


def _package(path, *runs):
    """runs: (tag, files). Like the packager, it adds the output of the jobs in two folders of their own."""
    beside = (("jobs", {"s13_shorten_smoke_1_7.out": b""}), ("logs", {"run_meta_7_A.txt": b"", "run_meta_7_B.txt": b""}))
    with tarfile.open(path, "w:gz") as tar:
        for tag, files in (*runs, *beside):
            for name, content in files.items():
                member = tarfile.TarInfo(f"s8_{check.STAGE}_all/{tag}/{name}")
                member.size = len(content)
                tar.addfile(member, io.BytesIO(content))
    return str(path)


@pytest.fixture(scope="module")
def kinds(good, without):
    """Files of a run that passes, of one without evidence, of one with a FAIL in check 1 only, of two whose shortened batches are 12 ms
    slower, the second also with that FAIL, and of runs that cannot be read."""
    files, slow = _files(good), _files(_slower(good))
    failed = files | {"sanity.txt": files["sanity.txt"].replace(b"problems=none", b"problems=late_drafts")}
    return {PASS: files, NONE: _files(without), FAIL: failed, "slow": slow, "slow and a problem": slow | {"sanity.txt": failed["sanity.txt"]}, "absent": None, "no summary": {k: v for k, v in files.items() if k != "summary.json"},
            "damaged": files | {"rounds_reduced.csv.gz": files["rounds_reduced.csv.gz"][:-900]}}


@pytest.mark.parametrize("first, second, stage, code", [
    (PASS, PASS, PASS, 0), (PASS, NONE, PASS, 0), (NONE, PASS, PASS, 0),
    (PASS, "slow", PASS, 0), ("slow", NONE, NONE, 2), ("slow", "slow", NONE, 2), ("slow", FAIL, FAIL, 1), (PASS, "slow and a problem", FAIL, 1),
    (PASS, FAIL, FAIL, 1), (FAIL, PASS, FAIL, 1), (NONE, FAIL, FAIL, 1), (NONE, NONE, NONE, 2),
    (PASS, "absent", FAIL, 1), ("no summary", PASS, FAIL, 1), (PASS, "damaged", FAIL, 1)])
def test_the_stage(kinds, tmp_path, capsys, first, second, stage, code):
    """One run that passes is enough if no run fails. A run that fails, or two runs without evidence, must not pass. A run that fails only
    check 4 has no evidence."""
    package = _package(tmp_path / "a.tar.gz", *((tag, kinds[kind]) for tag, kind in zip(TAGS, (first, second)) if kinds[kind] is not None))
    assert check.main([package]) == code
    *runs, last = capsys.readouterr().out.strip().split("\n\n")
    assert last.startswith(f"stage: {stage}, ") and len(runs) == 2
    assert ("look at the times" in last) == (stage == NONE and "slow" in (first, second))
    for tag, kind, text in zip(TAGS, (first, second), runs, strict=True):
        lines = text.splitlines()
        assert lines[0] == tag and [line.split(".")[0] for line in lines[1:6]] == list("12345") and len(lines) == 7
        words = [line.split(". ")[1].split(":")[0] for line in lines[1:6]]
        assert (words, lines[6]) == {
            PASS: ([PASS] * 5, "run: PASS"), NONE: ([PASS, NONE, PASS, NONE, PASS], "run: NO EVIDENCE"),
            FAIL: ([FAIL, PASS, PASS, PASS, PASS], "run: FAIL"),
            "slow": ([PASS, PASS, PASS, FAIL, PASS], "run: NO EVIDENCE, look at the times"),
            "slow and a problem": ([FAIL, PASS, PASS, FAIL, PASS], "run: FAIL")}.get(kind, ([FAIL, NONE, NONE, NONE, NONE], "run: FAIL")), text


def test_a_run_that_cannot_be_read_says_why(kinds):
    assert check.check_files(TAGS[0], {}, "a1")[0] == (FAIL, "the run cannot be checked: the run is not in the package")
    assert check.check_files(TAGS[0], kinds["no summary"], "a1")[0] == (FAIL, "the run cannot be checked: summary.json not in the package")
    rounds = gzip.decompress(kinds[PASS]["rounds_reduced.csv.gz"]).replace(b"lag_shorten_own_dropped", b"other", 1)
    word, reason = check.check_files(TAGS[0], kinds[PASS] | {"rounds_reduced.csv.gz": gzip.compress(rounds)}, "a1")[0]
    assert word == FAIL and "lag_shorten_own_dropped" in reason


def test_a_package_that_cannot_be_checked(tmp_path, capsys):
    files = {"sanity.txt": b"exit=0\n"}
    other = TAGS[0].replace("s3961", "s3963")
    for name, runs, reason in (("a", (), "there is no run in the package"), ("b", ((TAGS[0], files), (other, files)), f"{other} is not a run of"),
                               ("c", ((TAGS[0], files), (TAGS[0], files)), "is twice in the package")):
        assert check.main([_package(tmp_path / name, *runs)]) == 3
        assert reason in capsys.readouterr().err
    (tmp_path / "e").write_bytes(b"no archive")
    assert check.main([str(tmp_path / "e")]) == 3 and check.main([str(tmp_path / "f")]) == 3


def test_the_runs_are_that_of_the_first_stage_with_clients_that_join():
    """The same load, events and length; the shared acceptance, the batch rule and the seeds are what is new."""
    old = next(tag for tag in check.kc.STAGE_TAGS["s13_fanout_smoke"] if "dynsmoke" in tag)
    new = old.replace(check.kc.ADDED_WORD, check.kc.SHORTEN_WORD)
    assert TAGS == [new.replace("_s3900", "_s3961"), new.replace("_s3900", "_s3962")]
