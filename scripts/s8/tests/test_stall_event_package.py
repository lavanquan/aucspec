"""The package and the preflight know simulation.stall_event and controller.stall_repair."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))

import package_runs as pr  # noqa: E402
import s8_common as kc  # noqa: E402

EVENT = {"client": 7, "start_ms": 60000, "delay_ms": 20000}


def _config(**simulation):
    return {"simulation": {"num_clients": 1, "seed": 5, "questions_per_client": 20, "population_n_max": 1, **simulation},
            "dataset": {"split": "test"}, "controller": {"policy": "wisp"}}


def _rounds(**columns):
    values = {name: [1.0, 2.0] for name in pr.REDUCED_COLUMNS}
    values.update(client_id=[0, 0], sample_id=["gsm8k-test-0"] * 2, reached_eos=[False, False],
                  in_measurement_window=[True, True], population_fingerprint=["f", "f"], **columns)
    return pd.DataFrame(values)


def _reduce(df, cfg):
    return pr.reduce_rounds(df, cfg, with_tokens=False)


def test_the_delay_of_every_round_is_packed_for_a_run_with_the_event():
    reduced, missing = _reduce(_rounds(stall_delay_ms=[0.0, 20000.0]), _config(stall_event=EVENT))
    assert missing == [] and list(reduced["stall_delay_ms"]) == [0.0, 20000.0]


def test_a_run_with_the_event_but_without_the_delays_is_a_problem():
    assert _reduce(_rounds(), _config(stall_event=EVENT))[1] == ["stall_delay_ms"]


@pytest.mark.parametrize("simulation", [{}, {"stall_event": None}, {"stall_event": "none"}])
def test_a_run_without_the_event_is_packed_as_before(simulation):
    reduced, missing = _reduce(_rounds(), _config(**simulation))
    assert missing == [] and list(reduced.columns) == pr.REDUCED_COLUMNS


def _sanity(cfg):
    return pr.v2_sanity(_rounds(), cfg, "x", lambda ds, count: [], None)


def test_the_sanity_file_names_both_options_only_if_the_run_sets_them():
    assert not [key for key in _sanity(_config()) if "stall" in key]
    cfg = _config(stall_event=EVENT)
    cfg["controller"]["stall_repair"] = True
    fields = _sanity(cfg)
    assert fields["stall_event"] == "client 7, start_ms 60000, delay_ms 20000" and fields["stall_repair"] is True


def _package(tmp_path, startup=None, repair=None, event=None, rounds=((0, 0.0), (7, 0.0))):
    """One whole run through the packager: rounds of (client, delay). Returns the problems in its sanity.txt."""
    raw = tmp_path / "out" / "runs" / "x" / "raw"
    (raw / "run_artifacts").mkdir(parents=True)
    for name in ("x.log", "x.meta"):
        (raw.parents[1] / name).write_text("exit=0\n")
    cfg = _config(**({} if event is None else {"stall_event": event}))
    cfg["controller"] = {"policy": "capacity_dpp", "lag_rule": True, **({} if repair is None else {"stall_repair": repair})}
    (raw / "run.yaml").write_text(yaml.safe_dump(cfg))
    columns = {name: [1.0, 2.0] for name in pr.PAPER_COLUMNS + pr.WAIT_COLUMNS + pr.LAG_COLUMNS}
    if event is not None:
        columns["stall_delay_ms"] = [delay for _, delay in rounds]
    df = _rounds(**columns)
    df["client_id"] = [client for client, _ in rounds]
    df.to_csv(raw / "run.csv", index=False)
    if startup is not None:
        (raw / "run_artifacts" / "run_config.json").write_text(
            startup if isinstance(startup, str) else json.dumps(startup))
    fields, problems = pr.package_run("some_stage", "native", "x", tmp_path / "out", tmp_path / "staging",
                                      lambda ds, count: [], None)
    lines = (tmp_path / "staging" / "x" / "sanity.txt").read_text().splitlines()
    assert f"problems={'; '.join(problems) or 'none'}" in lines
    return problems


ON = {"lag_rule_startup": {"lag_rule": True, "stall_repair": True}}


@pytest.mark.parametrize("repair, startup", [(True, ON), (False, {"lag_rule_startup": {}}), (None, {"lag_rule_startup": {}}),
                                             (None, None)])
def test_no_problem_if_the_program_had_the_repair_as_set(tmp_path, repair, startup):
    assert _package(tmp_path, startup, repair) == []


@pytest.mark.parametrize("startup", [
    {"lag_rule_startup": {"lag_rule": True}},   # a program that does not know the option
    {"lag_rule_startup": {"lag_rule": True, "stall_repair": False}},
    {"lag_rule_startup": {"lag_rule": True, "stall_repair": "true"}},
    {"controller": {"stall_repair": True}}, {"lag_rule_startup": None}, [], None,
    json.dumps(ON)[:-9]])   # a file that was cut off
def test_a_repair_that_was_set_but_not_on_in_the_program_is_a_problem(tmp_path, startup):
    problem, = _package(tmp_path, startup, repair=True)
    assert problem == "controller.stall_repair is true, but the program did not report it at its start"


def test_exactly_one_late_round_of_the_client_that_was_set_is_no_problem(tmp_path):
    assert _package(tmp_path, event=EVENT, rounds=((0, 0.0), (7, 20000.0))) == []


@pytest.mark.parametrize("rounds, found", [
    (((0, 0.0), (7, 0.0)), "none"), (((7, 20000.0), (7, 20000.0)), "7, 7"), (((0, 20000.0), (7, 0.0)), "0"),
    (((0, 20000.0), (7, 20000.0)), "0, 7")])
def test_a_stall_event_without_exactly_one_late_round_of_its_client_is_a_problem(tmp_path, rounds, found):
    problem, = _package(tmp_path, event=EVENT, rounds=rounds)
    assert problem == f"stall event: expected one late round, of client 7, found late rounds of clients: {found}"


@pytest.mark.parametrize("words, key", [
    (" ".join(f"--set simulation.stall_event.{k}={v}" for k, v in EVENT.items()), "simulation.stall_event.client"),
    ("--set controller.stall_repair=true", "controller.stall_repair"),
])
def test_preflight_refuses_a_line_that_sets_an_option_its_stage_does_not_have(tmp_path, words, key):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    path = lists / "s11_core_fanout16_1A.txt"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if "--tag fanout_lag_n16_sync_cap20_" in line)
    lines[at] = lines[at].replace("--tag ", f"{words} --tag ")
    path.write_text("".join(lines), encoding="utf-8")
    command = [sys.executable, str(KIT / "preflight.py"), "--split-rows", "train=7473,test=1319", "--stage",
               "s11_core_fanout16", "--lists-dir", str(lists)]
    result = subprocess.run(command, capture_output=True, text=True, cwd=str(REPO), env=dict(os.environ), check=False)
    assert result.returncode == 1 and "PREFLIGHT FAILED" in result.stdout and key in result.stdout
