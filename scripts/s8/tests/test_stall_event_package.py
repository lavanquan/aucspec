"""The package and the preflight know simulation.stall_event and controller.stall_repair."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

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
