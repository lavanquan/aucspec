"""The packager: what is a problem in a run of the newer stages, and a rounds file without rounds in any stage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tests"))

import compare_run_config as crc  # noqa: E402
import package_runs as pr  # noqa: E402
import test_kit as tk  # noqa: E402

GOOD = {"exit": "0", "tree_clean": "yes", "clients_checked": 40, "clients_param_mismatch": 0, "rows_prompt_not_in_catalog": 0}
NEVER = {"client": 20, "start_ms": 60000, "delay_ms": "never"}
NO_LIST = "stall repair: summary.json has no list of the removed clients"


def _problems(tmp_path, fields=None, repair=None, event=None, summary=None):
    cfg = {"simulation": {"num_clients": 40, **({} if event is None else {"stall_event": event})},
           "controller": {"lag_rule": True, **({} if repair is None else {"stall_repair": repair})}}
    path = tmp_path / "summary.json"
    if summary is not None:
        path.write_text(summary if isinstance(summary, str) else json.dumps({"lag_rule": {"stall_removed_events": summary}}), encoding="utf-8")
    return pr.main_stage_problems(GOOD | (fields or {}), cfg, path)


def test_a_good_run_has_no_problem(tmp_path):
    assert _problems(tmp_path) == []                                       # without the repair nobody reads the summary
    assert _problems(tmp_path, repair=True, summary=[]) == []
    assert _problems(tmp_path, repair=True, event=NEVER, summary=[[20, 63000.0, 61000.0]]) == []
    assert _problems(tmp_path, event=NEVER) == []


@pytest.mark.parametrize("fields, problem", [
    ({"exit": "1"}, "exit=1"), ({"exit": "missing"}, "exit=missing"), ({"tree_clean": "no"}, "tree_clean=no"), ({"tree_clean": "unknown"}, "tree_clean=unknown"),
    ({"clients_checked": 39}, "clients_checked=39 of 40"), ({"clients_param_mismatch": 1}, "clients_param_mismatch=1"),
    ({"rows_prompt_not_in_catalog": 3}, "rows_prompt_not_in_catalog=3"),
    ({"rows_prompt_not_in_catalog": "prompt column missing"}, "rows_prompt_not_in_catalog=prompt column missing")])
def test_a_field_that_only_stood_in_the_file_is_a_problem(tmp_path, fields, problem):
    assert _problems(tmp_path, fields) == [problem]


def test_a_check_that_did_not_run_is_a_problem(tmp_path):
    fields = {"exit": "0", "tree_clean": "yes"}
    assert pr.main_stage_problems(fields, {"simulation": {"num_clients": 40}}, tmp_path / "no.json") == [
        "the clients were not checked: no population file", "rows_prompt_not_in_catalog=not checked"]


@pytest.mark.parametrize("event, summary, problem", [
    (None, [[7, 63000.0, 61000.0]], "stall repair: expected removed clients: none, found: 7"),
    (NEVER, [[7, 63000.0, 61000.0]], "stall repair: expected removed clients: 20, found: 7"),
    (NEVER, [[20, 63000.0, 61000.0], [7, 64000.0, 62000.0]], "stall repair: expected removed clients: 20, found: 20, 7"),
    (NEVER, [[20, 63000.0, 61000.0], [20, 80000.0, 78000.0]], "stall repair: expected removed clients: 20, found: 20, 20"),
    (NEVER, [], "stall repair: expected removed clients: 20, found: none"),
    (NEVER, None, NO_LIST), (None, "{}", NO_LIST), (None, "[]", NO_LIST), (None, '{"lag_rule": {"stall_rem', NO_LIST)])
def test_the_repair_removes_the_stalled_client_once_and_nobody_else(tmp_path, event, summary, problem):
    assert _problems(tmp_path, repair=True, event=event, summary=summary) == [problem]


# --- the settings of a run against its tag, and a file that was cut off ---------------------------------------------------------------

F64 = "fanout_lag_n64_sync_cap20_add-k0.3half-first-stallfix-ratio_mixed_train_long300_s3931"
TRACE = "fanout_lag_n64_sync_cap20_dyn510_s3911"


def _rounds_with_window(warmup=30000.0, end=300000.0):
    return pd.DataFrame({"experiment_warmup_end_ms": [warmup] * 3, "experiment_measurement_end_ms": [end] * 3})


def _settings(tag):
    stage, mode, line = crc.line_of_tag(tag)
    return stage, crc.config_of_line(mode, line)


def test_the_settings_of_the_list_line_are_no_problem():
    stage, cfg = _settings(F64)
    cfg["simulation"]["output_csv"], cfg["dataset"]["num_questions"] = "elsewhere.csv", 7
    assert pr.settings_problems(stage, F64, cfg, _rounds_with_window()) == []


@pytest.mark.parametrize("tag, path, value, problem", [
    (F64, "simulation.seed", 3932, "simulation.seed is 3932, the list line says 3931"),
    (F64, "simulation.min_interactivity_tps", 6.0, "simulation.min_interactivity_tps is 6.0, the list line says 5.1"),
    (F64, "controller.lag_rule_price_profile.per_position_ms", 2.15,
     "controller.lag_rule_price_profile.per_position_ms is 2.15, the list line says 1.701"),
    (F64, "controller.lag_rule_depth_form.reaction", 0.5, "controller.lag_rule_depth_form.reaction is 0.5, the list line says 0.3"),
    (F64, "clients.draft_speed_factors", [0.5, 2.0], "clients.draft_speed_factors is [0.5, 2.0], the list line says [2.0, 0.5]"),
    (TRACE, "simulation.membership_event", None, "simulation.membership_event is <absent>, the list line says fanout_dyn_510s")])
def test_another_setting_than_that_of_the_tag_is_a_problem(tag, path, value, problem):
    stage, cfg = _settings(tag)
    *sections, key = path.split(".")
    node = cfg
    for name in sections:
        node = node[name]
    assert node[key] != value
    if value is None:
        del node[key]
    else:
        node[key] = value
    window = _rounds_with_window() if tag == F64 else _rounds_with_window(end=510000.0)
    assert pr.settings_problems(stage, tag, cfg, window) == [problem]


def test_another_window_is_a_problem():
    stage, cfg = _settings(F64)
    assert pr.settings_problems(stage, F64, cfg, _rounds_with_window(end=150000.0)) == [
        "experiment_measurement_end_ms of the rounds is not 300000, as in the run YAML"]
    cfg["experiment"]["measurement_seconds"] = 120.0
    assert pr.settings_problems(stage, F64, cfg, _rounds_with_window(end=150000.0)) == [
        "experiment.measurement_seconds is 120.0, the list line says 270.0"]


def test_a_tag_of_no_list_is_a_problem():
    stage, cfg = _settings(F64)
    problem, = pr.settings_problems(stage, F64.replace("s3931", "s3999"), cfg, _rounds_with_window())
    assert problem.startswith("the settings were not compared: no list line has the tag")


SILENT = "the run log does not say once how many rounds were written"


@pytest.mark.parametrize("log, problems", [
    ("x\nWrote 3 records to y.csv\nz\n", []), ("Wrote 4 records to y.csv\n", ["the rounds file has 3 rounds, the run log says 4"]),
    ("killed\n", [SILENT]), (None, [SILENT])])
def test_another_number_of_rounds_than_the_log_says_is_a_problem(tmp_path, log, problems):
    if log is not None:
        (tmp_path / "r.log").write_text(log, encoding="utf-8")
    assert pr.count_problems(3, tmp_path / "r.log") == problems


# --- through the whole packager -----------------------------------------------------------------------------------------------------

NEW, OLD = "s13_rtt200", "s12_depths_fanout"
TAGS = {NEW: "fanout_fcfs_depth4_n32_sync_rtt200_s3921", OLD: "fanout_static_depth2_n40_sync_x12.6_s3751"}


@pytest.mark.parametrize("stage", [NEW, OLD])
def test_a_changed_tree_is_a_problem_in_the_newer_stages_only(tmp_path, stage):
    """The exit code of the packager follows; the older stages keep the packages and the codes that they had."""
    stages, lists, outdir = tk._fake_stage(tmp_path, stage, [TAGS[stage]])
    meta = outdir / "logs/run_meta_7_A.txt"
    meta.write_text(meta.read_text().replace("status_short_begin\n", "status_short_begin\n M file.py\n"), encoding="utf-8")
    code = pr.package_stage(stage, outdir, tmp_path / "packages", stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: tk.PROMPTS[:count])
    sanity = tk._sanity(tk._members(tmp_path / f"packages/s8_{stage}_all.tar.gz"), TAGS[stage], stage)
    assert sanity["tree_clean"] == "no" and ("tree_clean=no" in sanity["problems"]) is (stage == NEW)
    assert code == 1 or stage == OLD


NO_ROUNDS, INSIDE = "the rounds file has no rounds", "the rounds file ends inside a line"


@pytest.mark.parametrize("cut, problem", [
    (lambda whole: "", NO_ROUNDS), (lambda whole: "\n", NO_ROUNDS), (lambda whole: whole.split("\n")[0] + "\n", NO_ROUNDS),
    (lambda whole: whole[:-1], INSIDE), (lambda whole: whole[:whole.rindex('"')], INSIDE), (lambda whole: whole[:2 * len(whole) // 3], INSIDE)])
@pytest.mark.parametrize("stage", [NEW, "tailcheck"])
def test_a_rounds_file_that_cannot_be_read_is_reported_and_the_others_are_packed(tmp_path, capsys, stage, cut, problem):
    empty, good = {NEW: (TAGS[NEW], TAGS[NEW][:-1] + "2"), "tailcheck": ("native_static_depth4_n64_tail8_s1", "native_static_depth4_n64_tail8_s2")}[stage]
    stages, lists, outdir = tk._fake_stage(tmp_path, stage, [empty, good])
    rounds = outdir / "runs" / empty / "raw/label.csv"
    rounds.write_text(cut(rounds.read_text(encoding="utf-8")), encoding="utf-8")
    code = pr.package_stage(stage, outdir, tmp_path / "packages", stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: tk.PROMPTS[:count])
    members = tk._members(tmp_path / f"packages/s8_{stage}_all.tar.gz")
    root = f"s8_{stage}_all"
    assert code == 1 and f"{empty} packaged exit=0 problems" in capsys.readouterr().out
    assert tk._sanity(members, empty, stage)["problems"] == problem
    assert {f"{root}/{empty}/run.yaml", f"{root}/{empty}/summary.json", f"{root}/{good}/rounds_reduced.csv.gz"} <= set(members)
    assert f"{root}/{empty}/rounds_reduced.csv.gz" not in members
