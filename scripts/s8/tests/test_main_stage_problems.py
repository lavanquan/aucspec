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
    ({"clients_catalog_ran_out": 2}, "clients_catalog_ran_out=2"), ({"rows_prompt_not_in_catalog": 3}, "rows_prompt_not_in_catalog=3"),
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


DAMAGED = "the run log has bytes that are not text"
SILENT = "the run log does not say once how many rounds were written"


@pytest.mark.parametrize("log, problems", [
    ("x\nWrote 3 records to y.csv\nz\n", []), ("Wrote 4 records to y.csv\n", ["the rounds file has 3 rounds, the run log says 4"]),
    ("killed\n", [SILENT]), (None, [SILENT])])
def test_another_number_of_rounds_than_the_log_says_is_a_problem(tmp_path, log, problems):
    if log is not None:
        (tmp_path / "r.log").write_text(log, encoding="utf-8")
    assert pr.log_problems(3, tmp_path / "r.log") == problems


@pytest.mark.parametrize("content, problems", [
    ("Prompts: 100%|\u2588\u2588| caf\u00e9\nWrote 3 records to y.csv\n".encode(), []),     # a progress bar is text
    (b"\xff\xfe\x81\nWrote 3 records to y.csv\n", [DAMAGED]), (b"\0\0\0\nWrote 3 records to y.csv\n", [DAMAGED]),
    (b"Wrote 3 records to y.csv\n\xe2\x96", [DAMAGED]), (b"\xff\nWrote 4 records to y.csv\n", [DAMAGED, "the rounds file has 3 rounds, the run log says 4"]),
    (b"\xffWrote 3 records to y.csv\n", [DAMAGED, SILENT])])
def test_bytes_that_are_not_text_in_the_run_log_are_a_problem(tmp_path, content, problems):
    (tmp_path / "r.log").write_bytes(content)
    assert pr.log_problems(3, tmp_path / "r.log") == problems


def test_a_missing_or_damaged_record_of_the_program_is_a_problem(tmp_path):
    assert pr.record_problems(tmp_path) == ["summary.json missing", "run_config.json missing"]
    for name in ("summary.json", "run_config.json"):
        (tmp_path / name).write_text('{"a": {"b": 1}}', encoding="utf-8")
    assert pr.record_problems(tmp_path) == []
    for damaged in (b"", b'{"a": {"b"', b'{"a": "\xff\xfe"}', b"[]"):
        (tmp_path / "summary.json").write_bytes(damaged)
        assert pr.record_problems(tmp_path) == ["summary.json cannot be read"]


PROFILE = {"controller": {"lag_rule_price_profile": {"fixed_ms": 45.72}}}


@pytest.mark.parametrize("cfg, ratios, problems", [
    (PROFILE, [1.0, 1.1, 1.1], []), (PROFILE, [None] * 3, ["lag_price_ratio is empty in 3 of 3 rounds"]),
    (PROFILE, [1.0, None, 1.1], ["lag_price_ratio is empty in 1 of 3 rounds"]), ({"controller": {}}, [None] * 3, [])])
def test_an_empty_price_ratio_is_a_problem_in_a_run_with_the_profile(cfg, ratios, problems):
    assert pr.ratio_problems(cfg, pd.DataFrame({"lag_price_ratio": ratios}, dtype=float)) == problems


def _shared(cells, on=True):
    """(client, start of the draft in ms, text in the three columns)."""
    df = pd.DataFrame(cells, columns=["client_id", "draft_start_ms", "lag_shared_up"])
    df["lag_shared_accepted"] = df["lag_shared_rejected"] = df["lag_shared_up"]
    return pr.shared_problems({"controller": {"lag_rule_shared_acceptance": on}}, df)


def test_the_shared_acceptance_acts_for_clients_that_join_and_for_no_other():
    """Client 0 was there from the start, clients 1 and 2 join. Empty cells after the first round of a joiner are right."""
    rounds = [(0, 0.0, None), (1, 30000.0, "0.5"), (1, 30400.0, "0.5"), (0, 500.0, None), (1, 31000.0, None), (2, 40000.0, "0.5")]
    assert _shared(rounds) == [] and _shared(rounds[::-1]) == [] and _shared(rounds[:1]) == []
    unused, used = ("shared acceptance: not used in the first round of 1 of 2 clients that joined",
                    "shared acceptance: used in 1 rounds of clients that were there from the start")
    assert _shared([*rounds[:5], (2, 40000.0, None)]) == [unused] and _shared([(0, 0.0, "0.5"), *rounds[1:]]) == [used]
    assert _shared([(0, 0.0, "0.5"), *rounds[1:5], (2, 40000.0, None)]) == [unused, used]
    assert _shared([(0, 0.0, "0.5")], on=False) == []


def _shorten(rows, on=True, accepted=0):
    """(batch, drafted tokens, lost tokens of the round, positions of the batch, lost tokens of the batch); each batch has two requests.
    accepted: the accepted tokens of every round, or of each."""
    df = pd.DataFrame(rows, columns=["verification_batch_id", "gamma", "lag_shorten_own_dropped", "verification_batch_token_cost", "lag_shorten_dropped"])
    df["verification_batch_size"], df["lag_shorten_acted"], df["accepted_length"] = 2, df["lag_shorten_dropped"] > 0, accepted
    return pr.shorten_problems({"controller": {"lag_rule_shorten_to_fit": on}}, df)


def test_the_lost_tokens_must_fit_the_positions_of_the_batch():
    """Batch 7 has 5 + 2 positions drafted and verifies 4 + 2, batch 8 verifies all. Of batch 9 only one round is in the file."""
    rows = [(7, 4, 1, 6, 1), (7, 1, 0, 6, 1), (8, 4, 0, 6, 0), (8, 0, 0, 6, 0), (9, 4, 0, 99, 3)]
    assert _shorten(rows) == []
    one = ["shortened drafts: the lost tokens do not fit the positions of 1 batches"]
    assert _shorten([(7, 4, 0, 7, 1), *rows[1:]]) == one          # the batch says one lost token, no round has it
    assert _shorten([(7, 4, 1, 7, 1), (7, 1, 0, 7, 1), *rows[2:]]) == one    # the positions count the lost token
    assert _shorten([(7, 4, 1, 7, 1), (7, 1, 0, 7, 1), *rows[2:]], on=False) == []
    assert _shorten([*rows[:4], (9, 4, None, 99, 3)]) == ["shortened drafts: empty cells in 1 of 5 rounds"]
    df = pd.DataFrame({"gamma": [1]})
    assert pr.shorten_problems({"controller": {"lag_rule_shorten_to_fit": True}}, df) == []   # the missing columns are named elsewhere


def test_no_round_accepts_more_tokens_than_were_verified():
    """The server verified the whole draft of the first round and logged the shorter one: every sum still fits. Four tokens accepted of a
    draft of 4 with one lost token are one too many. A client can accept all that was verified, and the last round of batch 9 counts
    although its batch is not whole."""
    rows = [(7, 4, 1, 6, 1), (7, 1, 0, 6, 1), (8, 4, 0, 6, 0), (8, 0, 0, 6, 0), (9, 4, 1, 99, 3)]
    over = "shortened drafts: {} rounds accepted more tokens than were verified"
    assert _shorten(rows, accepted=[3, 1, 4, 0, 3]) == []
    assert _shorten(rows, accepted=[4, 1, 4, 0, 3]) == [over.format(1)] and _shorten(rows, accepted=[4, 1, 4, 0, 4]) == [over.format(2)]
    assert _shorten(rows, accepted=[4, 1, 4, 0, 4], on=False) == []
    assert _shorten([(7, 4, 1, 7, 1), *rows[1:]], accepted=[4, 1, 4, 0, 3]) == [
        "shortened drafts: the lost tokens do not fit the positions of 1 batches", over.format(1)]


@pytest.mark.parametrize("commits, wrong", [
    ({"a": "x", "b": "x", "c": "x"}, {}), ({"a": "x"}, {}), ({}, {}),
    ({"a": "x", "b": "y", "c": "x"}, {"b": "commit=y, other runs of the stage have x"}),
    ({"a": "x", "b": "missing", "c": "x"}, {"b": "commit=missing, other runs of the stage have x"}),
    ({"a": "x", "b": "y"}, {"a": "commit=x, other runs of the stage have y", "b": "commit=y, other runs of the stage have x"})])
def test_the_run_with_another_commit_than_most_has_a_problem(commits, wrong):
    assert {tag: problem for tag in commits for problem in pr.commit_problems(tag, commits)} == wrong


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


def _pack(tmp_path, stage, damage, count=3, catalog=lambda ds, n: tk.PROMPTS[:n]):
    """Runs with seeds in a row, the second one damaged: (exit code, files of the package, tags)."""
    first = TAGS.get(stage, "native_static_depth4_n64_tail8_s1")
    tags = [first[:-1] + str(int(first[-1]) + k) for k in range(count)]
    stages, lists, outdir = tk._fake_stage(tmp_path, stage, tags)
    damage(outdir, tags[1])
    code = pr.package_stage(stage, outdir, tmp_path / "packages", stages_file=stages, lists_dir=lists, catalog_fn=catalog)
    return code, tk._members(tmp_path / f"packages/s8_{stage}_all.tar.gz"), tags


def _cut_after_a_break_in_a_prompt(outdir, tag):
    path = outdir / "runs" / tag / "raw/label.csv"
    df = pd.read_csv(path)
    df["prompt"] = df["prompt"].astype(str) + "\nsecond line, with a comma"
    whole = df.to_csv(index=False)
    path.write_text(whole[:whole.rindex("\nsecond line") + 1], encoding="utf-8")


def _damaged_bytes(outdir, tag):
    path = outdir / "runs" / tag / "raw/label.csv"
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole) // 2] + b"\xff\xfe\x00\x81" + whole[len(whole) // 2 + 4:])


def _no_time_column(outdir, tag):
    path = outdir / "runs" / tag / "raw/label.csv"
    pd.read_csv(path).drop(columns="client_receive_ms").to_csv(path, index=False)


def _cut_yaml(outdir, tag):
    path = outdir / "runs" / tag / "raw/label.yaml"
    text = "dataset: {name: gsm8k}\nsimulation:\n  num_clients: 32\n  seed: 1\n"
    path.write_text(text[:text.index("num_clients") + 5], encoding="utf-8")


@pytest.mark.parametrize("damage, error", [
    (_cut_after_a_break_in_a_prompt, "ParserError"), (_damaged_bytes, "UnicodeDecodeError"), (_no_time_column, "KeyError"), (_cut_yaml, "AttributeError")])
@pytest.mark.parametrize("stage", [NEW, "tailcheck"])
def test_an_error_in_one_run_is_named_and_the_others_are_packed(tmp_path, capsys, stage, damage, error):
    code, members, tags = _pack(tmp_path, stage, damage)
    out, root = capsys.readouterr().out, f"s8_{stage}_all"
    assert code == 1 and f"!! {tags[1]}: packed only in part" in out and f"{tags[1]} packaged exit=0 problems" in out
    sanity = tk._sanity(members, tags[1], stage)
    assert error in sanity["problems"] and sanity["exit"] == "0" and sanity["tag"] == tags[1]
    for name in ("run.log", "run.meta", "run.yaml", "summary.json", "smoke_summary.json"):
        assert f"{root}/{tags[1]}/{name}" in members
    for tag in (tags[0], tags[2]):
        assert f"{root}/{tag}/rounds_reduced.csv.gz" in members and "packed only in part" not in tk._sanity(members, tag, stage)["problems"]


def test_an_error_after_the_rounds_were_compared_keeps_them(tmp_path):
    code, members, tags = _pack(tmp_path, NEW, _no_time_column)
    assert "without its rounds" not in tk._sanity(members, tags[1], NEW)["problems"] and f"s8_{NEW}_all/{tags[1]}/rounds_reduced.csv.gz" in members


@pytest.mark.parametrize("stage", [NEW, OLD])
def test_rounds_that_differ_from_the_raw_file_stop_only_the_older_stages(tmp_path, monkeypatch, capsys, stage):
    """They are never packed. In the newer stages the other runs are."""
    compare = pr.rounds_differences
    bad = TAGS[stage][:-1] + "2"
    monkeypatch.setattr(pr, "rounds_differences", lambda raw, *rest: ["upload_ms"] if f"/{bad}/" in str(raw) else compare(raw, *rest))
    if stage == OLD:
        with pytest.raises(FileNotFoundError):
            _pack(tmp_path, stage, lambda outdir, tag: None)
    else:
        code, members, tags = _pack(tmp_path, stage, lambda outdir, tag: None)
        assert code == 1 and tags[1] == bad and "RoundsDiffer: upload_ms" in tk._sanity(members, bad, stage)["problems"]
        assert [f"s8_{stage}_all/{tag}/rounds_reduced.csv.gz" in members for tag in tags] == [True, False, True]
    assert f"{bad} differs from its raw rounds file in: upload_ms" in capsys.readouterr().out


def test_another_commit_is_named_in_the_package(tmp_path):
    def other(outdir, tag):
        meta = outdir / "runs" / f"{tag}.meta"
        meta.write_text(meta.read_text().replace("job=7", "job=8"), encoding="utf-8")
        (outdir / "logs/run_meta_8_A.txt").write_text(
            "commit=def\njob=8\nslot=A\nstatus_rc=0\nstatus_short_begin\nstatus_short_end\n", encoding="utf-8")
    _, members, tags = _pack(tmp_path, NEW, other)
    assert ["commit=def, other runs of the stage have abc" in tk._sanity(members, tag, NEW)["problems"] for tag in tags] == [False, True, False]


def test_an_empty_price_ratio_is_named_in_the_package(tmp_path):
    def no_ratio(outdir, tag):
        raw = outdir / "runs" / tag / "raw"
        pd.read_csv(raw / "label.csv").assign(lag_price_ratio=None).to_csv(raw / "label.csv", index=False)
        text = (raw / "label.yaml").read_text(encoding="utf-8")
        assert "controller:\n" in text
        (raw / "label.yaml").write_text(text.replace(
            "controller:\n", "controller:\n  lag_rule_price_profile: {fixed_ms: 45.72, per_request_ms: 0.0, per_position_ms: 1.701}\n"), encoding="utf-8")
    _, members, tags = _pack(tmp_path, NEW, no_ratio)
    assert ["lag_price_ratio is empty in " in tk._sanity(members, tag, NEW)["problems"] for tag in tags] == [False, True, False]


def test_a_shared_acceptance_that_was_not_used_is_named_in_the_package(tmp_path):
    def unused(outdir, tag):
        raw = outdir / "runs" / tag / "raw"
        df = pd.read_csv(raw / "label.csv")
        df.assign(draft_start_ms=500.0 + df.index, lag_shared_up=None, lag_shared_accepted=None, lag_shared_rejected=None).to_csv(raw / "label.csv", index=False)
        text = (raw / "label.yaml").read_text(encoding="utf-8")
        assert "controller:\n" in text
        (raw / "label.yaml").write_text(text.replace("controller:\n", "controller:\n  lag_rule_shared_acceptance: true\n"), encoding="utf-8")
    _, members, tags = _pack(tmp_path, NEW, unused)
    assert ["shared acceptance: not used in the first round of" in tk._sanity(members, tag, NEW)["problems"] for tag in tags] == [False, True, False]


@pytest.mark.parametrize("stage", [NEW, "tailcheck"])
@pytest.mark.parametrize("count", [2, 3])
def test_a_damaged_meta_file_costs_only_its_own_run(tmp_path, capsys, stage, count):
    """The first run overlaps with the damaged one, which was in the other slot, and still names it."""
    def damage(outdir, tag):
        path = outdir / "runs" / f"{tag}.meta"
        text = path.read_text(encoding="utf-8").replace("slot=A", "slot=B").replace("start_epoch=100", "start_epoch=20")
        path.write_bytes(text.replace("node=n1", "node=n?").encode().replace(b"n?", b"\xff\xfe\x81"))
    code, members, tags = _pack(tmp_path, stage, damage, count)
    out, root = capsys.readouterr().out, f"s8_{stage}_all"
    assert code == 1 and f"!! {tags[1]}: packed only in part, without its rounds: UnicodeDecodeError" in out and out.count("!! ") == 1
    for tag in tags[:1] + tags[2:]:
        assert f"{root}/{tag}/rounds_reduced.csv.gz" in members
        problems = tk._sanity(members, tag, stage)["problems"]
        assert "packed only in part" not in problems and "commit=" not in problems
    assert tk._sanity(members, tags[0], stage)["companion_runs"] == tags[1]


def test_a_missing_summary_and_a_damaged_log_are_named_in_the_package(tmp_path):
    """The run has no part whose check reads the summary."""
    def damage(outdir, tag):
        (outdir / "runs" / tag / "raw/label_artifacts/summary.json").unlink()
        log = outdir / "runs" / f"{tag}.log"
        log.write_bytes(b"\xff\xfe\x81" + log.read_bytes())
    _, members, tags = _pack(tmp_path, NEW, damage)
    problems = [tk._sanity(members, tag, NEW)["problems"] for tag in tags]
    assert ["summary.json missing" in text for text in problems] == [DAMAGED in text for text in problems] == [False, True, False]
