"""The package keeps the columns of controller.lag_rule_depth_form and controller.lag_rule_price_profile for the runs that have them, and
is unchanged for the others."""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tests"))

import package_runs as pr  # noqa: E402
import test_stall_event_package as base  # noqa: E402

# as the program writes them: no mean of tokens per round yet in the first round, and True, False as text
FORM = {"lag_y": ["", "2.4000000000000004"], "lag_term": ["0.0", "-1.2000000000000002"], "lag_form_reaction": ["round", "round"],
        "lag_form_half_round": ["True", "True"]}


def _packed(tmp_path, columns, form=None, profile=None, shared=None, shorten=None):
    """A run of the lag rule with these columns more, through the packager. Returns (problems, header, rows)."""
    raw = tmp_path / "out" / "runs" / "x" / "raw"
    raw.mkdir(parents=True)
    for name in ("x.log", "x.meta"):
        (raw.parents[1] / name).write_text("exit=0\n")
    cfg = base._config()
    cfg["controller"] = {"policy": "capacity_dpp", "lag_rule": True, **({"lag_rule_depth_form": form} if form else {}),
                         **({"lag_rule_price_profile": profile} if profile else {}),
                         **({"lag_rule_shared_acceptance": shared} if shared else {}),
                         **({"lag_rule_shorten_to_fit": shorten} if shorten is not None else {})}
    (raw / "run_artifacts").mkdir()
    (raw / "run_artifacts/run_config.json").write_text(json.dumps({"lag_rule_startup": {"depth_form": form, "price_profile": profile, "shared_acceptance": shared,
                                                                                      "shorten_to_fit": shorten}}))
    (raw / "run.yaml").write_text(yaml.safe_dump(cfg))
    lag = {name: [1.0, 2.0] for name in pr.LAG_COLUMNS}
    pd.concat([base._rounds(**lag), pd.DataFrame(columns)], axis=1).to_csv(raw / "run.csv", index=False)
    _, problems = pr.package_run("some_stage", "native", "x", tmp_path / "out", tmp_path / "staging", lambda ds, count: [], None)
    text = gzip.decompress((tmp_path / "staging" / "x" / "rounds_reduced.csv.gz").read_bytes()).decode()
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    return problems, text.splitlines()[0].split(","), rows


@pytest.mark.parametrize("reaction", ["round", "damped", "0.5"])
def test_a_run_with_the_four_columns_keeps_them(tmp_path, reaction):
    columns = {**FORM, "lag_form_reaction": [reaction] * 2}
    problems, header, rows = _packed(tmp_path, columns, {"reaction": reaction, "half_round": True})
    assert problems == [] and header == [*pr.REDUCED_COLUMNS, *pr.LAG_COLUMNS, *FORM]
    assert {name: [row[name] for row in rows] for name in FORM} == columns


def test_a_run_without_them_is_packed_as_before(tmp_path):
    problems, header, rows = _packed(tmp_path, {})
    assert problems == [] and header == pr.REDUCED_COLUMNS + pr.LAG_COLUMNS and len(rows) == 2
    assert not set(FORM) & set(pr.LAG_COLUMNS)


def test_a_run_with_only_a_part_of_them_is_a_problem(tmp_path):
    columns = {name: values for name, values in FORM.items() if name != "lag_term"}
    problems, header, _ = _packed(tmp_path, columns)
    assert problems == ["columns missing: lag_term"] and [name for name in header if name in FORM] == list(columns)


RATIO = {"lag_price_ratio": ["1.0", "1.0400000000000003"]}
PROFILE = {"fixed_ms": 45.72, "per_request_ms": 0.0, "per_position_ms": 1.701}


def test_a_run_with_the_price_ratio_keeps_it(tmp_path):
    problems, header, rows = _packed(tmp_path, RATIO, profile=PROFILE)
    assert problems == [] and header == [*pr.REDUCED_COLUMNS, *pr.LAG_COLUMNS, "lag_price_ratio"]
    assert [row["lag_price_ratio"] for row in rows] == RATIO["lag_price_ratio"]
    assert "lag_price_ratio" not in pr.LAG_COLUMNS


def test_a_run_with_both_options_keeps_all_five(tmp_path):
    problems, header, _ = _packed(tmp_path, {**FORM, **RATIO}, {"reaction": "round", "half_round": True}, PROFILE)
    assert problems == [] and header[-5:] == [*FORM, "lag_price_ratio"]


def test_an_option_without_its_columns_is_a_problem(tmp_path):
    problems, _, _ = _packed(tmp_path, {}, {"reaction": 0.3, "half_round": True}, PROFILE)
    assert problems == ["columns missing: lag_y,lag_term,lag_form_reaction,lag_form_half_round,lag_price_ratio"]


JOINER = {"lag_shared_up": ["0.68,0.62,0.5,0.5", ""], "lag_shared_accepted": ["31,12,0,0", ""], "lag_shared_rejected": ["9,8,0,0", ""]}


@pytest.mark.parametrize("columns", [JOINER, {name: ["", ""] for name in JOINER}])
def test_the_columns_of_the_shared_acceptance_keep_their_text_and_their_empty_cells(tmp_path, columns):
    problems, header, rows = _packed(tmp_path, columns, shared=True)
    assert problems == [] and header == [*pr.REDUCED_COLUMNS, *pr.LAG_COLUMNS, *JOINER]
    assert {name: [row[name] for row in rows] for name in JOINER} == columns


def test_the_shared_acceptance_without_its_columns_is_a_problem(tmp_path):
    assert _packed(tmp_path, {}, shared=True)[0] == ["columns missing: lag_shared_up,lag_shared_accepted,lag_shared_rejected"]


LOST = {"lag_shorten_acted": ["True", "False"], "lag_shorten_dropped": ["2", "0"], "lag_shorten_own_dropped": ["1", "0"]}


def test_the_lost_tokens_of_a_batch_are_kept(tmp_path):
    problems, header, rows = _packed(tmp_path, LOST, shorten=True)
    assert problems == [] and header == [*pr.REDUCED_COLUMNS, *pr.LAG_COLUMNS, *LOST]
    assert {name: [row[name] for row in rows] for name in LOST} == LOST


def test_the_shortened_drafts_without_their_columns_are_a_problem(tmp_path):
    """Also outside the main stages. A run in which the option is written as false has no columns and no problem."""
    assert _packed(tmp_path / "on", {}, shorten=True)[0] == ["columns missing: lag_shorten_acted,lag_shorten_dropped,lag_shorten_own_dropped"]
    part = {name: values for name, values in LOST.items() if name != "lag_shorten_dropped"}
    assert _packed(tmp_path / "part", part, shorten=True)[0] == ["columns missing: lag_shorten_dropped"]
    assert _packed(tmp_path / "off", {}, shorten=False)[0] == []
