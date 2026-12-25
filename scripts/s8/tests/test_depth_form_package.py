"""The package keeps the four columns of controller.lag_rule_depth_form for the runs that have them, and is unchanged for the others."""

from __future__ import annotations

import csv
import gzip
import io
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


def _packed(tmp_path, columns, form=None):
    """A run of the lag rule with these columns more, through the packager. Returns (problems, header, rows)."""
    raw = tmp_path / "out" / "runs" / "x" / "raw"
    raw.mkdir(parents=True)
    for name in ("x.log", "x.meta"):
        (raw.parents[1] / name).write_text("exit=0\n")
    cfg = base._config()
    cfg["controller"] = {"policy": "capacity_dpp", "lag_rule": True, **({"lag_rule_depth_form": form} if form else {})}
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
