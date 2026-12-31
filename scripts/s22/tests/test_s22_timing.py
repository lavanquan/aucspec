"""Tests of time_heads.py with the stand-ins, in one process. The made-up states name token, place and layer, so what reaches the head can be
compared with the texts. Clock: a forward pass takes 23 ms and 0.115 ms for each position, the output layer 0.9 ms; the choice of the
states 0.3 ms for each call, the first pass 2 ms and 0.01 ms for each answer, each further draft 1.5 ms."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KIT), str(KIT.parent / "s19/tests")]
import s22_common as s22  # noqa: E402,F401
from s19_tools import altered, rejects, untouched_vllm  # noqa: E402

import torch  # noqa: E402

import capture  # noqa: E402
import head_model  # noqa: E402
import pilot_rows  # noqa: E402
import stand_in_heads  # noqa: E402
import time_heads  # noqa: E402

SIZES, DRAFTS = (3, 5), (1, 4, 8)
LAYERS = (2, 14, 25)


@pytest.fixture(scope="module", autouse=True)
def installed():
    stand_in_heads.install()
    stand_in_heads.install = lambda: None                # only once in this process


@pytest.fixture()
def rounds(monkeypatch):
    """Every call of heads_round with the states that its passes were given."""
    found, passes = [], []
    first, whole = head_model.HeadCache.first_pass, capture.HeadWorker.heads_round

    def noted_pass(self, rows, states, tokens):
        passes.append((list(rows), [self.read[row] for row in rows], states.clone(), [list(t) for t in tokens]))
        return first(self, rows, states, tokens)

    def noted_round(self, name, drafts, answers, question=None):
        passes.clear()
        answer = whole(self, name, drafts, answers, question)
        found.append((name, drafts, len(answers), question is not None, list(passes)))
        return answer
    monkeypatch.setattr(head_model.HeadCache, "first_pass", noted_pass)
    monkeypatch.setattr(capture.HeadWorker, "heads_round", noted_round)
    return found


def run(tmp_path, monkeypatch, module=time_heads, name="run"):
    """One dry run of a job with few sizes. Returns exit code, rows and check.txt."""
    untouched_vllm()
    folder = tmp_path / name
    folder.mkdir()
    for place in (module, pilot_rows):
        monkeypatch.setattr(place, "SIZES", SIZES)
        monkeypatch.setattr(place, "DRAFTS", DRAFTS)
    monkeypatch.setitem(sys.modules, "time_heads", module)
    code = module.main(["--target", "7b", "--job", "2", "--out-dir", str(folder), "--dry-run"])
    with gzip.open(folder / "timing.csv.gz", "rt") as handle:
        rows = list(csv.DictReader(handle))
    return code, rows, (folder / "check.txt").read_text().splitlines(), json.loads((folder / "meta.json").read_text())


def state(token: int, place: int) -> torch.Tensor:
    return torch.cat([stand_in_heads.made_up_state(torch.tensor([token]), torch.tensor([place]), layer)[0] for layer in LAYERS])


def check_what_the_head_reads(rounds) -> None:
    """At each place the state of the token there, and with it the token behind."""
    seen = set()
    for _, drafts, size, asked, passes in rounds:
        assert len(passes) == 1 + asked
        for number, (rows, read, states, tokens) in enumerate(passes):
            is_question = asked and number == 0
            assert rows == ([size] if is_question else list(range(size)))
            start = 0
            for row, before, new in zip(rows, read, tokens):
                assert before == 0 if is_question else before in range(164, 435, 9), before     # 165 to 435 tokens, 300 on average
                assert len(new) == 114 if is_question else 1 <= len(new) <= 9
                for i in range(1, len(new)):              # the token behind place i - 1 is the one at place i
                    assert torch.equal(states[start + i], state(new[i - 1], before + i)), (row, i)
                start += len(new)
            assert start == len(states)
        seen.add((drafts, size, asked))
    assert seen == {(d, n, q) for d in DRAFTS for n in SIZES for q in (True, False)}


def test_the_right_states_and_tokens_reach_the_head(tmp_path, monkeypatch, rounds):
    code, _, lines, _ = run(tmp_path, monkeypatch)
    assert code == 0 and lines[0] == "DRY RUN OK", lines
    check_what_the_head_reads(rounds)
    rounds.clear()
    run(tmp_path, monkeypatch, altered(time_heads, ("texts[name][place:place + count]", "texts[name][place - 1:place - 1 + count]")), "late")
    rejects(check_what_the_head_reads, rounds)
    rounds.clear()
    places = capture.HeadWorker._places
    monkeypatch.setattr(capture.HeadWorker, "_places", lambda self: {k: (max(a - 1, 0), n) for k, (a, n) in places(self).items()})
    run(tmp_path, monkeypatch, name="shifted")
    rejects(check_what_the_head_reads, rounds)


def check_order(rounds) -> None:
    """Of the two heads, each one comes first in half of the calls, for every combination."""
    first: dict[tuple, list[str]] = {}
    for one, other in zip(rounds[::2], rounds[1::2]):
        assert one[0] != other[0] and one[1:4] == other[1:4]
        first.setdefault((one[1:4]), []).append(one[0])
    assert len(first) >= 2 * len(SIZES) * len(DRAFTS)
    for key, names in first.items():
        assert abs(names.count("7b_a") - names.count("7b_b")) <= len(names) / 10, (key, names.count("7b_a"), len(names))


def test_the_two_heads_take_turns(tmp_path, monkeypatch, rounds):
    run(tmp_path, monkeypatch)
    check_order(rounds)
    turns = "for head in heads if call % 2 else heads[::-1]:\n                    found, call_ms = self._head_round(head, texts, names, place, "
    for number, (end, kept) in enumerate((("new, drafts, asked)", "new, drafts, asked)"), ("[count] * size, 1, [])", "[count] * size, 1, [])"))):
        rounds.clear()
        run(tmp_path, monkeypatch, altered(time_heads, (turns + end, turns.replace(" if call % 2 else heads[::-1]", "") + kept)), f"same_{number}")
        rejects(check_order, rounds)


# ---- the states of a pilot ----

def pilot(tmp_path, monkeypatch, module=time_heads, name="pilot"):
    """The comparison of the states in a pilot with few sizes, without the engine that only times the plain check."""
    untouched_vllm()
    folder = tmp_path / name
    folder.mkdir()
    for place in (module, pilot_rows):
        monkeypatch.setattr(place, "PILOT_SIZES", (3,))
        monkeypatch.setattr(place, "PILOT_DRAFTS", (4,))

    def parts(args, folder):
        (folder / "plain.csv.gz").write_bytes(b"")
        assert module.write_reference(args) == 0
        return []
    monkeypatch.setattr(module, "run_parts", parts)
    monkeypatch.setitem(sys.modules, "time_heads", module)
    code = module.main(["--target", "7b", "--pilot", "--out-dir", str(folder), "--dry-run"])
    path = folder / "states.csv"
    return code, list(csv.DictReader(path.open())) if path.exists() else [], (folder / "check.txt").read_text().splitlines()


def check_states(code, rows, lines) -> None:
    """Every captured state is that of its layer in the other computation, and not that of a neighbour."""
    assert code == 0 and lines[0] == "DRY RUN OK", lines
    assert pilot_rows.states_problems(rows) == [] and {int(row["captured_layer"]) for row in rows} == set(LAYERS)
    for row in rows:
        assert (float(row["cosine"]) > 0.999) == (row["captured_layer"] == row["compared_layer"]), row


def test_the_states_of_two_prompts_that_begin_alike(tmp_path, monkeypatch):
    one, other = stand_in_heads.TimingSource("7b").prompts()
    assert one[:46] == other[:46] and one[46] != other[46]
    check_states(*pilot(tmp_path, monkeypatch))
    reset = """            if self.bench.answers.scheduler.reset_prefix_cache() is not True:
                raise RuntimeError("the prefix cache was not emptied, since an answer is still open")
"""
    code, _, lines = pilot(tmp_path, monkeypatch, altered(time_heads, (reset, "")), "without")
    assert code == 3 and any("places of a prompt of 135 tokens were read in one step" in line for line in lines), lines
    layer = altered(time_heads, ('captured[f"captured_{i}"]', 'captured[f"captured_{(i + 1) % 3}"]'))
    rejects(check_states, *pilot(tmp_path, monkeypatch, layer, "other_layer"))


def test_a_prefix_cache_that_cannot_be_emptied_is_a_problem(tmp_path, monkeypatch):
    """An answer that is still open holds blocks, and the engine then refuses."""
    left_open = altered(time_heads, ('            self.bench.answers.close("state")\n', ""))
    code, _, lines = pilot(tmp_path, monkeypatch, left_open)
    assert code == 3 and any("the prefix cache was not emptied" in line for line in lines), lines


def near(text: str, wanted: float) -> bool:
    return abs(float(text) - wanted) < 1e-6 * max(1, wanted)


def check_rows(rows) -> None:
    """Every time against the made-up clock, computed here."""
    assert len(rows) == 2 * 30 * (2 * len(SIZES) * len(DRAFTS) + 4 * len(SIZES))
    accepted = {}
    for row in rows:
        size, drafts, kind = int(row["size"]), int(row["drafts"]), row["kind"]
        assert (row["job"], row["target"]) == ("2", "7b") and 1 <= int(row["repeat"]) <= 30
        first, rest = 2.0 + 0.01 * size, 1.5 * (drafts - 1)
        assert near(row["first_ms"], first) and float(row["call_ms"]) >= float(row["rows_ms"])
        if kind == "first":
            assert (row["check_ms"], row["question_ms"], row["rest_ms"], drafts) == ("", "", "", 1)
            assert near(row["rows_ms"], 0.3) and near(row["head_ms"], first) and int(row["positions"]) // size in (1, 3, 5, 9)
            continue
        asked = kind == "question"
        assert near(row["rows_ms"], 0.6 if asked else 0.3) and near(row["rest_ms"], rest)
        assert (row["question_ms"] == "") != asked and (not asked or near(row["question_ms"], 2.01))
        assert near(row["head_ms"], first + rest + (2.01 if asked else 0)), row
        assert near(row["check_ms"], 23 + 0.115 * (size * (drafts + 1) + 114 * asked) + 0.9), row
        assert size <= int(row["positions"]) <= size * (drafts + 1)
        accepted.setdefault(drafts, []).append(int(row["positions"]) / size - 1)
        # both heads follow the same check
        assert sum((r["kind"], r["size"], r["drafts"], r["repeat"], r["check_ms"], r["positions"]) == tuple(
            row[c] for c in ("kind", "size", "drafts", "repeat", "check_ms", "positions")) for r in rows) == 2
    for drafts, found in accepted.items():
        wanted = sum(0.75 ** i for i in range(1, drafts + 1))
        assert abs(sum(found) / len(found) - wanted) < 0.35, (drafts, wanted)


def test_every_time_stands_in_its_column(tmp_path, monkeypatch):
    code, rows, _, meta = run(tmp_path, monkeypatch)
    assert code == 0 and list(rows[0]) == pilot_rows.COLUMNS
    check_rows(rows)
    assert set(pilot_rows.NUMBERS) == set(meta["clocks"]) and meta["job"] == 2 and meta["dry_run"] is True
    assert {"commit", "tree_clean", "heads"} <= set(meta)
    for number, change in enumerate((('found["question_ms"] + found["first_ms"]', 'found["rows_ms"] + found["first_ms"]'),
                                     ("for count in self._accepted(size, drafts)", "for count in [drafts] * size"))):
        rejects(check_rows, run(tmp_path, monkeypatch, altered(time_heads, change), f"wrong_{number}")[1])


def test_states_that_are_not_finite_are_a_problem(tmp_path, monkeypatch):
    made = stand_in_heads.made_up_state

    def sometimes(tokens, places, layer):
        found = made(tokens, places, layer)
        found[tokens % 256 == 77] = float("nan")
        return found
    monkeypatch.setattr(stand_in_heads, "made_up_state", sometimes)
    code, _, lines, _ = run(tmp_path, monkeypatch)
    assert code == 3 and lines[0] == "DRY RUN PROBLEM" and any("not finite" in line for line in lines), lines


def test_a_run_with_missing_rows_is_a_problem(tmp_path, monkeypatch):
    module = altered(time_heads,
                     ("self.rounds(texts, size, drafts, range(1, CALLS + 1))", "self.rounds(texts, size, drafts, range(1, CALLS))"))
    code, _, lines, _ = run(tmp_path, monkeypatch, module)
    assert code == 3 and any("29 rows, 30 expected" in line for line in lines), lines


# ---- the numbers of rows ----

def test_missing_and_extra_rows():
    base = {"check_ms": "1", "head": "a", "drafts": "4"}
    rows = [dict(base, kind=kind, size=str(n), drafts=str(g), positions="99") for kind in ("round", "question") for n in pilot_rows.PILOT_SIZES
            for g in pilot_rows.PILOT_DRAFTS for _ in range(30)]
    rows += [dict(base, kind="first", size=str(n), drafts="1", positions=str(n * p)) for n in pilot_rows.PILOT_SIZES for p in (1, 3, 5, 9) for _ in range(30)]
    assert pilot_rows.rows_problems(rows, ["a"], True) == []
    assert pilot_rows.rows_problems(rows[1:], ["a"], True) == ["a, round, 4, 4, 0: 29 rows, 30 expected"]
    assert len(pilot_rows.rows_problems(rows, ["a", "b"], True)) == 30
    assert pilot_rows.rows_problems([*rows, rows[-1]], ["a"], True) == ["a, first, 64, 1, 9: 31 rows, 30 expected"]
    plain = [{"size": str(n), "drafts": str(g)} for n in (16, 64) for g in (4, 8) for _ in range(30)]
    assert pilot_rows.plain_problems(plain) == [] and len(pilot_rows.plain_problems(plain[:-1])) == 1
    states = [{"prompt": str(p), "captured_layer": str(i), "compared_layer": str(i + d)} for p in (0, 1) for i in LAYERS for d in (-1, 0, 1)]
    assert pilot_rows.states_problems(states) == [] and len(pilot_rows.states_problems(states[:-1])) == 1


def test_accepted_drafts_stop_at_the_first_wrong_one():
    import random

    class Some(time_heads.HeadTimings):
        def __init__(self):
            self.draw = random.Random(1)
    found = Some()._accepted(20000, 4)
    share = [found.count(n) / 20000 for n in range(5)]
    assert all(abs(s - w) < 0.02 for s, w in zip(share, (0.25, 0.1875, 0.1406, 0.1055, 0.3164))), share
