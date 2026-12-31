"""Columns and numbers of rows of the timing files. Plain Python: the runs, the gate and the tests take them from here."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

COLUMNS = ["job", "node", "target", "head", "kind", "size", "drafts", "repeat", "check_ms", "rows_ms", "question_ms", "first_ms", "rest_ms",
           "head_ms", "call_ms", "positions"]
NUMBERS = ("check_ms", "rows_ms", "question_ms", "first_ms", "rest_ms", "head_ms", "call_ms")
PLAIN_COLUMNS = ["size", "drafts", "repeat", "check_ms"]
STATE_COLUMNS = ["prompt", "captured_layer", "compared_layer", "cosine"]
SIZES, DRAFTS = (4, 8, 11, 16, 28, 32, 48, 64), (1, 2, 3, 4, 6, 8, 12)
PILOT_SIZES, PILOT_DRAFTS = (4, 16, 64), (4, 8, 12)
PLAIN_SIZES, PLAIN_DRAFTS = (16, 64), (4, 8)
FIRST_PLACES = (1, 3, 5, 9)
KINDS = ("round", "question")
REPEATS = 30
STATE_PROMPTS = 2


def _wrong(have: Counter, expected: Mapping[tuple, int]) -> list[str]:
    return [f"{', '.join(map(str, key))}: {have[key]} rows, {expected.get(key, 0)} expected"
            for key in sorted(have.keys() | expected.keys()) if have[key] != expected.get(key, 0)]


def rows_problems(rows: Iterable[Mapping[str, Any]], heads: Sequence[str], pilot: bool) -> list[str]:
    """Combinations (head, kind, answers, drafts, and for the kind first the places of each answer) with a wrong number of rows."""
    sizes, lengths = (PILOT_SIZES, PILOT_DRAFTS) if pilot else (SIZES, DRAFTS)
    expected = {(head, kind, n, g, 0): REPEATS for head in heads for kind in KINDS for n in sizes for g in lengths}
    expected |= {(head, "first", n, 1, p): REPEATS for head in heads for n in sizes for p in FIRST_PLACES}

    def key(row: Mapping[str, Any]) -> tuple:
        size = int(row["size"])
        return row["head"], row["kind"], size, int(row["drafts"]), int(row["positions"]) // size if row["kind"] == "first" else 0
    return _wrong(Counter(map(key, rows)), expected)


def plain_problems(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    return _wrong(Counter((int(r["size"]), int(r["drafts"])) for r in rows), {(n, g): REPEATS for n in PLAIN_SIZES for g in PLAIN_DRAFTS})


def states_problems(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Two prompts, three layers, each with itself and its two neighbours."""
    rows = list(rows)
    have = Counter((int(r["prompt"]), int(r["compared_layer"]) - int(r["captured_layer"])) for r in rows)
    return _wrong(have, {(p, shift): 3 for p in range(STATE_PROMPTS) for shift in (-1, 0, 1)})
