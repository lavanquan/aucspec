"""The files of a replay. Plain Python, without torch."""

from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path
from typing import Iterable, Sequence

CHAIN = 16
DRAFT_COLUMNS = ["drafter", "version", "prompt", "start", *(f"t{i}" for i in range(1, CHAIN + 1))]
TARGET_COLUMNS = ["prompt", "pos", "recorded_token_id", "best_token_id", "gap"]


def write_rows(path: Path, columns: Sequence[str], rows: Iterable[Sequence]) -> None:
    """A table as .csv or .csv.gz. The file appears under its name only when it is complete."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(f"{path.name}: a row has {len(row)} columns, {len(columns)} expected")
        writer.writerow(row)
    blob = text.getvalue().encode("utf-8")
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(gzip.compress(blob, mtime=0) if path.suffix == ".gz" else blob)
    partial.rename(path)


def write_drafts(path: Path, chains: Iterable[tuple[str, str, int, int, Sequence[int]]]) -> None:
    """chains: drafter, version, prompt, start, the drafted tokens. start: place in the answer, from 0, of the first drafted token"""
    write_rows(path, DRAFT_COLUMNS, ([drafter, version, prompt, start, *tokens] for drafter, version, prompt, start, tokens in chains))
