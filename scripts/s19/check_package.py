"""Whether a package holds every run of its stage, complete and from the commit of this worktree.

  bash scripts/s8/python_env_s8.sh scripts/s19/check_package.py STAGE ARCHIVE

The archive is read in memory; nothing is unpacked. One line for each run of the stage:

  OK         the run is good. A check of drafts that did not pass the trial of its tokens is a note, since this is a result
  PROBLEM    the run itself says that it did not work, with its reason; the package holds what there is of it
  NOT ENDED  the job was stopped during the run
  DAMAGED    the run does not say so, but something is wrong with what was packed: a file is absent, empty or cut, the run is a
             dry run or of another commit, or its exit code does not fit

The last line is PACKAGE OK (exit code 0) or PACKAGE FAILED. Then the exit code is 1 if something is damaged or the archive is
not right as a whole, and 3 if the package is whole and only some of its runs did not work. No rate and no time is printed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s19_common as s19  # noqa: E402

TABLES = (".csv", ".csv.gz")
GOOD, PROBLEM, NOT_ENDED, DAMAGED = "OK", "PROBLEM", "NOT ENDED", "DAMAGED"


def rows_of(name: str, content: bytes) -> int:
    """Lines behind the header, at most 1."""
    with io.BytesIO(content) as raw, (gzip.open(raw) if name.endswith(".gz") else raw) as handle:
        return len(handle.readline() and handle.readline().strip()[:1])


def judged(line: s19.Line, stage: str, content: dict[str, bytes], commit: str | None) -> tuple[str, list[str]]:
    """OK, PROBLEM, NOT ENDED or DAMAGED, and the reasons, or the note of a good run."""
    if b"\nexit=" not in content.get(f"{stage}/runs/{line.tag}.meta", b"\nexit="):
        return NOT_ENDED, []
    try:
        return _judged(line, stage, content, commit)
    except (ValueError, OSError, EOFError, zlib.error) as exc:  # a file that is cut, or no JSON
        return DAMAGED, [f"a file cannot be read: {type(exc).__name__}"]


def _judged(line: s19.Line, stage: str, content: dict[str, bytes], commit: str | None) -> tuple[str, list[str]]:
    base = f"{stage}/runs/{line.tag}"
    damage = [f"{line.tag}{end} is absent" for end in (".log", ".meta") if f"{base}{end}" not in content]
    if damage:
        return DAMAGED, damage
    found = {name.removeprefix(f"{base}/"): text for name, text in content.items() if name.startswith(f"{base}/")}
    absent = [f"{name} is absent" for name in line.files if name not in found]
    code = dict(row.split("=", 1) for row in content[f"{base}.meta"].decode().splitlines() if "=" in row)["exit"]
    lines = found.get("check.txt", b"").decode().splitlines() or [""]
    first = lines[0].removeprefix(s19.DRY_RUN)
    if "meta.json" in found:
        meta = json.loads(found["meta.json"])
        if meta.get("dry_run") is not False:
            damage.append("it is a dry run")
        if commit is None or meta.get("commit") != commit:
            damage.append("it ran with another commit than that of this worktree")
    if lines[0] != first and not damage:
        damage.append("it is a dry run")
    if damage:
        return DAMAGED, damage
    if first == s19.PROBLEM:
        if stage == "s19_context" and line.value("--target") == "32b" and s19.only_most_at_2000(lines):
            if code != "3":
                damage.append(f"exit code {code}")
            damage += absent
            damage += [f"{name} has no row" for name in line.files
                       if name in found and name.endswith(TABLES) and Path(name).name not in s19.MAY_BE_EMPTY and not rows_of(name, found[name])]
            if damage:
                return DAMAGED, damage
            return GOOD, ["64 answers at context 2000 did not fit into memory"]
        return PROBLEM, [reason for reason in lines[1:] if not reason.startswith("NOTE ")][:2] + absent
    if "check.txt" not in found and code != "0":
        return PROBLEM, [f"the script stopped with exit code {code} before it wrote check.txt"]
    wrong = s19.wrong_checks(first)
    if wrong is None:
        damage.append("the first line of check.txt is none that the kit writes")
    elif code != ("3" if wrong else "0"):
        damage.append(f"exit code {code}")
    damage += absent
    damage += [f"{name} has no row" for name in line.files
               if name in found and name.endswith(TABLES) and Path(name).name not in s19.MAY_BE_EMPTY and not rows_of(name, found[name])]
    if damage:
        return DAMAGED, damage
    return GOOD, [f"the check {name} did not pass the trial of its tokens" for name in wrong]


def read(archive: Path) -> tuple[dict[str, bytes], list[str]]:
    """The files of an archive whose sha256 is right."""
    try:
        packed = archive.read_bytes()
        digest = archive.with_name(archive.name + ".sha256").read_text(encoding="utf-8").split()
    except OSError as exc:
        return {}, [f"{exc.filename} cannot be read"]
    if digest != [hashlib.sha256(packed).hexdigest(), archive.name]:
        return {}, ["the sha256 is another one than that of the .sha256 file"]
    try:
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            return {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}, []
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
        return {}, [f"the archive cannot be read: {type(exc).__name__}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=sorted(s19.STAGES))
    ap.add_argument("archive", type=Path)
    args = ap.parse_args(argv)
    content, general = read(args.archive)
    states = set()
    if content:
        lines, head = s19.stage_lines(args.stage), f"{args.stage}/runs/"
        found = {name.removeprefix(head).split("/")[0].removesuffix(".log").removesuffix(".meta") for name in content
                 if name.startswith(head)}
        general += [f"the run {name} is not in the lists of the stage" for name in sorted(found - {line.tag for line in lines})]
        commit = s19.sc.git_commit()
        for line in lines:
            state, reasons = judged(line, args.stage, content, commit)
            states.add(state)
            print(f"{line.tag}: {state}" + (f"{', but ' if state == GOOD else ': '}{'; '.join(reasons)}" if reasons else ""))
    for problem in general:
        print(f"!! {problem}")
    if not general and states == {GOOD}:
        print("PACKAGE OK")
        return 0
    print("PACKAGE FAILED")
    return 1 if general or DAMAGED in states else 3


if __name__ == "__main__":
    sys.exit(main())
