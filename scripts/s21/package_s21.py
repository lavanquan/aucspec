"""Packs the output of the s21 stages and says what each run gave.

  bash scripts/s21/package_s21.sh [--dry-run]

For each stage with output: one line for each run, with its exit code and the first line of its check.txt. A run that failed,
did not end or is missing is named again before the last two lines. Then results/s21/<stage> goes into
results/s21/packages/<stage>.tar.gz as it is (runs, logs, meta files and job outputs), with a .sha256 file beside it. The archive
is read again and compared with the files on the disk. An archive that is there already is not overwritten.

The line before the last one counts the runs. The last line is PACKAGE OK (exit code 0) if every stage with output was packed and
its archive can be read, whatever its runs gave, or PACKAGE FAILED (exit code 3).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s21_common as s21  # noqa: E402

CHUNK = 1 << 20


def sha256(handle) -> str:  # noqa: ANN001 - any binary file
    digest = hashlib.sha256()
    while part := handle.read(CHUNK):
        digest.update(part)
    return digest.hexdigest()


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256(handle)


def without_owner(member: tarfile.TarInfo) -> tarfile.TarInfo:
    """The names of the user and of the group stay out of the archive."""
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    return member


def difference(archive: Path, folder: Path) -> str | None:
    """What of the folder the archive does not hold as it is on the disk."""
    on_disk = {str(path.relative_to(folder.parent)): path for path in folder.rglob("*") if path.is_file()}
    packed = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.isfile():
                packed[member.name] = sha256(tar.extractfile(member))
    for name in sorted(on_disk.keys() | packed.keys()):
        if name not in packed or name not in on_disk or packed[name] != sha256_of(on_disk[name]):
            return f"{name} in the archive is not the file on the disk; does a job still run?"
    return None


def pack(folder: Path, packages: Path) -> str | None:
    """Writes the archive and its sha256. Returns the problem, if there is one."""
    archive = packages / f"{folder.name}.tar.gz"
    digest = archive.with_name(f"{archive.name}.sha256")
    for path in (archive, digest):
        if path.exists():
            return f"{path.name} is there already and is not overwritten"
    partial = archive.with_name(f"{archive.name}.partial")
    try:
        packages.mkdir(parents=True, exist_ok=True)
        with tarfile.open(partial, "w:gz") as tar:
            tar.add(folder, arcname=folder.name, filter=without_owner)
        if problem := difference(partial, folder):
            return problem
        partial.rename(archive)
        digest.write_text(f"{sha256_of(archive)}  {archive.name}\n", encoding="utf-8")
    except (OSError, EOFError, tarfile.TarError) as exc:
        return f"the archive could not be written and read: {type(exc).__name__}: {exc}"
    finally:
        partial.unlink(missing_ok=True)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    base = s21.REPO_ROOT / (s21.DRY_RESULTS_DIR if args.dry_run else s21.RESULTS_DIR)
    count: Counter = Counter()
    not_good, problems, written = [], [], []
    for stage in s21.STAGES:
        folder = base / stage
        tags = [line.tag for line in s21.stage_lines(stage)]
        for tag in tags:
            state, said = s21.state_of(folder / "runs" / tag, args.dry_run)
            count[state] += 1
            if state != s21.MISSING:
                print(f"{stage} {tag}: {said}")
            if state != s21.GOOD:
                not_good.append(f"!! {stage} {tag}: {state}")
        unknown = {path.name.removesuffix(".log").removesuffix(".meta") for path in (folder / "runs").glob("*")} - set(tags)
        not_good += [f"!! {stage} {name}: this run is in no list; it is packed too" for name in sorted(unknown)]
        if not any(path.is_file() for path in folder.rglob("*")):
            print(f"{stage}: no output, so no package")
        elif problem := pack(folder, base / "packages"):
            problems.append(f"!! {stage} is not packed: {problem}")
        else:
            written.append(f"{base.relative_to(s21.REPO_ROOT)}/packages/{stage}.tar.gz")
    if not written and not problems:
        problems.append(f"!! there is no output in {base.relative_to(s21.REPO_ROOT)}")
    for text in (*not_good, *problems, *written):
        print(text)
    print("runs: " + ", ".join(f"{count[state]} {state}" for state in (s21.GOOD, s21.FAILED, s21.NOT_ENDED, s21.MISSING)))
    print("PACKAGE FAILED" if problems else "PACKAGE OK")
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
