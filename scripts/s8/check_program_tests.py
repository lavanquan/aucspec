"""Run the tests of the program that skip silently on an incomplete copy, and require the exact number of passed tests.

  bash scripts/s8/python_env_s8.sh scripts/s8/check_program_tests.py [--without-agreement]

* test_new_options_off.py compares the program, with every new option off, with the commit before them. It skips if that commit is not in
  the clone. A skip is an error here.
* test_agreement_with_the_note.py compares the decisions of the program with those of the simulation studies. It skips where the studies
  are not at hand, as in every clone of this repository alone. That is an error too, unless --without-agreement says that it is expected;
  the last line then says that these tests did not run.

Exit codes: 0 as many tests passed as expected, or --without-agreement and the agreement tests skipped; 1 otherwise. After a change of
the number of tests in one of the two files, change EXPECTED.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AGREEMENT, OFF = "test_agreement_with_the_note.py", "test_new_options_off.py"
EXPECTED = {AGREEMENT: 22, OFF: 32}   # file -> number of its tests


def run_file(path: Path) -> tuple[int, int, int, str]:
    """(passed, skipped, failed or broken, first reason of a skip) of one test file."""
    if not path.is_file():
        return 0, 0, 1, f"there is no file {path.name}"
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        source = REPO / "legacy"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(source / "src"), str(source), *filter(None, [os.environ.get("PYTHONPATH")])])}
        done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", str(path)],
                              cwd=str(REPO), env=env, capture_output=True, text=True, check=False)
        if not report.is_file():
            return 0, 0, 1, (done.stderr or done.stdout).strip().splitlines()[-1] if (done.stderr or done.stdout).strip() else "no report"
        cases = list(ElementTree.parse(report).getroot().iter("testcase"))
    failed = sum(case.find("failure") is not None or case.find("error") is not None for case in cases)
    skips = [case.find("skipped") for case in cases if case.find("skipped") is not None]
    if not failed and done.returncode not in (0, 5):
        failed = 1   # pytest stopped without a failed test
    return len(cases) - failed - len(skips), len(skips), failed, skips[0].get("message", "") if skips else ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--without-agreement", action="store_true", help="the studies are not at hand, so the agreement tests are expected to skip")
    ap.add_argument("--tests-dir", type=Path, default=REPO / "legacy" / "tests")
    args = ap.parse_args(argv)
    not_run, wrong = [], 0
    for name, expected in EXPECTED.items():
        passed, skipped, failed, reason = run_file(args.tests_dir / name)
        print(f"{name}: {passed} passed, {skipped} skipped, {failed} failed; expected {expected} passed" + (f" ({reason})" if reason else ""))
        if name == AGREEMENT and args.without_agreement and (passed, skipped, failed) == (0, expected, 0):
            not_run.append(f"{name} did not run: its {expected} tests were skipped, as expected without the studies")
        elif (passed, skipped, failed) != (expected, 0, 0):
            wrong += 1
    if wrong:
        print(f"PROGRAM TESTS FAILED: {wrong} of {len(EXPECTED)} files without the expected number of passed tests")
        return 1
    print("; ".join(["PROGRAM TESTS INCOMPLETE BUT AS EXPECTED", *not_run]) if not_run else f"PROGRAM TESTS OK ({sum(EXPECTED.values())} tests, none skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
