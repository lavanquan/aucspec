"""check_program_tests.py: two test files that skip silently must have run in full, or the check says that they did not."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))

import check_program_tests as check  # noqa: E402

PASS, SKIP, FAIL = "assert True", "pytest.skip('no copy of the studies')", "assert False"


@pytest.fixture(autouse=True)
def _other_counts(request, monkeypatch):
    """The made-up files below have 12 and 19 tests, whatever the real ones have."""
    if request.function is not test_the_counts_are_those_of_the_files:
        monkeypatch.setattr(check, "EXPECTED", {check.AGREEMENT: 12, check.OFF: 19})


def _run(tmp_path, capsys, agreement, off, *options):
    """agreement, off: the bodies of the tests of the two files. None: there is no such file."""
    for name, bodies in ((check.AGREEMENT, agreement), (check.OFF, off)):
        if bodies is not None:
            (tmp_path / name).write_text("import pytest\n" + "".join(f"def test_{k}():\n    {body}\n" for k, body in enumerate(bodies)),
                                         encoding="utf-8")
    code = check.main(["--tests-dir", str(tmp_path), *options])
    return code, capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("options", [[], ["--without-agreement"]])
def test_all_tests_ran(tmp_path, capsys, options):
    code, lines = _run(tmp_path, capsys, [PASS] * 12, [PASS] * 19, *options)
    assert code == 0 and lines[-1] == "PROGRAM TESTS OK (31 tests, none skipped)"


def test_skipped_agreement_tests_never_look_like_a_full_run(tmp_path, capsys):
    code, lines = _run(tmp_path, capsys, [SKIP] * 12, [PASS] * 19)
    assert code == 1 and "0 passed, 12 skipped" in lines[0] and "no copy of the studies" in lines[0] and "FAILED" in lines[-1]
    code, lines = _run(tmp_path, capsys, [SKIP] * 12, [PASS] * 19, "--without-agreement")
    assert code == 0 and "OK" not in lines[-1]
    assert lines[-1] == ("PROGRAM TESTS INCOMPLETE BUT AS EXPECTED; test_agreement_with_the_note.py did not run: "
                         "its 12 tests were skipped, as expected without the studies")


@pytest.mark.parametrize("agreement, off", [
    ([PASS] * 12, [SKIP] * 19),               # the commit to compare with is not in the clone
    ([PASS] * 12, [PASS] * 18 + [SKIP]), ([PASS] * 12, [PASS] * 18), ([PASS] * 12, [PASS] * 20), ([PASS] * 11 + [FAIL], [PASS] * 19),
    ([SKIP] * 11 + [PASS], [PASS] * 19), ([SKIP] * 11, [PASS] * 19), ([SKIP] * 12, [PASS] * 18 + [FAIL]),
    ([PASS] * 12, None), (None, [PASS] * 19), ([PASS] * 12, ["this is no python"]), ([PASS] * 12, [])])
def test_any_other_number_fails(tmp_path, capsys, agreement, off):
    code, lines = _run(tmp_path, capsys, agreement, off, "--without-agreement")
    assert code == 1 and lines[-1] == "PROGRAM TESTS FAILED: 1 of 2 files without the expected number of passed tests"


def test_the_counts_are_those_of_the_files():
    """Once the program has the two files: pytest collects as many tests as the check expects."""
    import subprocess
    files = [check.REPO / "legacy/tests" / name for name in check.EXPECTED]
    if not all(path.is_file() for path in files):
        pytest.skip("the program of this repository does not have the two files")
    for path in files:
        done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider", str(path)],
                              capture_output=True, text=True, cwd=str(check.REPO), check=False)
        assert sum("::" in line for line in done.stdout.splitlines()) == check.EXPECTED[path.name], done.stdout
