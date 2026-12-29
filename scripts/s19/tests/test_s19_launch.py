"""Tests of the lists, the launcher, the submit, package and preflight scripts. bash with stand-ins, no GPU.

Each condition that is tested is also taken out of the script once (edit), and the check of the test must then fail."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import check_package as cp  # noqa: E402
import s19_common as s19  # noqa: E402

FORBIDDEN = ("floor", "goodput", "tokens/s", "step_ms", " ms")
SCRIPTS = ("run_slots.sh", "submit_s19.sh", "package_s19.sh", "check_package.py", "s19_common.py")


def kit_module(name: str) -> types.ModuleType:
    """By its path, since the folder of the s18 kit has a preflight.py too and other tests put it first."""
    spec = importlib.util.spec_from_file_location(f"s19_{name}", KIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rejects(check, *arguments) -> None:
    with pytest.raises(AssertionError) as caught:
        check(*arguments)
    print(f"must fail, and failed: {' '.join(str(caught.value).split())[:200]}")


def altered(name: str, *changes) -> types.ModuleType:
    source = (KIT / f"{name}.py").read_text(encoding="utf-8")
    for old, new in changes:
        assert source.count(old) == 1, f"{source.count(old)} places for {old!r}"
        source = source.replace(old, new)
    module = types.ModuleType(f"{name}_altered")
    module.__file__ = str(KIT / f"{name}.py")
    sys.modules[module.__name__] = module  # dataclasses look their module up
    exec(compile(source, f"{name}_altered.py", "exec"), module.__dict__)
    return module


# ---- lists and stages ----

def test_lists():
    check = s19.job_lists()["check.txt"]
    assert [(line.slot, line.devices, line.tag, line.arguments) for line in check] == [
        (0, "0", "check_7b_today", "--target 7b --check today --contexts 300"),
        (1, "1", "check_7b_open", "--target 7b --check open --contexts 300"),
        (2, "2", "draft", "--contexts 300,2000"),
        (3, "3", "check_14b_open", "--target 14b --check open --contexts 300")]
    assert [line.arguments for line in s19.stage_lines("s19_check7")] == ["--target 7b --check today --contexts 300"]
    assert s19.STAGES["s19_check7"].gpus == 1 and s19.STAGES["s19_check7"].lists == ("check7.txt",)
    assert [line.arguments for line in s19.stage_lines("s19_check14")] == ["--target 14b --check today --contexts 300"]
    assert "matches.csv.gz" not in check[1].files
    assert "matches.csv.gz" in s19.Line(0, "0", s19.CHECK_SCRIPT, "--target 7b --check open --contexts 300,2000").files


def check_files(module):
    """What each script writes; the tests of the two scripts compare the same lists with a run."""
    both = {"timing.csv.gz", "inputs.csv", "gc.csv", "meta.json", "check.txt"}
    files = {line.tag: set(line.files) for line in module.stage_lines("s19_check") + module.stage_lines("s19_check7") + module.stage_lines("s19_check14")}
    trial = both | {"tokens.csv.gz", "differences.csv.gz", "places.csv"}
    assert files == {**dict.fromkeys(("check_7b_today", "check_7b_open", "check_14b_open", "check_14b_today"), trial), "draft": both | {"same.csv.gz"}}
    assert module.MAY_BE_EMPTY == ("differences.csv.gz", "gc.csv")


def test_files_of_each_run():
    check_files(s19)
    rejects(check_files, altered("s19_common", ('"places.csv", "inputs.csv", "gc.csv"', '"inputs.csv", "gc.csv"')))
    rejects(check_files, altered("s19_common", ('("differences.csv.gz", "gc.csv")', '("differences.csv.gz", "gc.csv", "tokens.csv.gz", "inputs.csv")')))


def test_list_files_equal_the_function(tmp_path):
    assert s19.lists_problems() == []
    shutil.copytree(s19.LISTS_DIR, tmp_path / "lists")
    changed = tmp_path / "lists" / "check.txt"
    changed.write_text(changed.read_text().replace("300,2000", "300", 1))
    (tmp_path / "lists" / "more.txt").write_text("")
    (tmp_path / "lists" / "check14.txt").unlink()
    assert len(s19.lists_problems(tmp_path / "lists")) == 3


def test_first_line_of_a_run(tmp_path):
    def first(*arguments):
        s19.write_check(tmp_path, *arguments)
        return (tmp_path / "check.txt").read_text().splitlines()
    assert first([], ["n"], False) == ["OK", "NOTE n"] and first([], [], True) == ["DRY RUN OK"]
    assert first([], [], False, {"today": ["r"], "a": ["q", "p"]}) == ["PROBLEM CHECK a, today", "q", "p", "r"]
    assert first(["x"], [], False, {"a": ["q"]}) == ["PROBLEM", "x", "q"]
    assert [s19.wrong_checks(line) for line in ("OK", "PROBLEM CHECK a, today", "PROBLEM CHECK draft", "PROBLEM", "PROBLEM CHECK ", "", "DRY RUN OK")] == [
        [], ["a", "today"], ["draft"], None, None, None, None]


def needed(module, tmp_path, open_7b, accepted):
    """Problems of a made-up later stage that needs s19_check."""
    results = tmp_path / "results"
    shutil.rmtree(results, ignore_errors=True)
    for tag, first in {"check_7b_today": "OK", "check_7b_open": open_7b, "draft": "OK", "check_14b_open": "OK"}.items():
        if first is not None:
            (results / "s19_check/runs" / tag).mkdir(parents=True)
            (results / "s19_check/runs" / tag / "check.txt").write_text(f"{first}\nmore\n")
    (tmp_path / "accepted_check.txt").write_text(accepted)
    module.STAGES["later"] = module.Stage((), 1, "", ("s19_check",))
    try:
        return len(module.needed_problems("later", results, tmp_path / "accepted_check.txt"))
    finally:
        del module.STAGES["later"]


def test_form_of_the_accepted_checks(tmp_path):
    """Columns separated by tabs, with a head line."""
    def check(module):
        path = tmp_path / "accepted_check.txt"
        path.write_text("target\tcheck\tnone\tdraft\n7b\topen\tsame_engine\topen_answers\n14b\ta\town_process\topen_answers\n")
        assert module.accepted_checks(path) == {"7b": "open", "14b": "a"}
        path.unlink()
        assert module.accepted_checks(path) == {}
    check(s19)
    rejects(check, altered("s19_common", ("if len(words) > 1 and words[0] in sc.TARGETS}", "if len(words) > 1}")))


def check_needed(module, tmp_path):
    assert needed(module, tmp_path, "OK", "7b open yes\n14b open yes\n") == 0
    assert needed(module, tmp_path, "PROBLEM", "7b a\n") == 1
    assert needed(module, tmp_path, None, "7b a\n") == 1
    assert needed(module, tmp_path, "PROBLEM CHECK open", "7b a\n14b open\n") == 0  # the wrong check is not used for this target
    assert needed(module, tmp_path, "PROBLEM CHECK open", "7b open\n14b open\n") == 1
    head = "target\tcheck\tnone\tdraft\n"
    assert needed(module, tmp_path, "PROBLEM CHECK open", f"{head}7b\topen\tsame_engine\topen_answers\n") == 1
    assert needed(module, tmp_path, "PROBLEM CHECK open", f"{head}7b\ta\tsame_engine\topen_answers\n") == 0


def test_a_later_stage_needs_good_runs_and_a_check_that_is_not_wrong(tmp_path):
    check_needed(s19, tmp_path)
    rejects(check_needed, altered("s19_common", ("                if wrong is None:", "                if wrong is None and False:"),
                                  ("in wrong:\n", "in (wrong or []):\n")), tmp_path)
    rejects(check_needed, altered("s19_common", ("in wrong:\n", "in []:\n")), tmp_path)


# ---- a repository with stand-ins ----

ENVIRONMENT = r"""#!/bin/bash
# stand-in of scripts/s8/python_env_s8.sh: notes the call; the outcome is chosen by the file FAKE in the repository
echo "$ROCR_VISIBLE_DEVICES|$VLLM_USE_V1|$VLLM_ENABLE_V1_MULTIPROCESSING|$*" >> "$AUCSPEC_REPO/results/calls.txt"
case "$1" in
  *preflight.py) echo "PREFLIGHT ${PREFLIGHT:-OK}"; [ "${PREFLIGHT:-OK}" = OK ]; exit ;;
  *check_package.py) exec python3 "$@" ;;
esac
out=${@: -1}
rc=0; line=OK
while read -r word code; do case "$*" in *"$word"*) rc=$code ;; esac; done < "$AUCSPEC_REPO/results/FAKE"
[ "$rc" = 3 ] && line=PROBLEM
[ "$rc" = silent ] && exit 0
case "$*" in *--dry-run*) line="DRY RUN $line" ;; esac
cp "$out.meta" "$out/meta_during_the_run" 2>/dev/null
echo "$line" > "$out/check.txt"
exit $rc
"""
TIMEOUT = """#!/bin/bash
echo "timeout $1" >> "$AUCSPEC_REPO/results/limits.txt"; shift; exec "$@"
"""
SBATCH = """#!/bin/bash
echo "$*" >> "$AUCSPEC_REPO/results/sbatch.txt"; echo 4711
"""


class Repo:
    def __init__(self, folder: Path, edit: tuple[str, str, str] | None = None) -> None:
        self.folder = folder
        for name in ("scripts/s19", "scripts/s8", "scripts/s18", "results", "bin"):
            (folder / name).mkdir(parents=True)
        for name in SCRIPTS:
            text = (KIT / name).read_text()
            if edit and edit[0] == name:
                assert text.count(edit[1]) == 1, edit
                text = text.replace(edit[1], edit[2])
            (folder / "scripts/s19" / name).write_text(text)
        shutil.copy(KIT.parent / "s18/s18_common.py", folder / "scripts/s18")
        shutil.copy(KIT.parent / "s8/s8_common.py", folder / "scripts/s8")
        shutil.copytree(s19.LISTS_DIR, folder / "scripts/s19/lists")
        (folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT)
        for name, text in (("timeout", TIMEOUT), ("sbatch", SBATCH), ("python3", f'#!/bin/bash\nexec {sys.executable} -B "$@"\n')):
            (folder / "bin" / name).write_text(text)
            (folder / "bin" / name).chmod(0o755)
        self.git("init", "-q")
        self.git("add", "scripts", "bin")
        self.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "start")
        self.commit = self.git("rev-parse", "HEAD").strip()
        self.outcomes("")

    def git(self, *words):
        return subprocess.run(["git", *words], cwd=self.folder, check=True, capture_output=True, text=True).stdout

    def outcomes(self, text: str) -> None:
        (self.folder / "results/FAKE").write_text(text)

    def bash(self, *words, **env):
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "VLLM", "AUCSPEC"))}
        return subprocess.run(["bash", *words], cwd=self.folder, capture_output=True, text=True, env={
            **inherited, "PATH": f"{self.folder / 'bin'}:{os.environ['PATH']}", "AUCSPEC_REPO": str(self.folder),
            "COPYFILE_DISABLE": "1", **env})

    def launch(self, name: str = "check.txt", stage: str = "s19_check") -> dict[str, str]:
        done = self.bash("scripts/s19/run_slots.sh", f"results/s19/{stage}", f"scripts/s19/lists/{name}")
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert lines[-1] == "=== S19_SLOTS_DONE ==="
        self.output = done.stdout + done.stderr
        return dict(line.split(" exit=") for line in lines[1:-1])

    def text(self, name: str) -> str:
        path = self.folder / "results" / name
        return path.read_text() if path.exists() else ""


# ---- launcher ----

def test_launcher(tmp_path):
    repo = Repo(tmp_path / "repo")
    codes = repo.launch()
    assert codes == {line.tag: "0" for line in s19.stage_lines("s19_check")}
    calls = [line.split("|") for line in repo.text("calls.txt").splitlines()]
    for line in s19.stage_lines("s19_check"):
        want = [line.devices, "1", "0", f"{line.script} {line.arguments} --out-dir results/s19/s19_check/runs/{line.tag}"]
        assert want in calls, want
    meta = dict(row.split("=", 1) for row in repo.text("s19/s19_check/runs/check_7b_open.meta").splitlines())
    assert list(meta) == ["tag", "job", "slot", "devices", "node", "start", "end", "exit"]
    assert (meta["slot"], meta["devices"], meta["exit"]) == ("1", "1", "0")
    assert repo.text("limits.txt").splitlines() == ["timeout 2820"] * 4  # 47 minutes, in a job of 50
    assert not [word for word in FORBIDDEN if word in repo.output]
    assert repo.launch("check7.txt", "s19_check7") == {"check_7b_today": "0"}
    assert repo.launch("check14.txt", "s19_check14") == {"check_14b_today": "0"}


WAIT_FOR_THE_OTHERS = """
touch "$out.began"
for _ in $(seq 200); do [ "$(ls "$(dirname "$out")" | grep -c began)" -ge 4 ] && break; sleep 0.05; done
[ "$(ls "$(dirname "$out")" | grep -c began)" -ge 4 ] || exit 9
"""


def check_side_by_side(folder, edit=None) -> None:
    """Each run waits until all four have begun."""
    repo = Repo(folder, edit)
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT.replace("out=${@: -1}\n", "out=${@: -1}\n" + WAIT_FOR_THE_OTHERS))
    assert set(repo.launch().values()) == {"0"}


def test_the_slots_run_side_by_side(tmp_path):
    check_side_by_side(tmp_path / "a")
    rejects(check_side_by_side, tmp_path / "b", ("run_slots.sh", 'do run_slot "$slot" & done', 'do run_slot "$slot"; done'))


def check_one_slot(folder, edit=None) -> None:
    """Two lines in one slot run one after the other, the second one also if the first failed."""
    repo = Repo(folder, edit)
    lines = [s19.Line(0, "0", s19.CHECK_SCRIPT, f"--target {t} --check open --contexts 300") for t in ("7b", "14b")]
    (repo.folder / "scripts/s19/lists/check.txt").write_text(s19.list_text(lines))
    repo.outcomes("7b 124\n")
    codes = repo.launch()
    assert list(codes.items()) == [("check_7b_open", "124"), ("check_14b_open", "0")]


def test_a_line_that_fails_does_not_end_its_slot(tmp_path):
    check_one_slot(tmp_path / "a")
    rejects(check_one_slot, tmp_path / "b", ("run_slots.sh", '    echo "$tag exit=$rc"\n', '    echo "$tag exit=$rc"; [ "$rc" -eq 0 ] || break\n'))


def check_errors(folder, edit=None) -> None:
    repo = Repo(folder, edit)
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT.replace("rc=0; line=OK\n", "rc=0; line=OK; echo said; echo the reason >&2\n"))
    repo.launch()
    assert repo.text("s19/s19_check/runs/draft.log") == "said\nthe reason\n" and "the reason" not in repo.output


def test_errors_stand_in_the_log(tmp_path):
    check_errors(tmp_path / "a")
    rejects(check_errors, tmp_path / "b", ("run_slots.sh", '> "$out.log" 2>&1 <', '> "$out.log" <'))


def check_folder_of_a_job(folder, edit=None) -> None:
    """In a job the folder of the submission counts, also if a login file names another worktree."""
    submitted_from, other = Repo(folder / "one", edit), Repo(folder / "two", edit)
    done = other.bash("scripts/s19/run_slots.sh", "results/s19/s19_check14", "scripts/s19/lists/check14.txt",
                      SLURM_SUBMIT_DIR=str(submitted_from.folder), AUCSPEC_REPO=str(other.folder), SLURM_JOB_ID="7")
    assert done.returncode == 0
    assert submitted_from.text("s19/s19_check14/runs/check_14b_today.meta") and not (other.folder / "results/s19").exists()


def test_a_job_uses_the_folder_it_was_submitted_from(tmp_path):
    check_folder_of_a_job(tmp_path / "a")
    rejects(check_folder_of_a_job, tmp_path / "b", ("run_slots.sh", '"${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"', '"${AUCSPEC_REPO:-$SLURM_SUBMIT_DIR}"'))


def check_start(folder, edit=None) -> None:
    """A job that is stopped leaves the start of its run, and no end."""
    repo = Repo(folder, edit)
    repo.launch("check14.txt", "s19_check14")
    during = dict(row.split("=", 1) for row in repo.text("s19/s19_check14/runs/check_14b_today/meta_during_the_run").splitlines())
    after = dict(row.split("=", 1) for row in repo.text("s19/s19_check14/runs/check_14b_today.meta").splitlines())
    assert list(during) == ["tag", "job", "slot", "devices", "node", "start"]
    assert during["start"].isdigit() and during.items() <= after.items() and after["exit"] == "0"


def test_the_start_is_written_before_the_run(tmp_path):
    check_start(tmp_path / "a")
    rejects(check_start, tmp_path / "b", ("run_slots.sh", '"$start" > "$out.meta"', '"$start" > /dev/null'))


def check_existing(folder, edit=None) -> None:
    repo = Repo(folder, edit)
    kept = repo.folder / "results/s19/s19_check/runs/draft"
    kept.mkdir(parents=True)
    (kept / "check.txt").write_text("from an earlier job\n")
    codes = repo.launch()
    assert codes["draft"] == "97" and sorted(codes.values()) == ["0"] * 3 + ["97"]
    assert (kept / "check.txt").read_text() == "from an earlier job\n" and not kept.with_name("draft.meta").exists()


def test_an_existing_folder_is_not_touched(tmp_path):
    check_existing(tmp_path / "a")
    rejects(check_existing, tmp_path / "b", ("run_slots.sh", 'if [ -e "$out" ] || [ -e "$out.log" ]; then echo "$tag exit=97"; continue; fi\n'
                                             '    mkdir "$out"', 'mkdir -p "$out"'))


def check_codes(folder, edit=None) -> None:
    repo = Repo(folder, edit)
    repo.outcomes("7b_--check_today 3\n")
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT.replace("do case", 'do word=${word//_/ }; case'))
    repo.outcomes("7b_--check_today 3\ndraft_timing silent\n14b 124\n".replace("draft_timing", "300,2000"))
    assert repo.launch() == {"check_7b_today": "3", "check_7b_open": "0", "draft": "3", "check_14b_open": "124"}


def test_a_run_without_ok_is_no_success(tmp_path):
    check_codes(tmp_path / "a")
    rejects(check_codes, tmp_path / "b", ("run_slots.sh", '!= "$GOOD" ] && rc=3', '!= "$GOOD" ] && true'))


def test_a_line_that_cannot_be_read(tmp_path):
    repo = Repo(tmp_path / "repo")
    (repo.folder / "scripts/s19/lists/check14.txt").write_text("0\t0\tscripts/s19/check_timing.py\t--target 14b\n")
    assert repo.launch("check14.txt", "s19_check14") == {"line_without_tag": "99"}


def dry(repo, stage="s19_check", name="check.txt"):
    done = repo.bash("scripts/s19/run_slots.sh", "--dry-run", stage, f"scripts/s19/lists/{name}")
    return done.returncode, (done.stdout.splitlines() or [""])[-1]


def test_dry_run_of_a_stage(tmp_path):
    repo = Repo(tmp_path / "repo")
    for _ in range(2):  # the second one replaces the first
        assert dry(repo) == (0, "DRY RUN OK")
    assert all(" --dry-run --out-dir results/s19/dry/s19_check/runs/" in line for line in repo.text("calls.txt").splitlines())
    assert not (repo.folder / "results/s19/s19_check").exists()
    repo.outcomes("14b 3\n")
    assert dry(repo) == (1, "DRY RUN FAILED")
    assert dry(repo, "s19_check7", "check7.txt") == (0, "DRY RUN OK")
    assert dry(repo, "../s18")[0] == 2 and dry(repo, "s19_check", "none.txt")[0] == 2


@pytest.mark.parametrize("words", [(), ("results/x",), ("/abs", "scripts/s19/lists/check.txt"), ("a/../b", "scripts/s19/lists/check.txt"),
                                   ("results/x", "none.txt")])
def test_the_launcher_refuses_wrong_words(tmp_path, words):
    repo = Repo(tmp_path / "repo")
    assert repo.bash("scripts/s19/run_slots.sh", *words).returncode == 2 and not repo.text("calls.txt")


# ---- submit ----

def submitted(repo: Repo, *words, **env):
    done = repo.bash("scripts/s19/submit_s19.sh", *words, **env)
    return done.returncode, repo.text("sbatch.txt").splitlines(), done.stderr


@pytest.mark.parametrize("stage", list(s19.STAGES))
def test_submit(tmp_path, stage):
    repo, wanted = Repo(tmp_path / "repo"), s19.STAGES[stage]
    expected_jobs = [
        ["--parsable", "--partition=gpu", "--account=pawsey1257-gpu", f"--gres=gpu:{wanted.gpus_of(j)}", "--dependency=singleton",
         f"--time={wanted.time_of(j)}", f"--job-name={stage}_{j}", f"--output=results/s19/{stage}/jobs/{stage}_{j}_%j.out",
         "scripts/s19/run_slots.sh", f"results/s19/{stage}", f"scripts/s19/lists/{wanted.lists[j - 1]}"]
        for j in range(1, len(wanted.lists) + 1)
    ]
    done = repo.bash("scripts/s19/submit_s19.sh", "--dry-run", stage)
    assert [line.split() for line in done.stdout.splitlines()] == [["sbatch", *w] for w in expected_jobs]
    assert not repo.text("sbatch.txt") and not repo.text("calls.txt")
    code, jobs, err = submitted(repo, stage)
    assert code == 0 and [job.split() for job in jobs] == expected_jobs, err
    code, jobs, _ = submitted(repo, stage, "1", "again")
    assert (code, len(jobs)) == (0, len(expected_jobs) + 1) and repo.text("calls.txt").splitlines()[-1].endswith(f"preflight.py --stage {stage} --job 1 --again")


def check_output_folder(folder, edit=None) -> None:
    """Slurm does not make the folder of the job output."""
    repo = Repo(folder, edit)
    assert submitted(repo, "s19_check")[0] == 0 and (repo.folder / "results/s19/s19_check/jobs").is_dir()


def test_submit_makes_the_folder_of_the_job_output(tmp_path):
    check_output_folder(tmp_path / "a")
    rejects(check_output_folder, tmp_path / "b", ("submit_s19.sh", '  mkdir -p "$O/jobs" || exit 1\n', ""))


@pytest.mark.parametrize("name,edit", [
    ("tree", ("submit_s19.sh", 'if [ -n "$CHANGED" ]; then', "if false; then")),
    ("new file", ("submit_s19.sh", 'if [ -n "$CHANGED" ]; then', "if false; then")),
    ("preflight", ("submit_s19.sh", 'echo "!! preflight failed; nothing submitted" >&2; exit 1;', "true;"))])
def test_submit_refuses(tmp_path, name, edit):
    def check(folder, edit=None):
        repo, env = Repo(folder, edit), {}
        if name == "tree":
            (repo.folder / "scripts/s19/run_slots.sh").open("a").write("# changed\n")
        if name == "new file":
            (repo.folder / "scripts/new.py").write_text("")
        if name == "preflight":
            env = {"PREFLIGHT": "FAILED"}
        code, jobs, err = submitted(repo, "s19_check", **env)
        assert (code, jobs) == (1, [])
        assert "nothing submitted" in err
    check(tmp_path / "a")
    rejects(check, tmp_path / "b", edit)


@pytest.mark.parametrize("words", [(), ("other",), ("s18_first",), ("s19_check", "2"), ("s19_check", "1", "x"), ("s19_check", "1", "again", "x")])
def test_submit_refuses_wrong_words(tmp_path, words):
    code, jobs, _ = submitted(Repo(tmp_path / "repo"), *words)
    assert (code, jobs) == (2, [])


def test_scripts_refuse_another_worktree(tmp_path):
    repo = Repo(tmp_path / "repo")
    (tmp_path / "other").mkdir()
    code, jobs, err = submitted(repo, "s19_check", AUCSPEC_REPO=str(tmp_path / "other"))
    assert (code, jobs) == (2, []) and "export AUCSPEC_REPO=" in err


# ---- package ----

def finished(repo: Repo, stage: str = "s19_check", **meta) -> Path:
    """The output of a stage whose runs are good."""
    runs = repo.folder / "results/s19" / stage / "runs"
    for line in s19.stage_lines(stage):
        folder = runs / line.tag
        folder.mkdir(parents=True)
        for name in line.files:
            table = "a,b\n" if Path(name).name in s19.MAY_BE_EMPTY else "a,b\n1,2\n"
            content = {"meta.json": json.dumps({"commit": repo.commit, "dry_run": False, **meta}), "check.txt": "OK\nNOTE 3.14 ms\n"}.get(Path(name).name, table)
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            opened = gzip.open if name.endswith(".gz") else open
            with opened(folder / name, "wt") as handle:
                handle.write(content)
        runs.joinpath(f"{line.tag}.log").write_text("log\n")
        runs.joinpath(f"{line.tag}.meta").write_text(f"tag={line.tag}\nstart=1\nend=2\nexit=0\n")
    (runs.parent / "jobs").mkdir()
    (runs.parent / "jobs" / f"{stage}_1_7.out").write_text("=== S19_SLOTS_DONE ===\n")
    return runs


def package(repo: Repo, *words):
    done = repo.bash("scripts/s19/package_s19.sh", *words, "s19_check")
    return done.returncode, done.stdout.splitlines()


def test_a_good_package(tmp_path):
    repo = Repo(tmp_path / "repo")
    finished(repo)
    good = ["results/s19/packages/s19_s19_check.tar.gz", "check_7b_today: OK", "check_7b_open: OK", "draft: OK", "check_14b_open: OK", "PACKAGE OK"]
    assert package(repo) == (0, good)
    archive = repo.folder / "results/s19/packages/s19_s19_check.tar.gz"
    digest, name = archive.with_name(archive.name + ".sha256").read_text().split()
    assert (digest, name) == (hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)
    assert package(repo, "--check") == (0, good)
    before = archive.read_bytes()
    assert package(repo)[0] == 1 and archive.read_bytes() == before  # not overwritten


def check_archive(folder, edit=None) -> None:
    """The archive holds the outputs of the jobs, and no name of a user or group."""
    repo = Repo(folder, edit)
    finished(repo)
    package(repo)
    with tarfile.open(repo.folder / "results/s19/packages/s19_s19_check.tar.gz") as tar:
        assert "s19_check/jobs/s19_check_1_7.out" in tar.getnames()
        assert {(member.uid, member.gid, member.uname, member.gname) for member in tar} == {(0, 0, "", "")}


def test_what_is_in_the_archive(tmp_path):
    check_archive(tmp_path / "a")
    rejects(check_archive, tmp_path / "b", ("package_s19.sh", '-czf "packages/$NAME.partial" "$STAGE"', '-czf "packages/$NAME.partial" "$STAGE/runs"'))
    rejects(check_archive, tmp_path / "c", ("package_s19.sh", "tar $OWNER -czf", "tar -czf"))


def test_gnu_tar_gets_its_own_words(tmp_path):
    repo = Repo(tmp_path / "repo")
    finished(repo)
    (repo.folder / "bin/tar").write_text('#!/bin/bash\n[ "$1" = --version ] && { echo "tar (GNU tar) 1.34"; exit; }\n'
                                         'echo "$*" >> "$AUCSPEC_REPO/results/tar.txt"\nexit 1\n')
    (repo.folder / "bin/tar").chmod(0o755)
    assert package(repo)[0] == 1
    assert repo.text("tar.txt").split()[:4] == ["--owner=0", "--group=0", "--numeric-owner", "-czf"]


def change_byte(repo: Repo, runs: Path) -> None:
    package(repo)
    archive = repo.folder / "results/s19/packages/s19_s19_check.tar.gz"
    content = bytearray(archive.read_bytes())
    content[len(content) // 2] ^= 1
    archive.write_bytes(content)


def rewrite(name: str, content: str):
    def change(repo: Repo, runs: Path) -> None:
        with (gzip.open if name.endswith(".gz") else open)(runs / name, "wt") as handle:
            handle.write(content)
    return change


def write_meta(code: str):
    return rewrite("draft.meta", f"tag=draft\nstart=1\nend=2\nexit={code}\n")


def several(*changes):
    def change(repo: Repo, runs: Path) -> None:
        for one in changes:
            one(repo, runs)
    return change


ABSENT = ("check_package.py", "absent = [f\"{name} is absent\" for name in line.files if name not in found]", "absent = []")
EMPTY = ("check_package.py", "and not rows_of(name, found[name])]", "and False]")
CODE = ("check_package.py", 'elif code != ("3" if wrong else "0"):', "elif False:")
# change, words, exit code of the package check (1: the package is damaged, 3: only a run did not work), and what must fail
BAD = {
    "no table": (lambda repo, runs: (runs / "draft/same.csv.gz").unlink(), "draft: DAMAGED: same.csv.gz is absent", 1, ABSENT),
    "no folder": (lambda repo, runs: shutil.rmtree(runs / "draft"),
                  "draft: DAMAGED: the first line of check.txt is none that the kit writes; timing.csv.gz is absent", 1,
                  ("check_package.py", "    if wrong is None:\n", "    if False:\n")),
    "no log": (lambda repo, runs: (runs / "draft.log").unlink(), "draft: DAMAGED: draft.log is absent", 1,
               ("check_package.py", 'for end in (".log", ".meta")', 'for end in (".meta",)')),
    "no meta file": (lambda repo, runs: (runs / "draft.meta").unlink(), "draft: DAMAGED: draft.meta is absent", 1,
                     ("check_package.py", '.meta", b"\\nexit=")', '.meta", b"")')),
    "not ended": (rewrite("draft.meta", "tag=draft\nstart=1\n"), "draft: NOT ENDED", 3,
                  ("check_package.py", 'if b"\\nexit=" not in', 'if b"\\nstart=" not in')),
    "other commit": (rewrite("draft/meta.json", '{"commit": "0", "dry_run": false}'), "draft: DAMAGED: it ran with another commit", 1,
                     ("check_package.py", 'if commit is None or meta.get("commit") != commit:', "if commit is None:")),
    "dry run in meta.json only": (rewrite("draft/meta.json", '{"commit": "COMMIT", "dry_run": true}'), "draft: DAMAGED: it is a dry run", 1,
                                  ("check_package.py", 'if meta.get("dry_run") is not False:', "if False:")),
    "no dry_run in meta.json": (rewrite("draft/meta.json", '{"commit": "COMMIT"}'), "draft: DAMAGED: it is a dry run", 1,
                                ("check_package.py", 'if meta.get("dry_run") is not False:', 'if meta.get("dry_run"):')),
    "dry run in check.txt only": (rewrite("draft/check.txt", "DRY RUN OK\n"), "draft: DAMAGED: it is a dry run", 1,
                                  ("check_package.py", "if lines[0] != first and not damage:", "if False:")),
    "PROBLEM": (several(rewrite("draft/check.txt", "PROBLEM\nstopped at context 300\n"), write_meta("124")),
                "draft: PROBLEM: stopped at context 300\n", 3, ("check_package.py", "    if first == s19.PROBLEM:\n", "    if False:\n")),
    "did not load": (several(lambda repo, runs: [path.unlink() for path in (runs / "draft").iterdir()],
                             rewrite("draft/check.txt", "PROBLEM\ndid not load\nRuntimeError: HIP out of memory\n"), write_meta("3")),
                     "draft: PROBLEM: did not load; RuntimeError: HIP out of memory; timing.csv.gz is absent", 3,
                     ("check_package.py", 'if not reason.startswith("NOTE ")][:2] + absent', 'if False] + absent')),
    "PROBLEM of another commit": (several(rewrite("draft/check.txt", "PROBLEM\nx\n"), rewrite("draft/meta.json", '{"commit": "0", "dry_run": false}')),
                                  "draft: DAMAGED: it ran with another commit", 1,
                                  ("check_package.py", "    if damage:\n        return DAMAGED, damage\n    if first ==", "    if first ==")),
    "did not start": (several(lambda repo, runs: [path.unlink() for path in (runs / "draft").iterdir()], write_meta("2")),
                      "draft: PROBLEM: the script stopped with exit code 2 before it wrote check.txt", 3,
                      ("check_package.py", 'if "check.txt" not in found and code != "0":', "if False:")),
    "exit code": (write_meta("124"), "draft: DAMAGED: exit code 124", 1, CODE),
    "exit code of a wrong check": (several(rewrite("draft/check.txt", "PROBLEM CHECK draft\nr\n"), write_meta("124")), "draft: DAMAGED: exit code 124", 1, CODE),
    "changed byte": (change_byte, "the sha256 is another one", 1, ("check_package.py", "if digest != [hashlib", "if False and digest != [hashlib")),
    "another run": (rewrite("more.log", "x"), "the run more is not in the lists", 1,
                    ("check_package.py", "for name in sorted(found - {line.tag for line in lines})", "for name in ()")),
    **{f"empty {name}": (rewrite(f"check_7b_open/{name}", "a,b\n"), f"check_7b_open: DAMAGED: {name} has no row", 1, EMPTY)
       for name in ("timing.csv.gz", "tokens.csv.gz", "places.csv", "inputs.csv")},
    "empty same.csv.gz": (rewrite("draft/same.csv.gz", "a,b\n"), "draft: DAMAGED: same.csv.gz has no row", 1, EMPTY),
    "cut table": (lambda repo, runs: (runs / "draft/timing.csv.gz").write_bytes((runs / "draft/timing.csv.gz").read_bytes()[:12]),
                  "draft: DAMAGED: a file cannot be read", 1, EMPTY),
}


def check_bad(folder, name, edit=None):
    repo = Repo(folder, edit)
    runs = finished(repo)
    change, words, wanted, _ = BAD[name]
    change(repo, runs)
    meta = runs / "draft/meta.json"
    if meta.exists():
        meta.write_text(meta.read_text().replace("COMMIT", repo.commit))
    code, lines = package(repo, *(["--check"] if name == "changed byte" else []))
    assert code == wanted and lines[-1] == "PACKAGE FAILED", lines
    assert words in "\n".join(lines) + "\n", lines
    assert not [word for word in FORBIDDEN if word in "\n".join(lines)]


@pytest.mark.parametrize("name", list(BAD))
def test_a_bad_package(tmp_path, name):
    check_bad(tmp_path / "a", name)
    rejects(check_bad, tmp_path / "b", name, BAD[name][3])


def test_a_damaged_run_counts_more_than_one_that_did_not_work(tmp_path):
    repo = Repo(tmp_path / "repo")
    runs = finished(repo)
    BAD["PROBLEM"][0](repo, runs)
    (runs / "check_7b_open/places.csv").unlink()
    assert package(repo)[0] == 1


def check_wrong(folder, edit=None):
    """A check with wrong tokens is a result, and its package is good."""
    repo = Repo(folder, edit)
    runs = finished(repo)
    (runs / "check_7b_today/check.txt").write_text("PROBLEM CHECK a, today\n3 of 3000 inputs of the a check are wrong\nr\n")
    (runs / "check_7b_today.meta").write_text("tag=x\nstart=1\nend=2\nexit=3\n")
    code, lines = package(repo)
    assert (code, lines[1], lines[-1]) == (0, "check_7b_today: OK, but the check a did not pass the trial of its tokens; the check today did not "
                                              "pass the trial of its tokens", "PACKAGE OK"), lines


def test_a_wrong_check_passes_with_a_note(tmp_path):
    check_wrong(tmp_path / "a")
    rejects(check_wrong, tmp_path / "b", ("check_package.py", '("3" if wrong else "0")', '"0"'))


def test_a_package_that_is_cut_or_not_there(tmp_path):
    repo = Repo(tmp_path / "repo")
    assert package(repo) == (1, []) and package(repo, "--check")[1][-1] == "PACKAGE FAILED"
    archive = tmp_path / "x.tar.gz"
    whole = io.BytesIO()
    with tarfile.open(fileobj=whole, mode="w:gz") as tar:
        tar.add(KIT / "s19_common.py", "s19_check/runs/x")
    for content in (whole.getvalue()[:50], b"no archive"):
        archive.write_bytes(content)
        archive.with_name("x.tar.gz.sha256").write_text(f"{hashlib.sha256(content).hexdigest()}  x.tar.gz\n")
        assert cp.main(["s19_check", str(archive)]) == 1


def test_package_of_s19_check7(tmp_path):
    repo = Repo(tmp_path / "repo")
    finished(repo, "s19_check7")
    done = repo.bash("scripts/s19/package_s19.sh", "s19_check7")
    assert (done.returncode, done.stdout.splitlines()) == (
        0, ["results/s19/packages/s19_s19_check7.tar.gz", "check_7b_today: OK", "PACKAGE OK"])
    done = repo.bash("scripts/s19/package_s19.sh", "--check", "s19_check7")
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "PACKAGE OK"
    dry_repo = Repo(tmp_path / "dry")
    finished(dry_repo, "s19_check7", dry_run=True)
    (dry_repo.folder / "results/s19/dry").mkdir()
    (dry_repo.folder / "results/s19/s19_check7").rename(dry_repo.folder / "results/s19/dry/s19_check7")
    done = dry_repo.bash("scripts/s19/package_s19.sh", "--dry-run", "s19_check7")
    assert (done.returncode, done.stdout.splitlines()[1:]) == (
        1, ["check_7b_today: DAMAGED: it is a dry run", "PACKAGE FAILED"])


def test_package_of_a_dry_run(tmp_path):
    repo = Repo(tmp_path / "repo")
    finished(repo, dry_run=True)
    (repo.folder / "results/s19/dry").mkdir()
    (repo.folder / "results/s19/s19_check").rename(repo.folder / "results/s19/dry/s19_check")
    code, lines = package(repo, "--dry-run")
    assert code == 1 and lines[1:] == [f"{line.tag}: DAMAGED: it is a dry run" for line in s19.stage_lines("s19_check")] + ["PACKAGE FAILED"]


# ---- preflight ----

@pytest.fixture
def preflight(monkeypatch):
    """The preflight of this kit with a good cluster around it."""
    pf = kit_module("preflight")
    good = types.SimpleNamespace(FREE_BYTES=1, code_problems=lambda: [], catalog_problems=lambda config: [], article_problems=lambda: [],
                                 weights_problems=lambda needs_32b: [])
    monkeypatch.setattr(pf, "s18_preflight", lambda: good)
    monkeypatch.setattr(pf.importlib.metadata, "version", lambda name: "0.9.1+rocm633")
    return pf, good


def test_preflight(preflight, monkeypatch, tmp_path, capsys):
    pf, good = preflight
    monkeypatch.setattr(s19, "REPO_ROOT", tmp_path)
    assert pf.main([]) == 0 and pf.main(["--stage", "s19_check", "--job", "1"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "PREFLIGHT OK"
    for name, problems in (("code_problems", lambda: ["x"]), ("article_problems", lambda: ["x"]), ("catalog_problems", lambda config: ["x"]),
                           ("weights_problems", lambda needs_32b: ["x"]), ("FREE_BYTES", 10**18)):
        with monkeypatch.context() as patch:
            patch.setattr(good, name, problems)
            assert pf.main([]) == 1 and capsys.readouterr().out.splitlines()[-1] == "PREFLIGHT FAILED", name
    for name in ("lists_problems", "engine_problems"):
        with monkeypatch.context() as patch:
            patch.setattr(s19 if name == "lists_problems" else pf, name, lambda: ["x"])
            assert pf.main([]) == 1
    with monkeypatch.context() as patch:
        patch.setattr(s19, "needed_problems", lambda stage: ["x"])
        assert pf.main(["--stage", "s19_check"]) == 1 and pf.main([]) == 0
    with monkeypatch.context() as patch:
        patch.setattr(pf.importlib.metadata, "version", lambda name: "0.10.0")
        assert pf.engine_problems() == ["vLLM is 0.10.0, 0.9.1 expected"]


def test_preflight_sees_output_of_the_runs(preflight, monkeypatch, tmp_path):
    pf, _ = preflight
    monkeypatch.setattr(s19, "REPO_ROOT", tmp_path)
    runs = tmp_path / "results/s19/s19_check/runs"
    runs.mkdir(parents=True)
    (runs / "draft.meta").write_text("")
    assert pf.main(["--stage", "s19_check"]) == 1 and pf.main(["--stage", "s19_check", "--again"]) == 0
    assert pf.main(["--stage", "s19_check7"]) == 0 and pf.main(["--stage", "s19_check14"]) == 0 and pf.main(["--stage", "s19_check", "--job", "2"]) == 1


def test_the_preflight_does_not_ask_for_the_32b_weights(preflight, monkeypatch):
    pf, good = preflight
    asked = []
    monkeypatch.setattr(good, "weights_problems", lambda needs_32b: asked.append(needs_32b) or [])
    assert [pf.main([]), pf.main(["--stage", "s19_check14", "--again"])] == [0, 0] and asked == [False, False]


def test_the_preflight_of_s18_is_found_beside_this_one():
    pf = kit_module("preflight")
    before = pf.s18_preflight()
    assert Path(before.__file__) == KIT.parent / "s18/preflight.py"
    assert (s19.sc.NATURAL, 5200) in {(run.workload, run.seed) for run in before.all_runs()}  # its prompts are those of the trial
    assert {"code_problems", "catalog_problems", "article_problems", "weights_problems", "FREE_BYTES"} <= set(dir(before))


# ---- the text of the kit ----

def test_the_branch_has_one_name():
    for path in [*KIT.glob("*.*"), *KIT.glob("tests/*.*")]:
        assert "drafting" + "-at-server" not in path.read_text(encoding="utf-8"), path
    assert "`s19-check-timing`" in (KIT / "README.md").read_text(encoding="utf-8")


def test_words_and_signs():
    files = [*KIT.glob("*.*"), *KIT.glob("lists/*.*"), *KIT.glob("tests/*.*")]
    assert {KIT / name for name in SCRIPTS} < set(files)
    for path in files:
        assert path.suffix in (".sh", ".py", ".md", ".txt"), path
        assert not re.search("[\u2013\u2014]", path.read_text(encoding="utf-8")), path


def test_readme_names_what_there_is():
    text = (KIT / "README.md").read_text()
    for name in re.findall(r"scripts/s\d+/[\w./]+\.(?:sh|py|txt)", text):
        if Path(name).name in ("accepted_check.txt", "prediction.txt"):
            continue  # written and committed after s19_check before submitting the loop
        assert (KIT.parents[1] / name).exists(), name
    assert all(stage in text for stage in s19.STAGES)


# ---- phase 3 lists, GPU rotation, submit refusals, and loop packaging ----

def check_loop_lists(module):
    lists = module.job_lists()
    want_cells = {(t, str(n)) for t in ("7b", "14b") for n in (8, 16, 32, 64)}
    gpus_of = {cell: set() for cell in want_cells}
    for j in range(1, 6):
        lines = lists[f"loop_{j}.txt"]
        assert len(lines) == 8
        cells = [(ln.value("--target"), ln.value("--clients")) for ln in lines]
        assert set(cells) == want_cells
        assert {ln.devices for ln in lines} == {str(i) for i in range(8)}
        assert {ln.value("--seed") for ln in lines} == {str(5200 + j)}
        for ln in lines:
            gpus_of[ln.value("--target"), ln.value("--clients")].add(ln.devices)
    assert all(len(gs) > 1 for gs in gpus_of.values()), gpus_of
    # s19_context job 1 runs 14B in one line with --contexts 300,2000 under tag check_14b_open on GPUs 0,1 (gpu:2)
    c14 = lists["context_14b.txt"]
    assert len(c14) == 1
    assert (c14[0].devices, c14[0].tag, c14[0].value("--contexts")) == ("0,1", "check_14b_open", "300,2000")
    assert module.STAGES["s19_context"].gpus_of(1) == 2 and module.STAGES["s19_context"].gpus_of(2) == 3


def test_loop_lists_and_gpu_rotation():
    assert s19.lists_problems() == []
    check_loop_lists(s19)
    rejects(check_loop_lists, altered("s19_common", ("gpu = (place + j) % 8", "gpu = place % 8")))


def _setup_good_prereqs(folder: Path, *, pilot_ok: bool = True, accepted: str | None = None,
                        prediction: str | None = "S1batch=1.05\n", commit_pred: bool = True):
    results = folder / "results/s19"
    for line in s19.stage_lines("s19_check"):
        d = results / "s19_check/runs" / line.tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "check.txt").write_text("OK\n")
    for idx, line in enumerate(s19.stage_lines("s19_pilot")):
        d = results / "s19_pilot/runs" / line.tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "check.txt").write_text("OK\n" if (pilot_ok or idx > 0) else "PROBLEM\nfailed\n")
    acc_path = folder / "scripts/s19/accepted_check.txt"
    acc_path.parent.mkdir(parents=True, exist_ok=True)
    if accepted is not None:
        acc_path.write_text(accepted)
    elif acc_path.exists():
        acc_path.unlink()
    pred_path = folder / "scripts/s19/prediction.txt"
    if prediction is not None:
        pred_path.write_text(prediction)
    elif pred_path.exists():
        pred_path.unlink()
    if commit_pred and pred_path.exists() and (folder / ".git").exists():
        subprocess.run(["git", "add", "scripts/s19/prediction.txt"], cwd=folder, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "pred"], cwd=folder, check=True)
    return results, acc_path, pred_path


GOOD_ACCEPTED = "target\tcheck\tnone\tdraft\n7b\topen\tsame_engine\topen_answers\n14b\topen\tsame_engine\topen_answers\n"


@pytest.mark.parametrize("case,edit", [
    ("pilot_problem", ("s19_common", ("                if wrong is None:\n", "                if False:\n"),
                       ("in wrong:\n", "in (wrong or []):\n"))),
    ("no_accepted", ("s19_common", ("if spec.needs_accepted:", "if False:"))),
    ("no_14b_k5", ("s19_common", ("if target not in parsed:", "if False:"))),
    ("no_prediction", ("s19_common", ("if spec.needs_prediction:", "if False:"))),
])
def test_submit_refuses_loop_conditions(tmp_path, case, edit):
    def check(module, folder):
        folder.mkdir(parents=True, exist_ok=True)
        if case == "pilot_problem":
            res, acc, pred = _setup_good_prereqs(folder, pilot_ok=False, accepted=GOOD_ACCEPTED)
            probs = module.needed_problems("s19_loop", res, acc, pred, folder)
            assert probs, "must refuse s19_loop with a PROBLEM in s19_pilot"
        elif case == "no_accepted":
            res, acc, pred = _setup_good_prereqs(folder, accepted=None)
            for st in ("s19_pilot", "s19_loop", "s19_today", "s19_ordinary", "s19_32b_pilot", "s19_32b"):
                assert module.needed_problems(st, res, acc, pred, folder), f"must refuse {st} without accepted_check.txt"
        elif case == "no_14b_k5":
            only_7b = "target\tcheck\tnone\tdraft\n7b\topen\tsame_engine\topen_answers\n"
            res, acc, pred = _setup_good_prereqs(folder, accepted=only_7b)
            probs = module.needed_problems("s19_loop", res, acc, pred, folder)
            assert any("14b" in p for p in probs), probs
        elif case == "no_prediction":
            res, acc, pred = _setup_good_prereqs(folder, accepted=GOOD_ACCEPTED, prediction=None)
            probs = module.needed_problems("s19_loop", res, acc, pred, folder)
            assert any("prediction.txt" in p for p in probs), probs

    # Verify good case passes all checks
    good_dir = tmp_path / "all_good"
    res, acc, pred = _setup_good_prereqs(good_dir, accepted=GOOD_ACCEPTED)
    assert s19.needed_problems("s19_loop", res, acc, pred, good_dir) == []

    check(s19, tmp_path / "a")
    rejects(check, altered(*edit), tmp_path / "b")


def test_submit_s19_loop_end_to_end_refuses_and_allows(tmp_path):
    """End-to-end submit_s19.sh calling real s19_common.needed_problems."""
    repo = Repo(tmp_path / "repo")
    # Wire python_env_s8.sh to actually run s19_common.needed_problems when preflight.py is called
    real_pf = (
        '#!/bin/bash\n'
        'case "$1" in\n'
        '  *preflight.py)\n'
        '    shift\n'
        '    STAGE=""\n'
        '    while [ $# -gt 0 ]; do [ "$1" = --stage ] && STAGE=$2; shift; done\n'
        '    python3 -c "import sys; sys.path.insert(0, \'scripts/s19\'); import s19_common as s19; '
        'p = s19.needed_problems(\'$STAGE\'); [print(\'!! \'+x) for x in p]; sys.exit(1 if p else 0)"\n'
        '    exit $? ;;\n'
        '  *check_package.py) exec python3 "$@" ;;\n'
        'esac\n'
    )
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(real_pf)
    repo.git("add", "scripts/s8/python_env_s8.sh")
    repo.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "wire preflight")

    # Without accepted_check.txt or prediction.txt -> refused
    assert submitted(repo, "s19_loop")[0] == 1

    # Add accepted_check.txt, prediction.txt, and OK results for s19_check + s19_pilot -> succeeds!
    _setup_good_prereqs(repo.folder, accepted=GOOD_ACCEPTED, prediction="S1batch=1.05\n", commit_pred=False)
    repo.git("add", "scripts/s19/accepted_check.txt", "scripts/s19/prediction.txt")
    repo.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "accept and predict")
    code, jobs, err = submitted(repo, "s19_loop")
    assert code == 0 and len(jobs) == 5, err


def test_package_of_loop_stage(tmp_path):
    repo = Repo(tmp_path / "repo")
    runs = finished(repo, "s19_pilot")
    done = repo.bash("scripts/s19/package_s19.sh", "s19_pilot")
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "PACKAGE OK", done.stdout

    # Empty rounds.csv.gz in an arm must be DAMAGED
    repo2 = Repo(tmp_path / "repo2")
    runs2 = finished(repo2, "s19_pilot")
    tag = s19.stage_lines("s19_pilot")[0].tag
    with gzip.open(runs2 / tag / "server4/rounds.csv.gz", "wt") as fh:
        fh.write("round,clock_start_ms\n")
    done2 = repo2.bash("scripts/s19/package_s19.sh", "s19_pilot")
    assert done2.returncode == 1 and "rounds.csv.gz has no row" in done2.stdout


def test_needed_problems_check7_fallback_and_fresh_worktree(tmp_path, monkeypatch):
    """s19_check7 satisfies check_7b_today when s19_check's run failed, and S19_CHECK_RESULTS supports fresh worktrees."""
    old_wt = tmp_path / "wt_old/results/s19"
    old_wt_b = tmp_path / "wt_old_b/results/s19"
    new_wt = tmp_path / "wt_new"
    new_res = new_wt / "results/s19"
    # s19_check ran in wt_old with check_7b_today PROBLEM; s19_check7 re-ran check_7b_today in wt_old_b with OK
    for tag, first in (("check_7b_today", "PROBLEM"), ("check_7b_open", "OK"), ("draft", "OK"), ("check_14b_open", "OK")):
        d = old_wt / "s19_check/runs" / tag
        d.mkdir(parents=True)
        (d / "check.txt").write_text(f"{first}\n")
    d7 = old_wt_b / "s19_check7/runs/check_7b_today"
    d7.mkdir(parents=True)
    (d7 / "check.txt").write_text("OK\n")
    acc = new_wt / "scripts/s19/accepted_check.txt"
    acc.parent.mkdir(parents=True)
    acc.write_text(GOOD_ACCEPTED)
    pred = new_wt / "scripts/s19/prediction.txt"
    pred.write_text("S1batch=1.05\n")

    # Without S19_CHECK_RESULTS: fresh worktree refuses s19_pilot
    monkeypatch.delenv("S19_CHECK_RESULTS", raising=False)
    assert s19.needed_problems("s19_pilot", new_res, acc, pred, new_wt)

    # With S19_CHECK_RESULTS pointing to both earlier worktrees: s19_pilot passes (s19_check7 satisfies check_7b_today!)
    monkeypatch.setenv("S19_CHECK_RESULTS", f"{old_wt_b}{os.pathsep}{old_wt}")
    assert s19.needed_problems("s19_pilot", new_res, acc, pred, new_wt) == []
    # s19_loop still requires s19_pilot in the current worktree (S19_CHECK_RESULTS does not bypass s19_pilot)
    assert s19.needed_problems("s19_loop", new_res, acc, pred, new_wt)


def test_loop_wall_clock_and_minutes_limits(tmp_path):
    """s19_pilot, s19_loop, s19_32b_pilot, and s19_32b use 1:15:00 Slurm time, 4320 s line timeout, and --minutes 70."""
    assert s19.LOOP_DEFAULT_MINUTES == 70.0
    pl = kit_module("placement_loop")
    parsed = pl.build_parser().parse_args([
        "--target", "7b", "--clients", "8", "--seed", "5200", "--client", "kind", "--check", "open", "--out-dir", "out",
    ])
    assert parsed.minutes == 70.0

    repo = Repo(tmp_path / "repo")
    for stage in ("s19_pilot", "s19_loop", "s19_32b_pilot", "s19_32b"):
        spec = s19.STAGES[stage]
        for j in range(1, len(spec.lists) + 1):
            assert spec.time_of(j) == "1:15:00", (stage, j)
            assert spec.timeout_of(j) == 4320, (stage, j)
        for line in s19.stage_lines(stage):
            assert line.value("--minutes") == "70", (stage, line.tag)

    # Verify run_slots.sh enforces 4320 s timeout for the raised loop stages
    assert repo.launch("pilot.txt", "s19_pilot") == {line.tag: "0" for line in s19.stage_lines("s19_pilot")}
    assert repo.text("limits.txt").splitlines() == ["timeout 4320"] * 2

    # Committed accepted_check.txt lists all three targets including 32b own_process
    specs = s19.accepted_specs()
    assert set(specs) == {"7b", "14b", "32b"}
    assert (specs["7b"].check, specs["7b"].none, specs["7b"].draft) == ("open", "same_engine", "open_answers")
    assert (specs["14b"].check, specs["14b"].none, specs["14b"].draft) == ("open", "same_engine", "open_answers")
    assert (specs["32b"].check, specs["32b"].none, specs["32b"].draft) == ("open", "own_process", "open_answers")


MOST_AT_2000_CHECK = (
    "PROBLEM\n"
    "open 64 with 8 drafts at context 2000 has 0 rows, 30 expected\n"
    "open 64 with 12 drafts at context 2000 has 0 rows, 30 expected\n"
    "NOTE not measured: open 64 at context 2000: out of memory\n"
)

GOOD_ACCEPTED_32B = GOOD_ACCEPTED + "32b\topen\town_process\topen_answers\n"


def check_needed_most_at_2000(module, folder: Path) -> None:
    acc = folder / "accepted_check.txt"
    acc.write_text(GOOD_ACCEPTED_32B)
    res = folder / "results/s19"
    c32 = res / "s19_context/runs/check_32b_open"
    c32.mkdir(parents=True, exist_ok=True)

    # Allowed Section 8 exception on check_32b_open lets s19_32b_pilot proceed
    (c32 / "check.txt").write_text(MOST_AT_2000_CHECK)
    assert module.needed_problems("s19_32b_pilot", res, acc, folder / "pred.txt", folder) == []

    # Any other problem line (alone or alongside MOST_AT_2000) must still block s19_32b_pilot
    bad_cases = [
        MOST_AT_2000_CHECK + "1 garbage collections in a timed part\n",
        MOST_AT_2000_CHECK + "3 of 3000 inputs of the open check are wrong\n",
        "PROBLEM\nopen 32 with 8 drafts at context 2000 has 0 rows, 30 expected\n",
        "PROBLEM\nopen 64 with 8 drafts at context 300 has 0 rows, 30 expected\n",
        "PROBLEM\nstopped at context 2000\n",
        "PROBLEM\n",
        "DRY RUN " + MOST_AT_2000_CHECK,
    ]
    for content in bad_cases:
        (c32 / "check.txt").write_text(content)
        probs = module.needed_problems("s19_32b_pilot", res, acc, folder / "pred.txt", folder)
        assert probs, f"must block s19_32b_pilot for check.txt:\n{content}"


def test_most_at_2000_in_needed_problems_and_s19_check_results(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    check_needed_most_at_2000(s19, tmp_path / "a")
    (tmp_path / "b").mkdir()
    rejects(check_needed_most_at_2000, altered(
        "s19_common",
        ("if needed_stage == \"s19_context\" and line.value(\"--target\") == \"32b\" and only_most_at_2000(words):",
         "if False:"),
    ), tmp_path / "b")
    (tmp_path / "c").mkdir()
    rejects(check_needed_most_at_2000, altered(
        "s19_common",
        ("return bool(reasons) and all(MOST_AT_2000.fullmatch(reason) for reason in reasons)",
         "return bool(reasons) and any(MOST_AT_2000.fullmatch(reason) for reason in reasons)"),
    ), tmp_path / "c")

    # S19_CHECK_RESULTS also resolves s19_context from an earlier worktree
    old_res = tmp_path / "earlier/results/s19"
    c32 = old_res / "s19_context/runs/check_32b_open"
    c32.mkdir(parents=True)
    (c32 / "check.txt").write_text(MOST_AT_2000_CHECK)
    new_wt = tmp_path / "fresh"
    new_wt.mkdir()
    acc = new_wt / "accepted_check.txt"
    acc.write_text(GOOD_ACCEPTED_32B)
    monkeypatch.delenv("S19_CHECK_RESULTS", raising=False)
    assert s19.needed_problems("s19_32b_pilot", new_wt / "results/s19", acc, new_wt / "pred.txt", new_wt)
    monkeypatch.setenv("S19_CHECK_RESULTS", str(old_res))
    assert s19.needed_problems("s19_32b_pilot", new_wt / "results/s19", acc, new_wt / "pred.txt", new_wt) == []


def check_context_package_most_at_2000(folder: Path, edit=None) -> None:
    repo = Repo(folder, edit)
    runs = finished(repo, "s19_context")
    (runs / "check_32b_open/check.txt").write_text(MOST_AT_2000_CHECK)
    (runs / "check_32b_open.meta").write_text("tag=check_32b_open\nstart=1\nend=2\nexit=3\n")
    done = repo.bash("scripts/s19/package_s19.sh", "s19_context")
    lines = done.stdout.splitlines()
    assert done.returncode == 0 and lines[-1] == "PACKAGE OK", lines
    assert "check_32b_open: OK, but 64 answers at context 2000 did not fit into memory" in lines, lines


def test_package_of_s19_context_most_at_2000(tmp_path):
    check_context_package_most_at_2000(tmp_path / "a")
    rejects(check_context_package_most_at_2000, tmp_path / "b",
            ("check_package.py", 'if stage == "s19_context" and line.value("--target") == "32b" and s19.only_most_at_2000(lines):',
             "if False:"))

    # Another problem line alongside MOST_AT_2000 must still yield PROBLEM / PACKAGE FAILED (exit 3)
    repo = Repo(tmp_path / "mixed")
    runs = finished(repo, "s19_context")
    (runs / "check_32b_open/check.txt").write_text(MOST_AT_2000_CHECK + "stopped at context 2000\n")
    (runs / "check_32b_open.meta").write_text("tag=check_32b_open\nstart=1\nend=2\nexit=3\n")
    done = repo.bash("scripts/s19/package_s19.sh", "s19_context")
    assert done.returncode == 3 and "check_32b_open: PROBLEM:" in done.stdout and done.stdout.splitlines()[-1] == "PACKAGE FAILED"

    # MOST_AT_2000 on 14B must NOT be exempted
    repo14 = Repo(tmp_path / "c14")
    runs14 = finished(repo14, "s19_context")
    (runs14 / "check_14b_open/check.txt").write_text(MOST_AT_2000_CHECK)
    (runs14 / "check_14b_open.meta").write_text("tag=check_14b_open\nstart=1\nend=2\nexit=3\n")
    done14 = repo14.bash("scripts/s19/package_s19.sh", "s19_context")
    assert done14.returncode == 3 and "check_14b_open: PROBLEM:" in done14.stdout

    # Wrong exit code with MOST_AT_2000 must be DAMAGED (exit 1)
    repo_code = Repo(tmp_path / "bad_code")
    runs_code = finished(repo_code, "s19_context")
    (runs_code / "check_32b_open/check.txt").write_text(MOST_AT_2000_CHECK)
    (runs_code / "check_32b_open.meta").write_text("tag=check_32b_open\nstart=1\nend=2\nexit=124\n")
    done_code = repo_code.bash("scripts/s19/package_s19.sh", "s19_context")
    assert done_code.returncode == 1 and "check_32b_open: DAMAGED: exit code 124" in done_code.stdout

