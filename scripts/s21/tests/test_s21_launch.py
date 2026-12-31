"""Tests of the lists, the tags, the limits, the gate, the submission, the preflight and the packages. bash with stand-ins, no GPU.

Every stage goes the whole way: list, launcher, gate, check, package. The conditions are also taken out of the scripts once, and
the check of the test must then fail."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))
import preflight_s21 as preflight  # noqa: E402
import s21_common as s21  # noqa: E402

s19 = s21.s19
GATED = ("s21_loop", "s21_ordinary")
ALL_RUNS = 73


def rejects(check, *arguments) -> None:
    with pytest.raises(AssertionError) as caught:
        check(*arguments)
    print(f"must fail, and failed: {' '.join(str(caught.value).split())[:200]}")


# ---- a repository with stand-ins ----

ENVIRONMENT = r"""#!/bin/bash
# stand-in of scripts/s8/python_env_s8.sh: the scripts of the kit run, a run of a model only writes its files
R=$AUCSPEC_REPO/results
case "$1" in
  *preflight_s21.py) echo "$*" >> "$R/preflight.txt"; echo "PREFLIGHT ${PREFLIGHT:-OK}"; [ "${PREFLIGHT:-OK}" = OK ]; exit ;;
  *gate_s21.py) echo "$*" >> "$R/gate.txt"; left=$(cat "$R/SILENT" 2>/dev/null || echo 0)
    # a gate without an answer; its words may hold the source of the script
    [ "$left" -gt 0 ] && { echo $((left - 1)) > "$R/SILENT"; printf 'Traceback\n    print(f"GATE CLOSED: {reason}")\n' >&2; exit 124; } ;;
esac
case "$1" in
  scripts/s21/*.py) echo "triton stand-in"; exec python3 "$@" ;;
esac
out=${@: -1}
echo "$ROCR_VISIBLE_DEVICES|${OMP_NUM_THREADS:-unset}|$VLLM_USE_V1|$VLLM_ENABLE_V1_MULTIPROCESSING|$*" >> "$R/calls.txt"
line=OK; rc=0; dry=false; pid=102
while read -r word code; do case "$out" in *"/$word") rc=$code ;; esac; done < "$R/FAKE"
[ "$rc" = 3 ] && line=PROBLEM
case "$*" in *--dry-run*) line="DRY RUN $line"; dry=true; pid=101 ;; esac
mp=""; case "$*" in *"-process own"*|*"-process target"*) mp='"distributed_executor_backend": "mp"' ;; esac
cat > "$out/meta.json" <<J
{"commit": "$(git rev-parse HEAD)", "dry_run": $dry, "engine_arguments": {$mp},
 "processes": {"asked": "target", "main_pid": 101, "target_pid": $pid, "draft_pid": 101, "main_threads": 1, "target_threads": 1, "draft_threads": 1}}
J
[ "$rc" = 124 ] || echo "$line" > "$out/check.txt"
exit $rc
"""
TIMEOUT = """#!/bin/bash
[ "$1" = -k ] || { echo "no -k: $*" >> "$AUCSPEC_REPO/results/limits.txt"; exit 125; }
echo "$2 $3" >> "$AUCSPEC_REPO/results/limits.txt"; shift 3; exec "$@"
"""
SBATCH = """#!/bin/bash
R=$AUCSPEC_REPO/results
n=$(($(cat "$R/number" 2>/dev/null || echo 700) + 1)); echo $n > "$R/number"
[ "$n" = "${REFUSE:-none}" ] && { echo "sbatch: error: refused" >&2; exit 1; }
echo "$*" >> "$R/sbatch.txt"; echo "$n;cluster"
for word in "$@"; do  # the jobs of START begin at once and write their output
  case " $START |$word" in *" $n "*"|--output="*) word=${word#--output=}; echo "started" > "${word/\\%j/$n}" ;; esac
done
"""
SQUEUE = """#!/bin/bash
[ "$*" = "--me --noheader --format=%j" ] && [ "$QUEUE" != broken ] || exit 1
[ -z "$QUEUE" ] || printf '%s\\n' $QUEUE
"""
SCANCEL = """#!/bin/bash
echo "$*" >> "$AUCSPEC_REPO/results/scancel.txt"
"""


class Repo:
    def __init__(self, folder: Path, *edits: tuple[str, str, str]) -> None:
        self.folder = folder
        for name in ("scripts/s8", "scripts/s18", "results", "bin"):
            (folder / name).mkdir(parents=True)
        for kit in ("s19", "s21"):
            shutil.copytree(REPO / "scripts" / kit, folder / "scripts" / kit, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        for name, old, new in edits:
            path = folder / "scripts" / name
            text = path.read_text()
            assert text.count(old) == 1, (name, old)
            path.write_text(text.replace(old, new))
        shutil.copy(REPO / "scripts/s18/s18_common.py", folder / "scripts/s18")
        shutil.copy(REPO / "scripts/s8/s8_common.py", folder / "scripts/s8")
        (folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT)
        for name, text in (("timeout", TIMEOUT), ("sbatch", SBATCH), ("scancel", SCANCEL), ("squeue", SQUEUE),
                           ("python3", f'#!/bin/bash\nexec {sys.executable} -B "$@"\n')):
            (folder / "bin" / name).write_text(text)
            (folder / "bin" / name).chmod(0o755)
        self.git("init", "-q")
        self.git("add", "scripts", "bin")
        self.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "start")
        self.commit = self.git("rev-parse", "HEAD").strip()
        self.outcomes("")

    def git(self, *words) -> str:
        return subprocess.run(["git", *words], cwd=self.folder, check=True, capture_output=True, text=True).stdout

    def outcomes(self, text: str) -> None:
        """Lines `<tag> <exit code>`; every other run is good."""
        (self.folder / "results/FAKE").write_text(text)

    def bash(self, *words, **env) -> subprocess.CompletedProcess:
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "VLLM", "AUCSPEC", "OMP"))}
        return subprocess.run(["bash", *words], cwd=self.folder, capture_output=True, text=True, env={
            **inherited, "PATH": f"{self.folder / 'bin'}:{os.environ['PATH']}", "AUCSPEC_REPO": str(self.folder),
            "COPYFILE_DISABLE": "1", **env})

    def text(self, name: str) -> str:
        path = self.folder / "results" / name
        return path.read_text() if path.exists() else ""

    def runs(self, stage: str = "s21_first") -> Path:
        return self.folder / "results/s21" / stage / "runs"

    def submitted(self) -> list[list[str]]:
        return [line.split() for line in self.text("sbatch.txt").splitlines()]

    def start(self, job: list[str], number: int = 1) -> str:
        """What SLURM does with a submitted job: script and words, output into the file of --output."""
        words = job[next(i for i, word in enumerate(job) if word.startswith("scripts/")):]
        done = self.bash(*words, SLURM_SUBMIT_DIR=str(self.folder), SLURM_JOB_ID=str(number))
        output = next(word for word in job if word.startswith("--output=")).removeprefix("--output=").replace("%j", str(number))
        (self.folder / output).write_text(done.stdout + done.stderr)
        return done.stdout + done.stderr

    def first(self) -> None:
        done = self.bash("scripts/s19/run_slots.sh", "results/s21/s21_first", "scripts/s21/lists/first.txt")
        assert done.returncode == 0, done.stderr


def seconds(limit: str) -> int:
    hours, minutes, rest = map(int, limit.split(":"))
    return 3600 * hours + 60 * minutes + rest


# ---- lists and tags ----

def test_list_of_the_first_stage():
    assert (s21.LISTS_DIR / "first.txt").read_text() == "".join(f"{gpu}\t{gpu}\tscripts/s19/{line} --target-process own\n" for gpu, line in enumerate((
        "check_timing.py\t--target 7b --check open --contexts 300",
        "check_timing.py\t--target 14b --check open --contexts 300",
        "placement_loop.py\t--target 7b --clients 8 --seed 5200 --client kind --check open --minutes 70",
        "placement_loop.py\t--target 14b --clients 64 --seed 5200 --client kind --check open --minutes 70")))


def test_lists_of_the_steps():
    table = {1: "--target 7b --own-process none", 2: "--target 14b --own-process none", 3: "--target 7b --own-process target",
             4: "--target 14b --own-process target", 5: "--target 14b --own-process draft",
             6: "--target 14b --own-process none --one-thread", 7: "--target 14b --own-process none --eager-target",
             8: "--target 14b --own-process target --draft-share 0.15"}
    gpus: dict[int, list[int]] = {number: [] for number in table}
    for job in (1, 2, 3):
        rows = [row.split("\t") for row in (s21.LISTS_DIR / f"steps_{job}.txt").read_text().splitlines()]
        assert [row[0] for row in rows] == [row[1] for row in rows] == [str(gpu) for gpu in range(8)]
        words = {row[3]: int(row[0]) for row in rows}
        for number, options in table.items():
            gpus[number].append(words[f"--contexts 300 {options} --more-until 27 --name line{number}_job{job}"])
    assert len(s21.stage_lines("s21_steps")) == 24
    for number, found in gpus.items():
        assert found == [(number - 1) % 8, (number + 2) % 8, (number + 5) % 8] and len(set(found)) == 3


def test_lists_of_the_loops_are_those_of_s19_with_one_more_option():
    cells = []
    for name in (*(f"loop_{job}.txt" for job in range(1, 6)), "ordinary.txt"):
        before = (s19.LISTS_DIR / name).read_text().splitlines()
        now = (s21.LISTS_DIR / name).read_text().splitlines()
        assert now == [f"{line} --target-process own" for line in before]
        cells += [re.search(r"--target (\w+) --clients (\d+) --seed (\d+) --client (\w+)", line).groups() for line in now]
    kind = [cell[:3] for cell in cells if cell[3] == "kind"]
    assert len(kind) == 40 and set(kind) == {(t, str(n), str(s)) for t in ("7b", "14b") for n in (8, 16, 32, 64) for s in range(5201, 5206)}
    assert [cell for cell in cells if cell[3] == "ordinary"] == [("14b", "64", str(s), "ordinary") for s in range(5201, 5206)]
    arms = [s19.arms_for("open", int(line.value("--clients")), "kind", int(line.value("--seed"))) for line in s21.stage_lines("s21_loop")]
    assert sum(map(len, arms)) == 220


def test_the_files_are_those_of_the_function(tmp_path):
    assert s21.lists_problems() == [] == s19.lists_problems()
    shutil.copytree(s21.LISTS_DIR, tmp_path / "lists")
    path = tmp_path / "lists/loop_1.txt"
    path.write_text(path.read_text().replace(" --target-process own", "", 1))
    (tmp_path / "lists/more.txt").write_text("")
    (tmp_path / "lists/first.txt").unlink()
    assert len(s21.lists_problems(tmp_path / "lists")) == 3


def shell_tags(repo: Path, lines: list) -> list[str]:
    """The tags that run_slots.sh gives, by its own functions."""
    source = (repo / "scripts/s19/run_slots.sh").read_text()
    functions = "\n".join(re.search(rf"^{name}\(\)\{{.*?^\}}", source, re.M | re.S)[0] for name in ("value_of", "tag_of"))
    program = functions + "\nwhile IFS=$'\\t' read -r _ _ script arguments; do echo \"$(tag_of \"$script\" \"$arguments\")\"; done"
    return subprocess.run(["bash", "-c", program], input=s19.list_text(lines), capture_output=True, text=True, check=True).stdout.splitlines()


def check_tags(repo: Path) -> None:
    lines = [line for stage in s21.STAGES for line in s21.stage_lines(stage)]
    tags = [line.tag for line in lines]
    assert len(tags) == ALL_RUNS and "" not in tags
    assert shell_tags(repo, lines) == tags
    for stage in s21.STAGES:
        found = [line.tag for line in s21.stage_lines(stage)]
        assert len(set(found)) == len(found)
    old = [line for lines in s19.job_lists().values() for line in lines]
    assert shell_tags(repo, old) == [line.tag for line in old]


def test_one_tag_for_each_line_in_python_and_in_the_launcher(tmp_path):
    check_tags(REPO)
    assert {line.tag for line in s21.stage_lines("s21_steps")} == {f"draft_line{n}_job{j}" for n in range(1, 9) for j in (1, 2, 3)}
    assert [line.tag for line in s21.stage_lines("s21_first")] == ["check_7b_open", "check_14b_open", "loop_7b_n8_s5200_kind_open",
                                                                   "loop_14b_n64_s5200_kind_open"]
    rejects(check_tags, Repo(tmp_path / "r", ("s19/run_slots.sh", 'echo "draft${name:+_$name}"', "echo draft")).folder)


# ---- the whole way of all ten jobs ----

def go(folder: Path, outcomes: str = "", *edits) -> tuple[Repo, dict[str, str]]:
    """Submits everything, then runs the jobs in their order. Returns the output of each job."""
    repo = Repo(folder, *edits)
    repo.outcomes(outcomes)
    done = repo.bash("scripts/s21/submit_s21.sh")
    assert done.returncode == 0, done.stderr
    outputs = {}
    for number, job in enumerate(repo.submitted(), 701):
        outputs[next(word for word in job if word.startswith("--job-name=")).removeprefix("--job-name=")] = repo.start(job, number)
    return repo, outputs


def package(repo: Repo, *words, **env) -> tuple[int, list[str]]:
    done = repo.bash("scripts/s21/package_s21.sh", *words, **env)
    return done.returncode, done.stdout.splitlines()


def packages_hold_everything(repo: Repo, stages) -> None:
    folder = repo.folder / "results/s21/packages"
    assert sorted(path.name for path in folder.iterdir()) == sorted(f"{stage}.tar.gz{end}" for stage in stages for end in ("", ".sha256"))
    for stage in stages:
        archive = folder / f"{stage}.tar.gz"
        assert (folder / f"{stage}.tar.gz.sha256").read_text() == f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n"
        with tarfile.open(archive) as tar:
            packed = {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}
            assert all((member.uid, member.gid, member.uname, member.gname) == (0, 0, "", "") for member in tar.getmembers())
        base = repo.folder / "results/s21"
        assert packed == {str(path.relative_to(base)): path.read_bytes() for path in (base / stage).rglob("*") if path.is_file()}


def test_all_stages_from_the_list_to_the_package(tmp_path):
    repo, outputs = go(tmp_path / "r")
    assert list(outputs) == ["s21_first_1", *(f"s21_steps_{j}" for j in (1, 2, 3)), *(f"s21_loop_{j}" for j in range(1, 6)), "s21_ordinary_1"]
    calls = [line.split("|") for line in repo.text("calls.txt").splitlines()]
    assert len(calls) == ALL_RUNS
    for stage in s21.STAGES:
        for line in s21.stage_lines(stage):
            threads = "1" if "--one-thread" in line.arguments else "unset"
            want = [line.devices, threads, "1", "0", f"{line.script} {line.arguments} --out-dir results/s21/{stage}/runs/{line.tag}"]
            assert calls.count(want) == 1, want
            assert s21.state_of(repo.runs(stage) / line.tag) == (s21.GOOD, "exit=0, check.txt: OK")
    assert all("\nnode=" in path.read_text() for path in (repo.folder / "results/s21").glob("*/runs/*.meta"))
    assert all(("GATE OPEN" in text) == name.startswith(GATED) for name, text in outputs.items())
    assert sum(call[1] == "1" for call in calls) == 3
    code, lines = package(repo)
    assert code == 0 and lines[-2:] == ["runs: 73 good, 0 failed, 0 did not end, 0 missing", "PACKAGE OK"]
    said = [line for line in lines if line.endswith(": exit=0, check.txt: OK")]
    assert len(said) == ALL_RUNS and not any(line.startswith("!!") for line in lines)
    packages_hold_everything(repo, s21.STAGES)
    code, lines = package(repo)  # a second call overwrites nothing
    assert code == 1 and lines[-1] == "PACKAGE FAILED" and sum("not overwritten" in line for line in lines) == 4


def check_limits(folder: Path, *edits) -> None:
    """The longest line and all that comes before it end before the job does, in every job."""
    repo = Repo(folder, *edits)
    repo.bash("scripts/s21/submit_s21.sh")
    jobs = repo.submitted()
    assert len(jobs) == 10
    limits = {}
    for number, job in enumerate(jobs, 701):
        (repo.folder / "results/limits.txt").unlink(missing_ok=True)
        (repo.folder / "results/SILENT").write_text("2")  # the longest way to an open gate: only the last try has an answer
        repo.start(job, number)
        name = next(word for word in job if word.startswith("--job-name=")).removeprefix("--job-name=")
        given = [sum(map(int, row.split())) for row in repo.text("limits.txt").splitlines()]
        list_ = (repo.folder / job[-1]).read_text().splitlines()
        assert len({row.split("\t")[0] for row in list_}) == len(list_), "two lines in one slot run one after the other"
        tries, given = (given[:3], given[3:]) if name.startswith(GATED) else ([], given)
        gate = sum(tries)
        assert not tries or min(tries) >= 180, tries
        assert len(given) == len(list_) and len(set(given)) == 1, given
        total = seconds(next(word for word in job if word.startswith("--time=")).removeprefix("--time="))
        assert gate + given[0] <= total - 40, f"{name}: {gate} + {given[0]} seconds in a job of {total}"
        stage = name.rsplit("_", 1)[0]
        limits[stage] = given[0] - 10
        spec = s21.STAGES[stage]
        assert (limits[stage], total, f"--gres=gpu:{spec.gpus}") == (spec.line_s, seconds(spec.time), next(w for w in job if w.startswith("--gres")))
        assert spec.gated == name.startswith(GATED) and Path(job[-1]).name in spec.lists
        minutes = [float(line.value("--minutes") or line.value("--more-until") or 0) for line in s21.stage_lines(stage)]
        assert 60 * max(minutes) < limits[stage]
    assert limits == {"s21_first": 72 * 60, "s21_steps": 36 * 60, "s21_loop": 72 * 60, "s21_ordinary": 47 * 60}


def test_a_line_ends_before_its_job(tmp_path):
    check_limits(tmp_path / "a")
    rejects(check_limits, tmp_path / "b", ("s19/run_slots.sh", "s21_steps) echo 2160", "s21_steps) echo 2820"))
    rejects(check_limits, tmp_path / "c", ("s21/submit_s21.sh", "GPUS=5; TIME=1:00:00", "GPUS=5; TIME=0:50:00"))
    rejects(check_limits, tmp_path / "d", ("s21/submit_s21.sh", "GPUS=8; TIME=1:25:00", "GPUS=8; TIME=1:15:00"))


def test_a_line_that_ignores_its_limit_is_killed_and_has_an_exit_code(tmp_path):
    """With the timeout command of this machine and a limit of one second."""
    if not shutil.which("timeout"):
        pytest.skip("no timeout command")
    repo = Repo(tmp_path / "r", ("s19/run_slots.sh", "s21_ordinary) echo 2820", "s21_ordinary) echo 1"),
                ("s19/run_slots.sh", 'echo "-k 10"', 'echo "-k 1"'))
    (repo.folder / "bin/timeout").unlink()
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text("#!/bin/bash\ntrap '' TERM\nfor _ in $(seq 300); do sleep 0.1; done\n")
    path = repo.folder / "scripts/s21/lists/ordinary.txt"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    done = repo.bash("scripts/s19/run_slots.sh", "results/s21/s21_ordinary", "scripts/s21/lists/ordinary.txt")
    tag = s21.stage_lines("s21_ordinary")[0].tag
    code = s21.exit_code(repo.runs("s21_ordinary") / tag)
    assert code in ("124", "137") and f"{tag} exit={code}" in done.stdout


# ---- dry runs ----

def dry(repo: Repo, script: str, stage: str) -> list[str]:
    done = repo.bash(script, "--dry-run", stage, *(f"scripts/s21/lists/{name}" for name in s21.STAGES[stage].lists))
    return (done.stdout + done.stderr).splitlines()


def test_dry_run_of_all_stages(tmp_path):
    repo = Repo(tmp_path / "r")
    assert dry(repo, "scripts/s21/run_gated.sh", "s21_loop")[-1].startswith("GATE CLOSED: ")  # not before the first stage
    for stage, spec in s21.STAGES.items():
        lines = dry(repo, "scripts/s21/run_gated.sh" if spec.gated else "scripts/s19/run_slots.sh", stage)
        assert lines[-1] == "DRY RUN OK" and ("GATE OPEN (DRY RUN)" in lines) == spec.gated
    code, lines = package(repo, "--dry-run")
    assert code == 0 and lines[-2:] == ["runs: 73 good, 0 failed, 0 did not end, 0 missing", "PACKAGE OK"]
    assert not (repo.folder / "results/s21/s21_first").exists()
    # its runs never open the gate of the real stages
    shutil.copytree(repo.folder / "results/s21/dry/s21_first", repo.folder / "results/s21/s21_first")
    closed(repo, "check_7b_open: it is a dry run")


# ---- gate ----

def closed(repo: Repo, *reasons: str) -> None:
    calls = repo.text("calls.txt")
    for stage in GATED:
        done = repo.bash("scripts/s21/run_gated.sh", f"results/s21/{stage}", f"scripts/s21/lists/{s21.STAGES[stage].lists[0]}")
        lines = [line for line in done.stdout.splitlines() if line != "triton stand-in"]
        assert done.returncode == 1, done.stdout
        assert lines and all(line.startswith("GATE CLOSED: ") for line in lines), lines
        for reason in reasons:
            assert any(line.startswith(f"GATE CLOSED: {reason}") for line in lines), (reason, lines)
        assert not repo.runs(stage).exists() and "S19_SLOTS_DONE" not in done.stdout
    assert repo.text("calls.txt") == calls


def write(run: Path, name: str, change) -> None:
    path = run.with_name(run.name + name) if name.startswith(".") else run / name
    path.write_text(change(path.read_text()))


def meta(run: Path, **changes) -> None:
    write(run, "meta.json", lambda text: json.dumps({**json.loads(text), **changes}))


SAME = {"asked": "target", "main_pid": 101, "target_pid": 101, "draft_pid": 101, "main_threads": 1, "target_threads": 1, "draft_threads": 1}
CHANGES = {
    "another first line": (lambda run: write(run, "check.txt", lambda _: "PROBLEM CHECK open\nNOTE x\n"), "check.txt begins with 'PROBLEM CHECK open'"),
    "time limit": (lambda run: write(run, ".meta", lambda text: text.replace("exit=0", "exit=124")), "its meta file has exit=124"),
    "no check.txt": (lambda run: (run / "check.txt").unlink(), "there is no check.txt"),
    "another commit": (lambda run: meta(run, commit="0" * 40), f"it ran with commit {'0' * 40} and not with "),
    "equal process numbers": (lambda run: meta(run, processes=SAME), "the target runs in the process of the main program, 101"),
    "a dry run": (lambda run: meta(run, dry_run=True), "it is a dry run"),
    "a dry run by its first line": (lambda run: write(run, "check.txt", lambda _: "DRY RUN OK\n"), "check.txt begins with 'DRY RUN OK'"),
    "words behind OK": (lambda run: write(run, "check.txt", lambda _: "OK so far\n"), "check.txt begins with 'OK so far'"),
    "not ended": (lambda run: write(run, ".meta", lambda text: text.split("end=")[0]), "it did not end"),
    "no process named": (lambda run: meta(run, processes=None), "meta.json does not name the processes"),
    "no number of the target": (lambda run: meta(run, processes={**SAME, "target_pid": None}), "the process numbers are not known"),
    "not asked for": (lambda run: meta(run, processes={**SAME, "asked": "none", "target_pid": 102}), "the target was not asked for"),
    "no meta.json": (lambda run: (run / "meta.json").unlink(), "meta.json cannot be read"),
    "nothing at all": (lambda run: (shutil.rmtree(run), run.with_name(run.name + ".meta").unlink(), run.with_name(run.name + ".log").unlink()),
                       "there is no output of it"),
}


def check_gate(folder: Path, changes, *edits) -> None:
    repo = Repo(folder, *edits)
    repo.first()
    done = repo.bash("scripts/s21/run_gated.sh", "results/s21/s21_ordinary", "scripts/s21/lists/ordinary.txt")
    assert done.returncode == 0 and "\nGATE OPEN\n" in done.stdout and done.stdout.count(" exit=0") == 5
    shutil.rmtree(repo.folder / "results/s21/s21_ordinary")
    good = repo.runs()
    shutil.copytree(good, folder / "kept")
    for number, name in enumerate(changes):
        change, reason = CHANGES[name]
        tag = s21.stage_lines("s21_first")[number % 4].tag
        change(good / tag)
        closed(repo, f"{tag}: {reason}")
        shutil.rmtree(good)
        shutil.copytree(folder / "kept", good)


def test_gate(tmp_path):
    check_gate(tmp_path / "a", CHANGES)


@pytest.mark.parametrize("name, edit", [
    ("another first line", ("s21/gate_s21.py", "    elif first != wanted:\n", "    elif not first:\n")),
    ("time limit", ("s21/gate_s21.py", '[] if code == "0" else', '[] if code else')),
    ("another commit", ("s21/gate_s21.py", 'elif meta.get("commit") != commit:', "elif False:")),
    ("equal process numbers", ("s21/gate_s21.py", "    elif main == target:\n", "    elif False:\n")),
    ("a dry run", ("s21/gate_s21.py", 'if meta.get("dry_run") is not dry_run:', "if False:"))])
def test_a_gate_without_a_condition_is_seen(tmp_path, name, edit):
    rejects(check_gate, tmp_path / "a", [name], edit)


@pytest.mark.parametrize("program", ["exit 0", "echo GATE OPEN; exit 1", "echo 'module: command not found' >&2; exit 127"])
def test_a_gate_that_never_gives_an_answer_starts_nothing(tmp_path, program):
    repo = Repo(tmp_path / "r")
    repo.first()
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(f"#!/bin/bash\n{program}\n")
    done = repo.bash("scripts/s21/run_gated.sh", "results/s21/s21_loop", "scripts/s21/lists/loop_1.txt")
    without_answer(repo, done)


def without_answer(repo: Repo, done) -> None:
    """Each try is named, and the end cannot be taken for a closed gate."""
    lines = done.stdout.splitlines()
    assert done.returncode == 1 and not repo.runs("s21_loop").exists(), done.stdout
    assert [line.split(" (")[0] for line in lines if line.startswith("GATE: ")] == [
        "GATE: no answer in try 1 of 3", "GATE: try 2 of 3", "GATE: no answer in try 2 of 3", "GATE: try 3 of 3", "GATE: no answer in try 3 of 3"]
    assert lines[-1].startswith("GATE WITHOUT ANSWER: ") and not any(line.startswith("GATE CLOSED") for line in lines)


def check_tries(folder: Path, *edits) -> None:
    """Again only if there was no answer, and at most three times. A closed gate is an answer."""
    def job(silent: int):
        (repo.folder / "results/SILENT").write_text(str(silent))
        (repo.folder / "results/gate.txt").unlink(missing_ok=True)
        shutil.rmtree(repo.folder / "results/s21/s21_loop", ignore_errors=True)
        done = repo.bash("scripts/s21/run_gated.sh", "results/s21/s21_loop", "scripts/s21/lists/loop_1.txt")
        return done, len(repo.text("gate.txt").splitlines())
    repo = Repo(folder, *edits)
    repo.first()
    for silent in (0, 1, 2):
        done, calls = job(silent)
        assert (done.returncode, calls) == (0, silent + 1) and "\nGATE OPEN\n" in done.stdout, (silent, calls, done.stdout)
        assert done.stdout.count(" exit=0") == 8 and done.stdout.count("GATE: no answer in try ") == silent
        assert all(f"GATE: no answer in try {n} of 3 (exit code 124)" in done.stdout for n in range(1, silent + 1))
    done, calls = job(9)
    assert calls == 3, calls
    without_answer(repo, done)
    (repo.runs() / "check_7b_open/check.txt").write_text("PROBLEM\n")
    for silent in (0, 1):
        done, calls = job(silent)
        assert (done.returncode, calls) == (1, silent + 1) and not repo.runs("s21_loop").exists(), (silent, calls)
        assert done.stdout.splitlines()[-1] == "GATE CLOSED: check_7b_open: check.txt begins with 'PROBLEM'"
        assert "GATE WITHOUT ANSWER" not in done.stdout


def test_the_gate_is_asked_again_only_if_it_gave_no_answer(tmp_path):
    check_tries(tmp_path / "a")
    tries = "for TRY in 1 2 3; do"
    rejects(check_tries, tmp_path / "b", ("s21/run_gated.sh", tries, "for TRY in 1; do"))
    rejects(check_tries, tmp_path / "c", ("s21/run_gated.sh", tries, "for TRY in 1 2 3 4; do"))
    rejects(check_tries, tmp_path / "d", ("s21/run_gated.sh", "*$'\\n'\"GATE CLOSED: \"*) exit 1 ;;", "none) exit 1 ;;"))
    rejects(check_tries, tmp_path / "e", ("s21/run_gated.sh", "*$'\\n'\"GATE CLOSED: \"*) exit 1 ;;", "*\"GATE CLOSED: \"*) exit 1 ;;"))


# ---- submission ----

def test_submit_dry_run(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash("scripts/s21/submit_s21.sh", "--dry-run")
    lines = done.stdout.splitlines()
    assert done.returncode == 0 and len(lines) == 10 and all(line.startswith("sbatch ") for line in lines)
    waiting = [line for line in lines if "--dependency=afterany:JOB_OF_s21_first" in line]
    assert waiting == lines[4:] and all("scripts/s21/run_gated.sh results/s21/s21_" in line for line in waiting)
    assert not any("--dependency" in line or "run_gated" in line for line in lines[:4])
    assert not repo.text("sbatch.txt") and not (repo.folder / "results/s21").exists()


def test_submit(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash("scripts/s21/submit_s21.sh")
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "submitted: 10 jobs"
    jobs = repo.submitted()
    assert ["--dependency=afterany:701" in job for job in jobs] == [False] * 4 + [True] * 6
    assert all("--no-requeue" in job for job in jobs) and len(repo.text("preflight.txt").splitlines()) == 1
    assert all((repo.folder / "results/s21" / stage / "jobs").is_dir() for stage in s21.STAGES)
    again = repo.bash("scripts/s21/submit_s21.sh")
    assert again.returncode == 1 and "there is output already" in again.stderr and len(repo.submitted()) == 10


@pytest.mark.parametrize("case, reason", [("changed", "the worktree is changed"), ("untracked", "the worktree is changed"),
                                          ("output", "there is output already"), ("preflight", "preflight failed"),
                                          ("gate", "the gate is closed"), ("words", "usage:"), ("elsewhere", "but this script is in")])
def test_submit_refuses(tmp_path, case, reason):
    repo = Repo(tmp_path / "r")
    words, env = [], {}
    if case == "changed":
        (repo.folder / "scripts/s19/open_answer.py").write_text("")
    elif case == "untracked":
        (repo.folder / "scripts/more.py").write_text("")
    elif case == "output":
        repo.runs("s21_ordinary").mkdir(parents=True)
    elif case == "preflight":
        env["PREFLIGHT"] = "FAILED"
    elif case == "gate":
        words = ["s21_loop"]
    elif case == "words":
        words = ["s21_other"]
    else:
        env["AUCSPEC_REPO"] = str(tmp_path)
    done = repo.bash("scripts/s21/submit_s21.sh", *words, **env)
    assert done.returncode != 0 and reason in done.stderr and not repo.submitted()


def test_submit_takes_back_its_jobs_if_one_is_refused(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash("scripts/s21/submit_s21.sh", REFUSE="706")
    assert done.returncode == 1 and "sbatch refused job 2 of s21_loop" in done.stderr
    assert repo.text("scancel.txt") == "701 702 703 704 705\n" and not any((repo.folder / "results/s21").glob("s21_*"))
    assert repo.bash("scripts/s21/submit_s21.sh").returncode == 0


def commands(done) -> list[str]:
    """The lines to copy into the shell."""
    assert done.returncode == 1 and "rm " not in done.stderr, done.stderr
    return [line for line in done.stderr.splitlines() if line.startswith("mv ")]


def check_refused(folder: Path, *edits) -> None:
    """Two jobs began before sbatch refused a later one. The way back is a command that deletes nothing."""
    repo = Repo(folder, *edits)
    asked = [f"mv results/s21/{stage} results/s21/cancelled_701_{stage}" for stage in ("s21_first", "s21_steps")]
    done = repo.bash("scripts/s21/submit_s21.sh", REFUSE="706", START="701 703")
    assert commands(done) == asked and repo.text("scancel.txt") == "701 702 703 704 705\n"
    done = repo.bash("scripts/s21/submit_s21.sh")
    assert commands(done) == asked and "there is output already" in done.stderr
    for queue in ("s21_first_1 other", "other s21_steps_3", "broken"):
        done = repo.bash("scripts/s21/submit_s21.sh", QUEUE=queue)
        assert commands(done) == [] and "queue" in done.stderr, queue
    for command in asked:
        assert repo.bash("-c", command).returncode == 0
    # the folders are away, but a job is not
    assert "queue" in repo.bash("scripts/s21/submit_s21.sh", QUEUE="s21_steps_2").stderr and len(repo.submitted()) == 5
    done = repo.bash("scripts/s21/submit_s21.sh", QUEUE="other")
    assert done.returncode == 0 and len(repo.submitted()) == 15, done.stderr
    kept = repo.folder / "results/s21"
    assert (kept / "cancelled_701_s21_first/jobs/s21_first_1_701.out").read_text() == "started\n"
    assert (kept / "cancelled_701_s21_steps/jobs/s21_steps_2_703.out").read_text() == "started\n"


def test_the_way_back_after_a_refused_job(tmp_path):
    check_refused(tmp_path / "a")
    rejects(check_refused, tmp_path / "b", ("s21/submit_s21.sh", 'grep -qx "${stage}_[0-9]*"', "false"))
    rejects(check_refused, tmp_path / "c", ("s21/submit_s21.sh", '> "$BASE/$stage/CANCELLED"', "> /dev/null"))


def check_results_stay(folder: Path, *edits) -> None:
    """No command is offered for a stage that was submitted as it should be, or that holds a run that ended well."""
    repo = Repo(folder, *edits)
    repo.bash("scripts/s21/submit_s21.sh", REFUSE="706", START="701")
    repo.first()  # this job could not be cancelled
    before = sorted(path.name for path in repo.runs().iterdir())
    done = repo.bash("scripts/s21/submit_s21.sh")
    assert commands(done) == [] and "keep results/s21/s21_first" in done.stderr
    assert sorted(path.name for path in repo.runs().iterdir()) == before and len(repo.submitted()) == 5


def test_no_command_for_a_stage_with_results(tmp_path):
    check_results_stay(tmp_path / "a")
    rejects(check_results_stay, tmp_path / "b", ("s21/submit_s21.sh", "grep -qsx exit=0", "false"))
    repo, _ = go(tmp_path / "c", "check_7b_open 3\nloop_7b_n8_s5200_kind_open 3\ncheck_14b_open 3\nloop_14b_n64_s5200_kind_open 3\n")
    done = repo.bash("scripts/s21/submit_s21.sh")  # a stage of which every run failed is not submitted again either
    assert commands(done) == [] and "keep results/s21/s21_first" in done.stderr and len(repo.submitted()) == 10


def check_other_worktree(folder: Path, *edits) -> None:
    """The gate compares with the commit of its own worktree, also if the shell names the modules of another one."""
    repo, other = Repo(folder / "one", *edits), Repo(folder / "two")
    other.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "--allow-empty", "-m", "more")
    repo.first()
    named = os.pathsep.join(str(other.folder / "scripts" / kit) for kit in ("s19", "s18"))
    done = repo.bash("scripts/s21/run_gated.sh", "results/s21/s21_ordinary", "scripts/s21/lists/ordinary.txt", PYTHONPATH=named)
    assert done.returncode == 0 and "\nGATE OPEN\n" in done.stdout, done.stdout


def test_the_modules_are_those_of_the_same_worktree(tmp_path):
    check_other_worktree(tmp_path / "a")
    rejects(check_other_worktree, tmp_path / "b", ("s21/s21_common.py", "sys.path[:0] = ", "sys.path += "))


def test_one_stage_alone_needs_the_gate(tmp_path):
    repo = Repo(tmp_path / "r")
    repo.first()
    done = repo.bash("scripts/s21/submit_s21.sh", "s21_loop")
    assert done.returncode == 0, done.stderr
    assert len(repo.submitted()) == 5 and not any("dependency" in " ".join(job) for job in repo.submitted())


# ---- preflight ----

def check_preflight(folder: Path, module) -> None:
    """It finds the output of every run that the launcher makes, by name."""
    repo, _ = go(folder)
    results = repo.folder / "results/s21"
    problems = module.output_problems(list(s21.STAGES), results)
    assert len(problems) == ALL_RUNS
    for stage in s21.STAGES:
        made = {path.name for path in repo.runs(stage).iterdir() if path.is_dir()}
        assert len(made) == len(s21.stage_lines(stage))
        assert {f"there is output of {tag} already in {repo.runs(stage)}" for tag in made} <= set(problems)
    for leftover in (".log", ".meta"):
        shutil.rmtree(results)
        repo.runs().mkdir(parents=True)
        (repo.runs() / f"check_7b_open{leftover}").write_text("")
        assert len(module.output_problems(["s21_first"], results)) == 1 and module.output_problems(["s21_steps"], results) == []


def test_preflight_finds_the_runs_by_their_names(tmp_path, monkeypatch):
    check_preflight(tmp_path / "a", preflight)
    monkeypatch.setattr(s21.Line, "tag", property(lambda line: "grid_" + s19.Line.tag.fget(line)))
    rejects(check_preflight, tmp_path / "b", preflight)


def test_preflight_outputs_and_accepted_check(tmp_path):
    assert preflight.output_problems(list(s21.STAGES), tmp_path) == []
    (tmp_path / "s21_loop/jobs").mkdir(parents=True)
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages/s21_first.tar.gz").write_text("")
    assert len(preflight.output_problems(list(s21.STAGES), tmp_path)) == 2
    assert preflight.accepted_problems() == []
    path = tmp_path / "accepted.txt"
    path.write_text("7b\topen\tsame_engine\topen_answers\n14b\topen\town_process\topen_answers\n")
    assert len(preflight.accepted_problems(path)) == 1 and len(preflight.accepted_problems(tmp_path / "none")) == 2


def test_preflight_as_a_whole(monkeypatch, capsys):
    """With stand-ins for the caches of the cluster. One line for each problem, and the last line says it."""
    kit = preflight.s19_preflight()
    before = kit.s18_preflight()
    for name in ("code_problems", "article_problems"):
        monkeypatch.setattr(before, name, lambda: [])
    monkeypatch.setattr(before, "catalog_problems", lambda _: [])
    monkeypatch.setattr(before, "weights_problems", lambda needs_32b: ["32B asked"] if needs_32b else [])
    monkeypatch.setattr(before, "FREE_BYTES", 1)
    monkeypatch.setattr(kit, "s18_preflight", lambda: before)
    monkeypatch.setattr(kit, "engine_problems", lambda: [])
    monkeypatch.setattr(preflight, "s19_preflight", lambda: kit)
    monkeypatch.setattr(preflight, "output_problems", lambda stages: [])
    assert preflight.main([]) == 0 and capsys.readouterr().out.splitlines()[-1] == "PREFLIGHT OK"
    monkeypatch.setattr(before, "article_problems", lambda: ["no articles"])
    monkeypatch.setattr(preflight, "output_problems", lambda stages: stages)
    assert preflight.main([]) == 1
    assert capsys.readouterr().out.splitlines()[-6:] == ["!! no articles", *(f"!! {stage}" for stage in s21.STAGES), "PREFLIGHT FAILED"]


# ---- packages ----

def test_package_after_a_closed_gate(tmp_path):
    repo, outputs = go(tmp_path / "r", "check_14b_open 3\n")
    assert all("GATE CLOSED: check_14b_open: its meta file has exit=3" in outputs[name] for name in outputs if name.startswith(GATED))
    code, lines = package(repo)
    assert code == 0 and lines[-2:] == ["runs: 27 good, 1 failed, 0 did not end, 45 missing", "PACKAGE OK"]
    assert "s21_first check_14b_open: exit=3, check.txt: PROBLEM" in lines and "!! s21_first check_14b_open: failed" in lines
    assert sum(line.startswith(("!! s21_loop ", "!! s21_ordinary ")) and line.endswith(": missing") for line in lines) == 45
    packages_hold_everything(repo, s21.STAGES)  # of the last two stages only the outputs of the jobs


def check_states(folder: Path, *edits) -> None:
    repo = Repo(folder, *edits)
    repo.outcomes("loop_7b_n8_s5200_kind_open 124\n")
    repo.first()
    runs = repo.runs()
    write(runs / "check_7b_open", ".meta", lambda text: text.split("end=")[0])           # the job was stopped
    for path in s21.output_of(runs / "check_14b_open"):
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    (runs / "strange").mkdir()
    code, lines = package(repo)
    assert code == 0 and lines[-2:] == ["runs: 1 good, 1 failed, 1 did not end, 70 missing", "PACKAGE OK"], lines[-2:]
    for line in ("s21_first check_7b_open: exit=none, check.txt: OK", "s21_first loop_7b_n8_s5200_kind_open: exit=124, check.txt: absent",
                 "!! s21_first check_7b_open: did not end", "!! s21_first check_14b_open: missing",
                 "!! s21_first loop_7b_n8_s5200_kind_open: failed", "s21_loop: no output, so no package",
                 "!! s21_first strange: this run is in no list; it is packed too"):
        assert line in lines, line
    packages_hold_everything(repo, ["s21_first"])


def test_package_names_what_is_not_good_and_packs_the_rest(tmp_path):
    check_states(tmp_path / "a")
    rejects(check_states, tmp_path / "b", ("s21/package_s21.py", "not_good.append(", "len("))
    rejects(check_states, tmp_path / "c", ("s21/s21_common.py", "    if code is None:\n", "    if False:\n"))


def check_exit_code(folder: Path, *edits) -> None:
    """A run with OK in its check.txt that ended with an error is not good."""
    repo = Repo(folder, *edits)
    repo.first()
    write(repo.runs() / "check_7b_open", ".meta", lambda text: text.replace("exit=0", "exit=1"))
    code, lines = package(repo)
    assert code == 0 and lines[-2:] == ["runs: 3 good, 1 failed, 0 did not end, 69 missing", "PACKAGE OK"], lines[-2:]
    assert "!! s21_first check_7b_open: failed" in lines and "s21_first check_7b_open: exit=1, check.txt: OK" in lines


def test_a_run_that_ended_with_an_error_is_not_good(tmp_path):
    check_exit_code(tmp_path / "a")
    rejects(check_exit_code, tmp_path / "b", ("s21/s21_common.py", 'GOOD if code == "0" and first', "GOOD if first"))


def check_broken_archive(folder: Path, reading: str = "difference(partial, folder)") -> None:
    """An archive that is cut while it is written is not passed on."""
    repo = Repo(folder, ("s21/package_s21.py", "        if problem := difference(partial, folder):\n",
                         f"        partial.write_bytes(partial.read_bytes()[:-60])\n        if problem := {reading}:\n"))
    repo.first()
    code, lines = package(repo)
    assert code == 1 and lines[-1] == "PACKAGE FAILED" and lines[-2].startswith("runs: 4 good") and any("is not packed" in line for line in lines)
    assert not list((repo.folder / "results/s21/packages").iterdir())


def test_an_archive_that_cannot_be_read_is_no_package(tmp_path):
    check_broken_archive(tmp_path / "a")
    rejects(check_broken_archive, tmp_path / "b", "None")


def test_package_without_output_or_without_python(tmp_path):
    repo = Repo(tmp_path / "r")
    code, lines = package(repo)
    assert code == 1 and lines[-2:] == ["runs: 0 good, 0 failed, 0 did not end, 73 missing", "PACKAGE FAILED"]
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text("#!/bin/bash\nexit 1\n")
    code, lines = package(repo)
    assert code == 1 and lines == ["PACKAGE FAILED"]


# ---- the text of the kit ----

def test_words_and_signs():
    files = [*KIT.glob("*.*"), *KIT.glob("lists/*.*"), *KIT.glob("tests/*.*")]
    for path in files:
        assert path.suffix in (".sh", ".py", ".md", ".txt"), path
        assert not re.search("[\u2013\u2014]", path.read_text(encoding="utf-8")), path
        assert not re.search(r"(?i)\b(three|3)\s+(\w+\s+)?nodes", path.read_text(encoding="utf-8")), path
    text = (KIT / "README.md").read_text(encoding="utf-8")
    for name in re.findall(r"scripts/s\d+/[\w./]+\.(?:sh|py|txt)", text):
        assert (REPO / name).exists(), name
    for stage, spec in s21.STAGES.items():
        assert re.search(rf"^\| `{stage}` \|.*\| {seconds(spec.time) // 60} min \|", text, re.M), stage
