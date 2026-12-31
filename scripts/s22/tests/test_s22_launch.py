"""Tests of the lists, the tags, the limits, the heads, the gate, the submission, the preflight and the packages. bash with stand-ins, no GPU.

Every stage goes the whole way: list, launcher, gate, check, package. The conditions are also taken out of the scripts once, and the
check of the test must then fail."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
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
import pilot_rows  # noqa: E402
import preflight_s22 as preflight  # noqa: E402
import s22_common as s22  # noqa: E402

s21, s19 = s22.s21, s22.s19
TIMES = [f"times_{t}_job{j}" for j in (1, 2, 3) for t in ("7b", "14b", "32b")]
FIRST = ["replay_7b", "replay_14b", "replay_32b", "pilot_7b", "pilot_32b"]
SUBMIT = "scripts/s22/submit_s22.sh"


def rejects(check, *arguments) -> None:
    with pytest.raises(AssertionError) as caught:
        check(*arguments)
    print(f"must fail, and failed: {' '.join(str(caught.value).split())[:200]}")


# ---- a repository with stand-ins ----

ENVIRONMENT = r"""#!/bin/bash
# stand-in of scripts/s8/python_env_s8.sh: the scripts of the kit run, a run of a model only writes its files
R=$AUCSPEC_REPO/results
case "$1" in
  *preflight_s22.py) echo "$*" >> "$R/preflight.txt"; echo "PREFLIGHT ${PREFLIGHT:-OK}"; [ "${PREFLIGHT:-OK}" = OK ]; exit ;;
  *gate_s22.py) echo "$*" >> "$R/gate.txt"; left=$(cat "$R/SILENT" 2>/dev/null || echo 0)
    # a gate without an answer; its words may hold the source of the script
    [ "$left" -gt 0 ] && { echo $((left - 1)) > "$R/SILENT"; printf 'Traceback\n    print(f"GATE CLOSED: {reason}")\n' >&2; exit 124; } ;;
esac
case "$1" in
  *gate_s22.py|*package_s22.py) echo "triton stand-in"; exec python3 "$@" ;;
esac
out=${@: -1}
echo "$ROCR_VISIBLE_DEVICES|$VLLM_USE_V1|$VLLM_ENABLE_V1_MULTIPROCESSING|$*" >> "$R/calls.txt"
line=OK; rc=0; dry=false
while read -r word code; do case "$out" in *"/$word") rc=$code ;; esac; done < "$R/FAKE"
[ "$rc" = 3 ] && line=PROBLEM
case "$*" in *--dry-run*) line="DRY RUN $line"; dry=true ;; esac
echo '{"commit": "'$(git rev-parse HEAD)'", "dry_run": '$dry', "processes": {"main_pid": 101, "target_pid": 102}}' > "$out/meta.json"
case "$out" in */pilot_*) cp "$R/files_${out##*/}"/* "$out" ;; esac
[ "$rc" = 124 ] || echo "$line" > "$out/check.txt"
exit $rc
"""
TIMEOUT = """#!/bin/bash
[ "$1" = -k ] || { echo "no -k: $*" >> "$AUCSPEC_REPO/results/limits.txt"; exit 125; }
echo "$2 $3" >> "$AUCSPEC_REPO/results/limits.txt"; shift 3; exec "$@"
"""
SLEEP = """#!/bin/bash
echo "$1 0" >> "$AUCSPEC_REPO/results/limits.txt"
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
[ "$*" = "--me --noheader --format=%i %j" ] && [ "$IN_QUEUE" != broken ] || exit 1
[ -z "$IN_QUEUE" ] || printf '%b\\n' "$IN_QUEUE"
"""
SCANCEL = """#!/bin/bash
echo "$*" >> "$AUCSPEC_REPO/results/scancel.txt"
"""


def table(path: Path, columns: list[str], rows: list[dict]) -> None:
    text = io.StringIO()
    writer = csv.DictWriter(text, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode()) if path.suffix == ".gz" else text.getvalue().encode())


def pilot_files(folder: Path, target: str) -> None:
    """The three files of a good pilot."""
    folder.mkdir(parents=True)
    rows = []
    for head in s22.heads_of(target):
        base = dict(dict.fromkeys(pilot_rows.NUMBERS, "1.5"), job=0, node="n", target=target, head=head)
        for size in (4, 16, 64):
            for repeat in range(1, 31):
                rows += [dict(base, kind=kind, size=size, drafts=drafts, repeat=repeat, positions=2 * size,
                              **({"question_ms": ""} if kind == "round" else {})) for kind in ("round", "question") for drafts in (4, 8, 12)]
                rows += [dict(base, kind="first", size=size, drafts=1, repeat=repeat, positions=size * p, check_ms="", question_ms="", rest_ms="")
                         for p in (1, 3, 5, 9)]
    table(folder / "timing.csv.gz", pilot_rows.COLUMNS, rows)
    table(folder / "plain.csv.gz", pilot_rows.PLAIN_COLUMNS,
          [dict(size=n, drafts=g, repeat=r, check_ms="1.5") for n in (16, 64) for g in (4, 8) for r in range(1, 31)])
    table(folder / "states.csv", pilot_rows.STATE_COLUMNS,
          [dict(prompt=p, captured_layer=i, compared_layer=i + d, cosine="0.5") for p in (0, 1) for i in (2, 14, 25) for d in (-1, 0, 1)])


class Repo:
    def __init__(self, folder: Path, *edits: tuple[str, str, str]) -> None:
        self.folder = folder
        for name in ("scripts/s8", "scripts/s18", "results", "bin"):
            (folder / name).mkdir(parents=True)
        for kit in ("s19", "s21", "s22"):
            shutil.copytree(REPO / "scripts" / kit, folder / "scripts" / kit, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        for name, old, new in edits:
            path = folder / "scripts" / name
            text = path.read_text()
            assert text.count(old) == 1, (name, old)
            path.write_text(text.replace(old, new))
        shutil.copy(REPO / "scripts/s18/s18_common.py", folder / "scripts/s18")
        shutil.copy(REPO / "scripts/s8/s8_common.py", folder / "scripts/s8")
        (folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT)
        for name, text in (("timeout", TIMEOUT), ("sleep", SLEEP), ("sbatch", SBATCH), ("scancel", SCANCEL), ("squeue", SQUEUE),
                           ("python3", f'#!/bin/bash\nexec {sys.executable} -B "$@"\n')):
            (folder / "bin" / name).write_text(text)
            (folder / "bin" / name).chmod(0o755)
        for target in ("7b", "32b"):
            pilot_files(folder / f"results/files_pilot_{target}", target)
        self.git("init", "-q")
        self.git("add", "scripts", "bin")
        self.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "start")
        self.outcomes("")

    def git(self, *words) -> str:
        return subprocess.run(["git", *words], cwd=self.folder, check=True, capture_output=True, text=True).stdout

    def outcomes(self, text: str) -> None:
        """Lines `<tag> <exit code>`; every other run is good."""
        (self.folder / "results/FAKE").write_text(text)

    def bash(self, *words, **env) -> subprocess.CompletedProcess:
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "VLLM", "AUCSPEC", "OMP", "S22"))}
        return subprocess.run(["bash", *words], cwd=self.folder, capture_output=True, text=True, env={
            **inherited, "PATH": f"{self.folder / 'bin'}:{os.environ['PATH']}", "AUCSPEC_REPO": str(self.folder),
            "COPYFILE_DISABLE": "1", **env})

    def text(self, name: str) -> str:
        path = self.folder / "results" / name
        return path.read_text() if path.exists() else ""

    def runs(self, stage: str = "s22_first") -> Path:
        return self.folder / "results/s22" / stage / "runs"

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
        done = self.bash("scripts/s22/run_slots.sh", "results/s22/s22_first", "scripts/s22/lists/first.txt")
        assert done.returncode == 0, done.stderr

    def times(self, **env):
        return self.bash("scripts/s22/run_gated.sh", "results/s22/s22_times", "scripts/s22/lists/times_1.txt", **env)


def option(job: list[str], name: str) -> str | None:
    return next((word.removeprefix(f"--{name}=") for word in job if word.startswith(f"--{name}=")), None)


def seconds(limit: str) -> int:
    hours, minutes, rest = map(int, limit.split(":"))
    return 3600 * hours + 60 * minutes + rest


# ---- lists and tags ----

def test_lists():
    assert (s22.LISTS_DIR / "first.txt").read_text() == (
        "0\t0\tscripts/s22/replay_heads.py\t--target 7b\n1\t1\tscripts/s22/replay_heads.py\t--target 14b\n"
        "2\t2\tscripts/s22/replay_heads.py\t--target 32b\n3\t3\tscripts/s22/time_heads.py\t--target 7b --pilot\n"
        "4\t4,5\tscripts/s22/time_heads.py\t--target 32b --pilot\n")
    gpus: dict[str, list[str]] = {}
    for job in (1, 2, 3):
        rows = [row.split("\t") for row in (s22.LISTS_DIR / f"times_{job}.txt").read_text().splitlines()]
        assert sorted(gpu for row in rows for gpu in row[1].split(",")) == ["0", "1", "2", "3"]          # no GPU twice
        for _, devices, script, words in rows:
            target = re.fullmatch(rf"--target (\w+) --job {job}", words)[1]
            assert script == "scripts/s22/time_heads.py" and len(devices.split(",")) == (2 if target == "32b" else 1)
            gpus.setdefault(target, []).append(devices)
    assert set(gpus) == {"7b", "14b", "32b"} and all(len(set(found)) > 1 for found in gpus.values())
    for tag in FIRST + TIMES:
        slot, devices, *_ = (s22.LISTS_DIR / f"single_{tag}.txt").read_text().rstrip("\n").split("\t")
        assert (slot, devices) == ("0", "0,1" if "32b" in tag and "replay" not in tag else "0")
    assert len(list(s22.LISTS_DIR.iterdir())) == 4 + 14


def test_the_files_are_those_of_the_function(tmp_path):
    assert s22.lists_problems() == []
    shutil.copytree(s22.LISTS_DIR, tmp_path / "lists")
    path = tmp_path / "lists/times_1.txt"
    path.write_text(path.read_text().replace("--job 1", "--job 2", 1))
    (tmp_path / "lists/more.txt").write_text("")
    (tmp_path / "lists/first.txt").unlink()
    assert len(s22.lists_problems(tmp_path / "lists")) == 3


def check_tags(repo: Path) -> None:
    """The tags of run_slots.sh, by its own functions, and those of Python."""
    source = (repo / "scripts/s22/run_slots.sh").read_text()
    functions = "\n".join(re.search(rf"^{name}\(\)\{{.*?^\}}", source, re.M | re.S)[0] for name in ("value_of", "tag_of"))
    program = functions + "\nwhile IFS=$'\\t' read -r _ _ script arguments; do echo \"$(tag_of \"$script\" \"$arguments\")\"; done"
    lines = [line for stage in s22.STAGES for line in s22.stage_lines(stage)]
    found = subprocess.run(["bash", "-c", program], input=s19.list_text(lines), capture_output=True, text=True, check=True).stdout.splitlines()
    assert found == [line.tag for line in lines] and sorted(found) == sorted(FIRST + TIMES), found


def test_one_tag_for_each_line_in_python_and_in_the_launcher(tmp_path):
    check_tags(REPO)
    assert {s22.stage_of(tag) for tag in FIRST} == {"s22_first"} and {s22.stage_of(tag) for tag in TIMES} == {"s22_times"}
    assert s22.stage_of("times_7b_job4") is None
    rejects(check_tags, Repo(tmp_path / "r", ("s22/run_slots.sh", 'echo "times_${target}_job$job"', 'echo "times_$target"')).folder)


# ---- the whole way of all four jobs ----

def go(folder: Path, outcomes: str = "", *edits) -> tuple[Repo, dict[str, str]]:
    """Submits everything, then runs the jobs in their order. Returns the output of each job."""
    repo = Repo(folder, *edits)
    repo.outcomes(outcomes)
    done = repo.bash(SUBMIT)
    assert done.returncode == 0, done.stderr
    return repo, {option(job, "job-name"): repo.start(job, number) for number, job in enumerate(repo.submitted(), 701)}


def package(repo: Repo, *words) -> tuple[int, list[str]]:
    done = repo.bash("scripts/s22/package_s22.sh", *words)
    return done.returncode, done.stdout.splitlines()


def packages_hold_everything(repo: Repo, stages) -> None:
    folder, base = repo.folder / "results/s22/packages", repo.folder / "results/s22"
    assert sorted(path.name for path in folder.iterdir()) == sorted(f"{stage}.tar.gz{end}" for stage in stages for end in ("", ".sha256"))
    for stage in stages:
        archive = folder / f"{stage}.tar.gz"
        assert (folder / f"{stage}.tar.gz.sha256").read_text() == f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n"
        with tarfile.open(archive) as tar:
            packed = {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}
        assert packed == {str(path.relative_to(base)): path.read_bytes() for path in (base / stage).rglob("*") if path.is_file()}


def test_all_stages_from_the_list_to_the_package(tmp_path):
    repo, outputs = go(tmp_path / "r")
    assert list(outputs) == ["s22_first_1", "s22_times_1", "s22_times_2", "s22_times_3"]
    calls = [line.split("|") for line in repo.text("calls.txt").splitlines()]
    assert len(calls) == 14
    for stage in s22.STAGES:
        for line in s22.stage_lines(stage):
            assert calls.count([line.devices, "1", "0", f"{line.script} {line.arguments} --out-dir results/s22/{stage}/runs/{line.tag}"]) == 1
            assert s21.state_of(repo.runs(stage) / line.tag) == (s21.GOOD, "exit=0, check.txt: OK")
    assert all(("GATE OPEN" in text) == name.startswith("s22_times") for name, text in outputs.items())
    code, lines = package(repo)
    assert code == 0 and lines[-6:] == ["Please send the lines above and these files:", *(
        f"results/s22/packages/{stage}.tar.gz{end}" for stage in s22.STAGES for end in ("", ".sha256")), "PACKAGE OK"]
    assert "runs: 14 good, 0 failed, 0 did not end, 0 missing" in lines and not any(line.startswith("!!") for line in lines)
    packages_hold_everything(repo, s22.STAGES)
    code, lines = package(repo)                              # a second call overwrites nothing and names the way
    assert code == 1 and lines[-1] == "PACKAGE FAILED"
    command = next(line for line in lines if ": mv " in line).split(": ")[1].split(", then")[0]
    assert repo.bash("-c", command).returncode == 0 and package(repo)[0] == 0


def test_a_failed_replay_does_not_stop_the_timing(tmp_path):
    repo, outputs = go(tmp_path / "r", "replay_14b 3\nreplay_32b 124\n")
    assert all("GATE OPEN" in outputs[f"s22_times_{job}"] for job in (1, 2, 3))
    code, lines = package(repo)
    assert code == 0 and "runs: 12 good, 2 failed, 0 did not end, 0 missing" in lines and lines[-1] == "PACKAGE OK"
    assert {"!! s22_first replay_14b: failed", "!! s22_first replay_32b: failed", "s22_first replay_32b: exit=124, check.txt: absent"} <= set(lines)


def test_a_failed_pilot_stops_the_timing(tmp_path):
    repo, outputs = go(tmp_path / "r", "pilot_32b 3\n")
    for job in (1, 2, 3):
        assert "GATE CLOSED: pilot_32b: its meta file has exit=3" in outputs[f"s22_times_{job}"]
        assert "bash scripts/s22/package_s22.sh" in outputs[f"s22_times_{job}"].splitlines()[-1] and "GATE: try" not in outputs[f"s22_times_{job}"]
    code, lines = package(repo)
    assert code == 0 and "runs: 4 good, 1 failed, 0 did not end, 9 missing" in lines and lines[-1] == "PACKAGE OK"
    packages_hold_everything(repo, s22.STAGES)                # of the second stage only the outputs of the jobs


def check_limits(folder: Path, *edits) -> None:
    """The longest run and all that comes before it end before the job does, in every job."""
    repo = Repo(folder, *edits)
    repo.bash(SUBMIT)
    assert len(repo.submitted()) == 4
    for number, job in enumerate(repo.submitted(), 701):
        (repo.folder / "results/limits.txt").unlink(missing_ok=True)
        (repo.folder / "results/SILENT").write_text("2")      # the longest way to an open gate: only the last try has an answer
        repo.start(job, number)
        stage = option(job, "job-name").rsplit("_", 1)[0]
        spec, given = s22.STAGES[stage], [sum(map(int, row.split())) for row in repo.text("limits.txt").splitlines()]
        runs = (repo.folder / job[-1]).read_text().splitlines()
        assert len({row.split("\t")[0] for row in runs}) == len(runs), "two lines in one slot run one after the other"
        before, given = (given[:5], given[5:]) if spec.gated else ([], given)
        assert before == ([185, 20, 185, 20, 185] if spec.gated else [])
        assert given == [spec.line_s + 10] * len(runs), given
        total = seconds(option(job, "time"))
        assert sum(before) + given[0] <= total - 60, f"{stage}: {sum(before)} + {given[0]} seconds in a job of {total}"
        assert (total, option(job, "gres")) == (seconds(spec.time), f"gpu:{spec.gpus}") and Path(job[-1]).name in spec.lists
        assert spec.gpus == len({gpu for row in runs for gpu in row.split("\t")[1].split(",")})


def test_a_run_ends_before_its_job(tmp_path):
    check_limits(tmp_path / "a")
    rejects(check_limits, tmp_path / "b", ("s22/run_slots.sh", "s22_times) LIMIT=2400", "s22_times) LIMIT=2700"))
    rejects(check_limits, tmp_path / "c", ("s22/submit_s22.sh", "GPUS=4; TIME=0:55:00", "GPUS=4; TIME=0:50:00"))
    rejects(check_limits, tmp_path / "d", ("s22/submit_s22.sh", "GPUS=6; TIME=1:00:00", "GPUS=5; TIME=1:00:00"))


def test_a_run_that_ignores_its_limit_is_killed_and_has_an_exit_code(tmp_path):
    """With the timeout command of this machine and a limit of one second."""
    if not shutil.which("timeout"):
        pytest.skip("no timeout command")
    repo = Repo(tmp_path / "r", ("s22/run_slots.sh", "LIMIT=3300", "LIMIT=1"), ("s22/run_slots.sh", "timeout -k 10", "timeout -k 1"))
    for name in ("timeout", "sleep"):
        (repo.folder / "bin" / name).unlink()
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text("#!/bin/bash\ntrap '' TERM\nfor _ in $(seq 300); do sleep 0.1; done\n")
    done = repo.bash("scripts/s22/run_slots.sh", "results/s22/s22_first", "scripts/s22/lists/single_replay_7b.txt")
    code = s21.exit_code(repo.runs() / "replay_7b")
    assert code in ("124", "137") and f"replay_7b exit={code}" in done.stdout


def test_a_run_without_ok_is_not_good_and_a_folder_that_is_there_is_not_touched(tmp_path):
    repo = Repo(tmp_path / "r")
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text("#!/bin/bash\nexit 0\n")
    list_ = "scripts/s22/lists/single_replay_7b.txt"
    assert "replay_7b exit=3" in repo.bash("scripts/s22/run_slots.sh", "results/s22/s22_first", list_).stdout
    before = {path: path.read_bytes() for path in repo.runs().rglob("*") if path.is_file()}
    assert "replay_7b exit=97" in repo.bash("scripts/s22/run_slots.sh", "results/s22/s22_first", list_).stdout
    assert before == {path: path.read_bytes() for path in repo.runs().rglob("*") if path.is_file()}


def test_dry_run_of_all_stages(tmp_path):
    repo = Repo(tmp_path / "r")

    def dry(stage: str) -> list[str]:
        script = "scripts/s22/run_gated.sh" if s22.STAGES[stage].gated else "scripts/s22/run_slots.sh"
        done = repo.bash(script, "--dry-run", stage, *(f"scripts/s22/lists/{name}" for name in s22.STAGES[stage].lists))
        return (done.stdout + done.stderr).splitlines()
    assert any(line.startswith("GATE CLOSED: ") for line in dry("s22_times"))              # not before the first stage
    for stage, spec in s22.STAGES.items():
        lines = dry(stage)
        assert lines[-1] == "DRY RUN OK" and ("GATE OPEN (DRY RUN)" in lines) == spec.gated
    code, lines = package(repo, "--dry-run")
    assert code == 0 and "runs: 14 good, 0 failed, 0 did not end, 0 missing" in lines and lines[-1] == "PACKAGE OK"
    shutil.copytree(repo.folder / "results/s22/dry/s22_first", repo.folder / "results/s22/s22_first")
    closed(repo, "pilot_7b: it is a dry run")                 # it never opens the gate of the real stage
    repo.outcomes("replay_7b 3\n")
    assert dry("s22_first")[-1] == "DRY RUN FAILED"


# ---- gate ----

def closed(repo: Repo, *reasons: str) -> None:
    calls = repo.text("calls.txt")
    done = repo.times()
    lines = [line for line in done.stdout.splitlines() if line.startswith("GATE")]
    assert done.returncode == 1, done.stdout
    assert lines and all(line.startswith("GATE CLOSED: ") for line in lines), done.stdout
    for reason in reasons:
        assert any(line.startswith(f"GATE CLOSED: {reason}") for line in lines), (reason, lines)
    assert not repo.runs("s22_times").exists() and repo.text("calls.txt") == calls


def write(run: Path, name: str, change) -> None:
    path = run.with_name(run.name + name) if name.startswith(".") else run / name
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(change(gzip.decompress(path.read_bytes()).decode()).encode()))
    else:
        path.write_text(change(path.read_text()))


def meta(run: Path, **changes) -> None:
    write(run, "meta.json", lambda text: json.dumps({**json.loads(text), **changes}))


CHANGES = {
    "another first line": (lambda run: write(run, "check.txt", lambda _: "PROBLEM\nNOTE x\n"), "check.txt begins with 'PROBLEM'"),
    "words behind OK": (lambda run: write(run, "check.txt", lambda _: "OK so far\n"), "check.txt begins with 'OK so far'"),
    "time limit": (lambda run: write(run, ".meta", lambda text: text.replace("exit=0", "exit=124")), "its meta file has exit=124"),
    "not ended": (lambda run: write(run, ".meta", lambda text: text.split("end=")[0]), "it did not end"),
    "no check.txt": (lambda run: (run / "check.txt").unlink(), "there is no check.txt"),
    "another commit": (lambda run: meta(run, commit="0" * 40), f"it ran with commit {'0' * 40} and not with "),
    "a dry run": (lambda run: meta(run, dry_run=True), "it is a dry run"),
    "one process": (lambda run: meta(run, processes={"main_pid": 101, "target_pid": 101}), "the target did not run in a process of its own"),
    "no process named": (lambda run: meta(run, processes=None), "the target did not run in a process of its own"),
    "no meta.json": (lambda run: (run / "meta.json").unlink(), "meta.json cannot be read"),
    "a missing row": (lambda run: write(run, "timing.csv.gz", lambda text: text[:text.rstrip("\n").rindex("\n") + 1]), "timing.csv.gz: "),
    "a time that is no number": (lambda run: write(run, "timing.csv.gz", lambda text: text.replace("1.5", "nan", 1)), "timing.csv.gz holds a number that"),
    "a cut file": (lambda run: (run / "timing.csv.gz").write_bytes((run / "timing.csv.gz").read_bytes()[:-20]), "timing.csv.gz cannot be read"),
    "no plain check": (lambda run: (run / "plain.csv.gz").unlink(), "plain.csv.gz cannot be read"),
    "no states": (lambda run: (run / "states.csv").unlink(), "states.csv cannot be read"),
    "states of one prompt": (lambda run: write(run, "states.csv", lambda text: "\n".join(text.splitlines()[:10])), "states.csv: "),
    "states that are not finite": (lambda run: write(run, "states.csv", lambda text: text.replace("0.5", "nan", 1)), "states.csv holds a number that"),
    "nothing at all": (lambda run: (shutil.rmtree(run), run.with_name(run.name + ".meta").unlink(), run.with_name(run.name + ".log").unlink()),
                       "there is no output of it"),
}


def check_gate(folder: Path, changes, *edits) -> None:
    repo = Repo(folder, *edits)
    repo.outcomes("replay_7b 3\nreplay_14b 3\nreplay_32b 124\n")  # the gate does not look at them
    repo.first()
    done = repo.times()
    assert done.returncode == 0 and "\nGATE OPEN\n" in done.stdout and done.stdout.count(" exit=0") == 3, done.stdout
    shutil.rmtree(repo.folder / "results/s22/s22_times")
    good = repo.runs()
    shutil.copytree(good, folder / "kept")
    for number, name in enumerate(changes):
        change, reason = CHANGES[name]
        tag = s22.PILOTS[number % 2]
        change(good / tag)
        closed(repo, f"{tag}: {reason}")
        shutil.rmtree(good)
        shutil.copytree(folder / "kept", good)


def test_gate(tmp_path):
    check_gate(tmp_path / "a", CHANGES)


@pytest.mark.parametrize("name, edit", [
    ("another first line", ("s22/gate_s22.py", "    if first != wanted:\n", "    if not first:\n")),
    ("time limit", ("s22/gate_s22.py", 'problems = [] if code == "0" else', "problems = [] if code else")),
    ("another commit", ("s22/gate_s22.py", 'elif meta.get("commit") != commit:', "elif False:")),
    ("one process", ("s22/gate_s22.py", 'processes["target_pid"] == processes.get("main_pid")', "False")),
    ("a missing row", ("s22/gate_s22.py", 'problems += [f"{name}: {text}"', 'problems += [f"{name}: {text}" * 0')),
    ("a time that is no number", ("s22/gate_s22.py", "not math.isfinite(float(row[column]))", "False")),
    ("a dry run", ("s22/gate_s22.py", 'if meta.get("dry_run") is not dry_run:', "if False:"))])
def test_a_gate_without_a_condition_is_seen(tmp_path, name, edit):
    rejects(check_gate, tmp_path / "a", [name], edit)


def without_answer(repo: Repo, done) -> None:
    """Each try is named, and the end cannot be taken for a closed gate."""
    lines = done.stdout.splitlines()
    assert done.returncode == 1 and not repo.runs("s22_times").exists(), done.stdout
    assert [line.split(" (")[0] for line in lines if line.startswith("GATE: ")] == [
        "GATE: no answer in try 1 of 3", "GATE: try 2 of 3", "GATE: no answer in try 2 of 3", "GATE: try 3 of 3", "GATE: no answer in try 3 of 3"]
    assert lines[-1].startswith("GATE WITHOUT ANSWER: ") and lines[-1].endswith(f"bash {SUBMIT} s22_times")
    assert not any(line.startswith("GATE CLOSED") for line in lines)


@pytest.mark.parametrize("program", ["exit 0", "echo GATE OPEN; exit 1", "echo 'module: command not found' >&2; exit 127"])
def test_a_gate_that_never_gives_an_answer_starts_nothing(tmp_path, program):
    repo = Repo(tmp_path / "r")
    repo.first()
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(f"#!/bin/bash\n{program}\n")
    without_answer(repo, repo.times())


def check_tries(folder: Path, *edits) -> None:
    """Again only if there was no answer, and at most three times, with a pause between. A closed gate is an answer."""
    def job(silent: int):
        (repo.folder / "results/SILENT").write_text(str(silent))
        for name in ("gate.txt", "limits.txt"):
            (repo.folder / "results" / name).unlink(missing_ok=True)
        shutil.rmtree(repo.folder / "results/s22/s22_times", ignore_errors=True)
        done = repo.times()
        return done, len(repo.text("gate.txt").splitlines()), repo.text("limits.txt").splitlines().count("20 0")
    repo = Repo(folder, *edits)
    repo.first()
    for silent in (0, 1, 2):
        done, calls, pauses = job(silent)
        assert (done.returncode, calls, pauses) == (0, silent + 1, silent) and "\nGATE OPEN\n" in done.stdout, (silent, calls, pauses, done.stdout)
        assert done.stdout.count(" exit=0") == 3
    done, calls, pauses = job(9)
    assert (calls, pauses) == (3, 2), calls
    without_answer(repo, done)
    (repo.runs() / "pilot_7b/check.txt").write_text("PROBLEM\n")
    for silent in (0, 1):
        done, calls, _ = job(silent)
        assert (done.returncode, calls) == (1, silent + 1) and not repo.runs("s22_times").exists(), (silent, calls)
        assert "\nGATE CLOSED: pilot_7b: check.txt begins with 'PROBLEM'\n" in done.stdout and "GATE WITHOUT ANSWER" not in done.stdout


def test_the_gate_is_asked_again_only_if_it_gave_no_answer(tmp_path):
    check_tries(tmp_path / "a")
    tries = "for TRY in 1 2 3; do"
    rejects(check_tries, tmp_path / "b", ("s22/run_gated.sh", tries, "for TRY in 1; do"))
    rejects(check_tries, tmp_path / "c", ("s22/run_gated.sh", "sleep 20; ", ""))
    rejects(check_tries, tmp_path / "d", ("s22/run_gated.sh", "*$'\\n'\"GATE CLOSED: \"*)", "none)"))
    rejects(check_tries, tmp_path / "e", ("s22/run_gated.sh", "*$'\\n'\"GATE CLOSED: \"*)", "*\"GATE CLOSED: \"*)"))


# ---- submission ----

def test_submit_dry_run(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash(SUBMIT, "--dry-run")
    lines = done.stdout.splitlines()
    assert done.returncode == 0 and len(lines) == 4 and all(line.startswith("sbatch ") for line in lines)
    assert [line for line in lines if "--dependency=afterany:JOB_OF_s22_first" in line and "run_gated.sh" in line] == lines[1:]
    assert not repo.text("sbatch.txt") and not (repo.folder / "results/s22").exists()


def test_submit(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash(SUBMIT)
    assert done.returncode == 0 and "submitted: 4 jobs" in done.stdout and "package_s22.sh" in done.stdout.splitlines()[-1]
    jobs = repo.submitted()
    assert [option(job, "dependency") for job in jobs] == [None] + ["afterany:701"] * 3
    assert all("--no-requeue" in job for job in jobs) and len(repo.text("preflight.txt").splitlines()) == 1


@pytest.mark.parametrize("case, reason", [
    ("changed", "the worktree is changed"), ("untracked", "the worktree is changed"), ("preflight", "preflight failed"),
    ("words", "usage:"), ("two words", "usage:"), ("no such run", "there is no run"), ("elsewhere", "but this script is in"),
    ("unset", "AUCSPEC_REPO is not set"), ("queue", "jobs of s22_times are in the queue"), ("no queue", "squeue failed"),
    ("no git", "git status failed"), ("gate", "the gate is not open"), ("silent gate", "If not, once more")])
def test_submit_refuses_and_says_what_to_do(tmp_path, case, reason):
    repo = Repo(tmp_path / "r")
    words, env = {"words": ["s22_other"], "two words": ["s22_first", "s22_times"], "no such run": ["times_7b_job9"], "gate": ["s22_times"],
                  "silent gate": ["s22_times"]}.get(case, []), {}
    if case == "changed":
        (repo.folder / "scripts/s19/open_answer.py").write_text("")
    elif case == "untracked":
        (repo.folder / "scripts/more.py").write_text("")
    elif case == "no git":
        shutil.rmtree(repo.folder / ".git")
        env["GIT_CEILING_DIRECTORIES"] = str(tmp_path)
    elif case == "silent gate":
        repo.first()
        (repo.folder / "results/SILENT").write_text("1")
    env |= {"preflight": {"PREFLIGHT": "FAILED"}, "elsewhere": {"AUCSPEC_REPO": str(tmp_path)}, "unset": {"AUCSPEC_REPO": ""},
            "queue": {"IN_QUEUE": r"33 other\n34 s22_times_2"}, "no queue": {"IN_QUEUE": "broken"}}.get(case, {})
    done = repo.bash(SUBMIT, *words, **env)
    assert done.returncode != 0 and reason in done.stderr and not repo.submitted(), done.stderr
    assert re.search(r"please|usage:", done.stderr, re.I), done.stderr
    if case == "silent gate":
        assert repo.bash(SUBMIT, "s22_times").returncode == 0


def commands(done) -> list[str]:
    """The lines to copy into the shell."""
    assert done.returncode == 1 and "rm " not in done.stderr, done.stderr
    return [line for line in done.stderr.splitlines() if line.startswith(("mv ", "mkdir "))]


def test_a_refused_first_job_leaves_nothing(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash(SUBMIT, REFUSE="701")
    assert commands(done) == [] and "give the same command again" in done.stderr and not (repo.folder / "results/s22/s22_first").exists()
    assert repo.bash(SUBMIT).returncode == 0


def check_refused_times(folder: Path, *edits) -> None:
    """The first stage goes on, and the named command brings the rest behind it."""
    repo = Repo(folder, *edits)
    done = repo.bash(SUBMIT, REFUSE="703")
    assert commands(done) == [] and repo.text("scancel.txt") == "702\n" and "sbatch refused job 2 of s22_times" in done.stderr
    assert done.stderr.splitlines()[-1].endswith(f"please give: bash {SUBMIT} s22_times")
    queue = r"701 s22_first_1\n9 other"
    assert repo.bash(SUBMIT, IN_QUEUE=queue).returncode == 1     # not everything again
    done = repo.bash(SUBMIT, "s22_times", IN_QUEUE=queue)
    assert done.returncode == 0, done.stderr
    assert [option(job, "dependency") for job in repo.submitted()] == [None, "afterany:701"] + ["afterany:701"] * 3 and not repo.text("gate.txt")


def test_the_way_back_after_a_refused_timing_job(tmp_path):
    check_refused_times(tmp_path / "a")
    rejects(check_refused_times, tmp_path / "b", ("s22/submit_s22.sh", "scancel $DONE &&", "false &&"))
    rejects(check_refused_times, tmp_path / "c", ("s22/submit_s22.sh", "--dependency=afterany:$FIRST_ID", ""))


def test_a_timing_job_that_had_begun_leaves_a_folder_and_a_command(tmp_path):
    repo = Repo(tmp_path / "r")
    done = repo.bash(SUBMIT, REFUSE="703", START="702")
    (command,) = commands(done)
    assert re.fullmatch(r"mv results/s22/s22_times results/s22/old_\d+_\d+_s22_times", command)
    done = repo.bash(SUBMIT, "s22_times", IN_QUEUE="701 s22_first_1")
    assert len(commands(done)) == 1 and "there is output already" in done.stderr
    assert repo.bash("-c", command).returncode == 0
    assert repo.bash(SUBMIT, "s22_times", IN_QUEUE="701 s22_first_1").returncode == 0
    assert (repo.folder / command.split()[-1] / "jobs/s22_times_1_702.out").read_text() == "started\n"


def check_results_stay(folder: Path, *edits) -> None:
    """No command is offered that takes a stage with a good run away."""
    repo = Repo(folder, *edits)
    repo.first()
    done = repo.bash(SUBMIT)
    assert commands(done) == [] and "please keep it" in done.stderr and not repo.submitted()


def test_no_command_for_a_stage_with_results(tmp_path):
    check_results_stay(tmp_path / "a")
    rejects(check_results_stay, tmp_path / "b", ("s22/submit_s22.sh", "grep -qsx exit=0", "false"))


@pytest.mark.parametrize("tag, gpus", [("replay_32b", "1"), ("pilot_32b", "2"), ("times_32b_job2", "2"), ("times_7b_job3", "1")])
def test_one_run_again(tmp_path, tag, gpus):
    repo, _ = go(tmp_path / "r", f"{tag} 1\n")
    repo.outcomes("")
    if tag == "pilot_32b":                                    # then the timing had not begun, and goes after the pilot
        assert not repo.runs("s22_times").exists()
    done = repo.bash(SUBMIT, tag)
    make, move = commands(done)
    assert repo.bash("-c", f"{make}\n{move}").returncode == 0
    done = repo.bash(SUBMIT, tag)
    assert done.returncode == 0, done.stderr
    job = repo.submitted()[-1]
    assert (option(job, "gres"), option(job, "dependency"), len(repo.submitted())) == (f"gpu:{gpus}", None, 5)
    assert repo.text("preflight.txt").splitlines()[-1].endswith(f"--run {tag}")
    assert f"{tag} exit=0" in repo.start(job, 705)
    old = repo.folder / make.split()[1]
    assert sorted(path.name for path in old.iterdir()) == [tag, f"{tag}.log", f"{tag}.meta"]
    code, lines = package(repo)
    missing = 9 if tag == "pilot_32b" else 0
    assert code == 0 and f"runs: {14 - missing} good, 0 failed, 0 did not end, {missing} missing" in lines, lines


# ---- fetch ----

class Hub:
    """fetch_heads.sh with a table of small files, which curl reads from a folder in the place of the five repositories."""

    def __init__(self, folder: Path, *edits) -> None:
        self.repo, self.hub, self.heads = Repo(folder / "repo", *edits), folder / "hub", folder / "heads"
        rows = ["# a comment"]
        for name, head in s22.HEADS.items():
            place = self.hub / head.repository / "resolve" / head.revision
            place.mkdir(parents=True)
            files = {"config.json": f"config of {name}".encode(), "model.safetensors": (name * 5000).encode()}
            for file, data in files.items():
                (place / file).write_bytes(data)
            rows.append("\t".join([name, head.target, head.repository, head.revision, str(len(files["model.safetensors"])),
                                   *(hashlib.sha256(files[file]).hexdigest() for file in ("model.safetensors", "config.json"))]))
        (self.repo.folder / "scripts/s22/heads.txt").write_text("\n".join(rows) + "\n")

    def file(self, name: str) -> Path:
        return self.hub / s22.HEADS[name].repository / "resolve" / s22.HEADS[name].revision / "model.safetensors"

    def fetch(self) -> tuple[int, list[str]]:
        done = self.repo.bash("scripts/s22/fetch_heads.sh", S22_HEADS=str(self.heads), S22_HUB=self.hub.as_uri())
        lines = done.stdout.splitlines()
        assert (done.returncode, lines[-1].split(".")[0]) in ((0, "HEADS COMPLETE"), (1, "HEADS NOT COMPLETE")), done.stdout + done.stderr
        return done.returncode, lines


def test_fetch(tmp_path):
    hub = Hub(tmp_path)
    assert hub.fetch()[0] == 0
    for name in s22.HEADS:
        assert sorted(path.name for path in (hub.heads / name).iterdir()) == ["config.json", "model.safetensors"]
        assert (hub.heads / name / "model.safetensors").read_bytes() == hub.file(name).read_bytes()
    shutil.rmtree(hub.hub)                                    # nothing is loaded a second time
    assert hub.fetch()[0] == 0


def check_broken(folder: Path, *edits) -> None:
    hub = Hub(folder, *edits)
    place = hub.heads / "14b_a"
    place.mkdir(parents=True)
    part = place / "model.safetensors.partial"
    part.write_bytes(b"14b_a" * 700)
    assert hub.fetch()[0] == 0                                # it goes on
    # a part that is wrong is removed, so that the second call begins anew
    for wrong in (b"wrong" * 700, b"wrong" * 9000):
        (place / "model.safetensors").unlink()
        part.write_bytes(wrong)
        code, lines = hub.fetch()
        if code:
            assert "Please give the same command again" in lines[-1] and not (place / "model.safetensors").exists()
            assert hub.fetch()[0] == 0
        assert (place / "model.safetensors").read_bytes() == b"14b_a" * 5000


def test_fetch_goes_on_with_a_broken_download(tmp_path):
    check_broken(tmp_path / "a")
    rejects(check_broken, tmp_path / "b", ("s22/fetch_heads.sh", 'rm -f "$part"; echo "another', 'echo "another'))


@pytest.mark.parametrize("data", [b"7b_a" * 4999, b"7b_x" * 5000, b"7b_a" * 5001])
def test_fetch_takes_no_other_file(tmp_path, data):
    hub = Hub(tmp_path)
    hub.file("7b_a").write_bytes(data)
    code, lines = hub.fetch()
    assert code == 1 and sum(line.endswith(": complete") for line in lines) == 4 and any(line.startswith("!! 7b_a model") for line in lines)
    assert not (hub.heads / "7b_a/model.safetensors").exists()


def test_fetch_without_a_hub(tmp_path):
    hub = Hub(tmp_path)
    shutil.rmtree(hub.hub)
    code, lines = hub.fetch()
    assert code == 1 and sum("of 20000 bytes were loaded" in line or "of 25000 bytes were loaded" in line for line in lines) == 5


def test_preflight_knows_a_head_that_is_not_the_named_one(tmp_path, monkeypatch):
    hub = Hub(tmp_path)
    assert hub.fetch()[0] == 0
    monkeypatch.setattr(s22, "KIT_DIR", hub.repo.folder / "scripts/s22")
    monkeypatch.setattr(s22, "HEADS", s22._heads())
    monkeypatch.setenv("S22_HEADS", str(hub.heads))
    assert preflight.head_problems() == []
    path = hub.heads / "32b_a/model.safetensors"
    path.write_bytes(path.read_bytes()[:-1] + b"x")           # the same size
    (hub.heads / "7b_b/model.safetensors").write_bytes(b"")
    (hub.heads / "7b_a/config.json").unlink()
    found = preflight.head_problems()
    assert len(found) == 4 and "is missing" in found[0] and "sha256" in found[1] and "0 bytes" in found[2] and "fetch_heads.sh" in found[-1]


# ---- preflight ----

def test_preflight_finds_the_runs_by_their_names(tmp_path):
    repo, _ = go(tmp_path / "r")
    results = repo.folder / "results/s22"
    assert len(preflight.output_problems(list(s22.STAGES), None, results)) == 14
    assert len(preflight.output_problems(["s22_times"], "times_7b_job1", results)) == 1
    shutil.rmtree(repo.runs("s22_times") / "times_7b_job1")
    for end in (".log", ".meta"):                             # what is left of a run counts too
        assert len(preflight.output_problems(["s22_times"], "times_7b_job1", results)) == 1
        (repo.runs("s22_times") / f"times_7b_job1{end}").unlink()
    assert preflight.output_problems(["s22_times"], "times_7b_job1", results) == []
    assert preflight.output_problems(list(s22.STAGES), None, tmp_path / "none") == []
    (tmp_path / "other/packages").mkdir(parents=True)
    (tmp_path / "other/packages/s22_first.tar.gz").write_text("")
    (found,) = preflight.output_problems(list(s22.STAGES), None, tmp_path / "other")
    assert "mv " in found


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
    monkeypatch.setattr(preflight, "output_problems", lambda stages, tag: [f"{stages} {tag}"])
    monkeypatch.setenv("S22_HEADS", "/nowhere")
    monkeypatch.setattr(preflight, "VERSIONS", {"torch": ("2.7.1",), "transformers": ("0",)})
    assert preflight.main([]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("!! transformers is ") and lines[1] == "!! 32B asked" and lines[-1] == "PREFLIGHT FAILED"
    assert lines[2:7] == [f"!! head {name}: /nowhere/{name}/config.json is missing" for name in s22.HEADS] and len(lines) == 10
    assert lines[-2] == "!! ['s22_first', 's22_times'] None"
    monkeypatch.setattr(preflight, "output_problems", lambda stages, tag: [])
    monkeypatch.setattr(preflight, "head_problems", lambda: [])
    monkeypatch.setattr(preflight, "VERSIONS", {"torch": ("2.7.1",), "transformers": ("4.51.3",)})
    monkeypatch.setattr(before, "weights_problems", lambda needs_32b: [])
    assert preflight.main(["--run", "times_7b_job1"]) == 0 and capsys.readouterr().out.splitlines()[-1] == "PREFLIGHT OK"


@pytest.mark.parametrize("torch, transformers, wrong", [
    ("2.7.1a0+gite2d141d", "4.51.3", []),  # the versions that the cluster reports
    ("2.7.1", "4.51.3", []),
    ("2.7.1+cu126", "4.51.3", []),
    ("2.7.0a0+gite2d141d", "4.51.3", ["torch is 2.7.0a0+gite2d141d, 2.7.1 or 2.7.1a0 expected"]),
    ("2.7.10", "4.51.3", ["torch is 2.7.10, 2.7.1 or 2.7.1a0 expected"]),
    ("2.7.1a0+gite2d141d", "4.52.0", ["transformers is 4.52.0, 4.51.3 expected"]),
])
def test_versions(monkeypatch, torch, transformers, wrong):
    monkeypatch.setattr(preflight.importlib.metadata, "version", {"torch": torch, "transformers": transformers}.__getitem__)
    assert preflight.version_problems() == wrong


def test_recorded_answers(tmp_path):
    assert preflight.answer_problems() == []
    for target in s22.ANSWERS_SHA256:
        assert (s22.ANSWERS_DIR / f"answers_{target}.csv").read_text().splitlines()[0] == "prompt,prompt_tokens,token_ids"
    path = tmp_path / "answers_7b.csv"
    path.write_text((s22.ANSWERS_DIR / "answers_7b.csv").read_text().replace("1", "2", 1))
    with pytest.raises(ValueError, match="sha256"):
        s22.recorded_answers("7b", tmp_path)


# ---- packages ----

def test_package_names_what_is_not_good_and_packs_the_rest(tmp_path):
    repo = Repo(tmp_path / "r")
    repo.outcomes("replay_7b 124\n")
    repo.first()
    runs = repo.runs()
    write(runs / "pilot_7b", ".meta", lambda text: text.split("end=")[0])                 # the job was stopped
    write(runs / "pilot_32b", ".meta", lambda text: text.replace("exit=0", "exit=1"))     # OK in check.txt, and an error behind it
    for path in s21.output_of(runs / "replay_14b"):
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    (runs / "strange").mkdir()
    code, lines = package(repo)
    assert code == 0 and lines[-1] == "PACKAGE OK" and "runs: 1 good, 2 failed, 1 did not end, 10 missing" in lines, lines
    for line in ("s22_first pilot_7b: exit=none, check.txt: OK", "!! s22_first pilot_7b: did not end", "!! s22_first pilot_32b: failed",
                 "!! s22_first replay_14b: missing", "s22_times: no output, so no package",
                 "!! s22_first strange: this run is in no list; it is packed too"):
        assert line in lines, line
    packages_hold_everything(repo, ["s22_first"])


def test_package_without_output_or_without_python(tmp_path):
    repo = Repo(tmp_path / "r")
    code, lines = package(repo)
    assert code == 2 and lines[-1] == "NOTHING TO PACK" and "please send the output of squeue --me" in lines[-2]
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text("#!/bin/bash\nexit 1\n")
    code, lines = package(repo)
    assert code == 1 and lines[-1] == "PACKAGE FAILED" and lines[0].startswith("Please send this output")


# ---- the text of the kit ----

def test_words_and_signs():
    files = [path for path in KIT.rglob("*") if path.is_file() and path.suffix != ".pyc"]
    for path in files:
        assert path.suffix in (".sh", ".py", ".md", ".txt", ".csv"), path
        text = path.read_text(encoding="utf-8")
        assert not re.search("[\u2013\u2014]", text), path
        assert not re.search("/" + "Users/|/" + "home/", text), path
        assert path.suffix != ".py" or max(map(len, text.splitlines()), default=0) <= 160, path
    text = (KIT / "README.md").read_text(encoding="utf-8")
    for name in re.findall(r"scripts/s\d+/[\w./]+\.(?:sh|py|txt)", text):
        assert (REPO / name).exists(), name
    for stage, spec in s22.STAGES.items():
        assert re.search(rf"^\| `{stage}` \| {len(spec.lists)} jobs?, {spec.gpus} GPUs.*\| {seconds(spec.time) // 60} min \|", text, re.M), stage
    assert f"{sum(head.size for head in s22.HEADS.values()) / 1e9:.1f} GB" in text
