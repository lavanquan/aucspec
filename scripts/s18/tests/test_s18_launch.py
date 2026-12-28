"""Tests of the lists, the launcher, the submit, package and preflight scripts. bash with stand-ins, no GPU.

Each condition that is tested is also taken out of the script once (edited), and the check of the test must then fail."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_s18_ordinary import FORBIDDEN, KIT, mutant, rejects  # noqa: E402

import s18_common as sc  # noqa: E402


# ---- lists ----

def check_lists(module) -> None:
    lists = module.job_lists()
    main = [line for k in module.MAIN_JOBS for line in lists[f"ordinary_{k}.txt"]]
    assert len({line.tag for line in main}) == 35
    assert all(len(lists[f"ordinary_{k}.txt"]) == 7 for k in module.MAIN_JOBS)
    cells = Counter(line.tag.rsplit("_s", 1)[0] for line in main)
    assert set(cells.values()) == {5} and len(cells) == 7
    assert {line.devices for line in main} == {"0", "2", "4", "6"}
    assert len({line.slot for line in main if line.tag.startswith("ordinary_natural_n128")}) > 1
    first = lists["first.txt"]
    assert [line.tag for line in first] == ["ordinary_natural_n128_s5200", "ordinary_fixed96_n64_s4010", "timing_7b", "timing_14b"]
    assert [line.devices for line in first] == ["0", "0", "2,3", "4,5"]
    assert lists["timing.txt"] == first[2:]


def test_lists():
    check_lists(sc)
    rejects(check_lists, mutant("s18_common", ("slot = (place + job) % len(SLOT_DEVICES)", "slot = place % len(SLOT_DEVICES)")))


def test_seeds_of_a_job():
    assert [run.tag for run in sc.main_runs(3)] == [
        "ordinary_natural_n128_s5203", "ordinary_fixed96_n128_s4023", "ordinary_natural_n64_s5203", "ordinary_fixed96_n64_s4013",
        "ordinary_natural_n40_s5203", "ordinary_natural_n16_s5203", "ordinary_natural_n8_s5203"]
    assert [line.slot for line in sc.main_lines(3)] == [3, 0, 1, 2, 3, 0, 1]


def test_list_files_equal_the_function(tmp_path):
    assert sc.lists_problems() == []
    shutil.copytree(sc.LISTS_DIR, tmp_path / "lists")
    changed = tmp_path / "lists" / "ordinary_1.txt"
    changed.write_text(changed.read_text().replace("5201", "5202", 1))
    (tmp_path / "lists" / "more.txt").write_text("")
    assert len(sc.lists_problems(tmp_path / "lists")) == 2


# ---- a repository with stand-ins ----

ENVIRONMENT = r"""#!/bin/bash
# stand-in of scripts/s8/python_env_s8.sh: notes the call; the outcome is chosen by the file FAKE in the repository
echo "$ROCR_VISIBLE_DEVICES|$VLLM_USE_V1|$VLLM_ENABLE_V1_MULTIPROCESSING|$*" >> "$AUCSPEC_REPO/results/calls.txt"
case "$1" in *preflight.py) echo "PREFLIGHT ${PREFLIGHT:-OK}"; [ "${PREFLIGHT:-OK}" = OK ]; exit ;; esac
out=${@: -1}
rc=0; line=OK
while read -r word code; do case "$*" in *"$word"*) rc=$code ;; esac; done < "$AUCSPEC_REPO/results/FAKE"
[ "$rc" = 3 ] && line=PROBLEM
[ "$rc" = silent ] && exit 0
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
        for name in ("scripts/s18", "scripts/s8", "results", "bin"):
            (folder / name).mkdir(parents=True)
        for name in ("run_slots.sh", "submit_s18.sh", "package_s18.sh"):
            text = (KIT / name).read_text()
            if edit and edit[0] == name:
                assert text.count(edit[1]) == 1, edit
                text = text.replace(edit[1], edit[2])
            (folder / "scripts/s18" / name).write_text(text)
        shutil.copytree(sc.LISTS_DIR, folder / "scripts/s18/lists")
        (folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT)
        for name, text in (("timeout", TIMEOUT), ("sbatch", SBATCH)):
            (folder / "bin" / name).write_text(text)
            (folder / "bin" / name).chmod(0o755)
        self.git("init", "-q")
        self.git("add", "scripts", "bin")
        self.git("-c", "user.name=t", "-c", "user.email=t", "commit", "-q", "-m", "start")
        self.outcomes("")

    def git(self, *words):
        subprocess.run(["git", *words], cwd=self.folder, check=True, capture_output=True)

    def outcomes(self, text: str) -> None:
        (self.folder / "results/FAKE").write_text(text)

    def bash(self, *words, **env):
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "VLLM", "AUCSPEC"))}
        return subprocess.run(["bash", *words], cwd=self.folder, capture_output=True, text=True, env={
            **inherited, "PATH": f"{self.folder / 'bin'}:{os.environ['PATH']}", "AUCSPEC_REPO": str(self.folder), **env})

    def launch(self, name: str, stage: str = "s18_ordinary") -> dict[str, str]:
        done = self.bash("scripts/s18/run_slots.sh", f"results/s18/{stage}", f"scripts/s18/lists/{name}")
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert lines[-1] == "=== S18_SLOTS_DONE ==="
        self.output = done.stdout + done.stderr
        return dict(line.split(" exit=") for line in lines[1:-1])

    def text(self, name: str) -> str:
        path = self.folder / "results" / name
        return path.read_text() if path.exists() else ""


# ---- launcher ----

def test_launcher(tmp_path):
    repo = Repo(tmp_path / "repo")
    codes = repo.launch("ordinary_1.txt")
    assert codes == {run.tag: "0" for run in sc.main_runs(1)}
    calls = [line.split("|") for line in repo.text("calls.txt").splitlines()]
    assert {(d, a, b) for d, a, b, _ in calls} == {(d, "1", "0") for d in "0246"}
    for line in sc.main_lines(1):
        want = f"{line.script} {line.arguments} --out-dir results/s18/s18_ordinary/runs/{line.tag}"
        assert [c for c in calls if c[3] == want and c[0] == line.devices], want
    meta = dict(row.split("=", 1) for row in repo.text("s18/s18_ordinary/runs/ordinary_natural_n128_s5201.meta").splitlines())
    assert list(meta) == ["tag", "job", "slot", "devices", "node", "start", "end", "exit"]
    assert (meta["slot"], meta["devices"], meta["exit"]) == ("1", "2", "0")
    assert set(repo.text("limits.txt").splitlines()) == {"timeout 900"}
    assert not [word for word in FORBIDDEN if word in repo.output]


def check_start(tmp_path, edit=None) -> None:
    """A job that is stopped leaves the start of its run, and no end."""
    repo = Repo(tmp_path, edit)
    repo.launch("timing_32b.txt", "s18_32b")
    during = dict(row.split("=", 1) for row in repo.text("s18/s18_32b/runs/timing_32b/meta_during_the_run").splitlines())
    after = dict(row.split("=", 1) for row in repo.text("s18/s18_32b/runs/timing_32b.meta").splitlines())
    assert list(during) == ["tag", "job", "slot", "devices", "node", "start"]
    assert during["start"].isdigit() and during.items() <= after.items() and after["exit"] == "0"


def test_the_start_is_written_before_the_run(tmp_path):
    check_start(tmp_path / "a")
    with pytest.raises(AssertionError):
        check_start(tmp_path / "b", ("run_slots.sh", '"$start" > "$out.meta"', '"$start" > /dev/null'))


def test_tags_of_the_launcher_and_limits(tmp_path):
    repo = Repo(tmp_path / "repo")
    assert set(repo.launch("first.txt", "s18_first")) == {line.tag for line in sc.job_lists()["first.txt"]}
    assert Counter(repo.text("limits.txt").split()) == {"timeout": 4, "900": 2, "2700": 2}
    assert repo.launch("timing_32b.txt", "s18_32b") == {"timing_32b": "0"}


def check_existing(tmp_path, edit=None) -> None:
    repo = Repo(tmp_path, edit)
    kept = repo.folder / "results/s18/s18_ordinary/runs/ordinary_natural_n8_s5201"
    kept.mkdir(parents=True)
    (kept / "check.txt").write_text("from an earlier job\n")
    codes = repo.launch("ordinary_1.txt")
    assert codes["ordinary_natural_n8_s5201"] == "97"
    assert (kept / "check.txt").read_text() == "from an earlier job\n"
    assert not kept.with_name(kept.name + ".meta").exists()
    assert sorted(codes.values()) == ["0"] * 6 + ["97"]


def test_an_existing_folder_is_not_touched(tmp_path):
    check_existing(tmp_path / "a")
    with pytest.raises(AssertionError):
        check_existing(tmp_path / "b", ("run_slots.sh", 'if [ -e "$out" ] || [ -e "$out.log" ]; then echo "$tag exit=97"; continue; fi\n'
                                        '    mkdir "$out"', 'mkdir -p "$out"'))


WAIT_FOR_FAILURES = """
# a run waits until the launcher has recorded as many failed runs of the job as the case names
wait_for(){ for _ in $(seq 600); do [ "$(cat "$AUCSPEC_REPO"/results/s18/s18_ordinary/jobs/failed_*.txt | wc -l)" -ge "$1" ] && return; sleep 0.05; done; exit 9; }
case "$*" in
  *"fixed96 --clients 64"*) ;;                                      # slot 0, its only run: fails first
  *"natural --clients 128"*) wait_for 1 ;;                          # slot 1: fails second
  *"fixed96 --clients 128"*|*"natural --clients 64"*) wait_for 2 ;; # slots 2 and 3: under way during both failures
esac
"""


def check_stop(tmp_path, edit=None) -> None:
    repo = Repo(tmp_path, edit)
    # job 1: the first runs of slots 0 and 1 fail, one after the other. Slots 1, 2 and 3 have a second run each. All three
    # come to it when both failures are recorded, whatever the speed of the machine, and none is started.
    repo.outcomes("4011 124\nnatural_128 3\n")
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(ENVIRONMENT.replace(
        'case "$1" in *preflight', WAIT_FOR_FAILURES + 'case "$1" in *preflight').replace(
        'while read -r word code; do case "$*"', 'while read -r word code; do word=${word/_/ --clients }; case "$*"'))
    codes = repo.launch("ordinary_1.txt")
    assert (codes["ordinary_fixed96_n64_s4011"], codes["ordinary_natural_n128_s5201"]) == ("124", "3")
    later = [codes[t] for t in ("ordinary_natural_n40_s5201", "ordinary_natural_n16_s5201", "ordinary_natural_n8_s5201")]
    assert later == ["96"] * 3
    assert (codes["ordinary_natural_n64_s5201"], codes["ordinary_fixed96_n128_s4021"]) == ("0", "0")  # they ran already
    assert not (repo.folder / "results/s18/s18_ordinary/runs/ordinary_natural_n8_s5201").exists()


def test_two_failures_stop_a_main_job(tmp_path):
    check_stop(tmp_path / "a")
    with pytest.raises(AssertionError):
        check_stop(tmp_path / "b", ("run_slots.sh", "ordinary_*) STOP_AFTER=2 ;;", "ordinary_*) STOP_AFTER=0 ;;"))
    with pytest.raises(AssertionError):
        check_stop(tmp_path / "c", ("run_slots.sh", "ordinary_*) STOP_AFTER=2 ;;", "ordinary_*) STOP_AFTER=3 ;;"))


def test_failures_do_not_stop_the_first_job(tmp_path):
    repo = Repo(tmp_path / "repo")
    repo.outcomes("7b 3\n14b 3\n5200 1\n")
    codes = repo.launch("first.txt", "s18_first")
    assert codes == {"ordinary_natural_n128_s5200": "1", "ordinary_fixed96_n64_s4010": "0", "timing_7b": "3", "timing_14b": "3"}


def test_a_run_without_ok_is_no_success(tmp_path):
    def check(folder, edit=None):
        repo = Repo(folder, edit)
        repo.outcomes("4010 silent\n")
        assert repo.launch("first.txt", "s18_first")["ordinary_fixed96_n64_s4010"] == "3"
    check(tmp_path / "a")
    with pytest.raises(AssertionError):
        check(tmp_path / "b", ("run_slots.sh", "!= OK ] && rc=3", "!= OK ] && true"))


# ---- submit ----

def pilots(repo: Repo, *first_lines) -> None:
    for run, line in zip(sc.PILOT_RUNS, first_lines):
        folder = repo.folder / "results/s18/s18_first/runs" / run.tag
        folder.mkdir(parents=True, exist_ok=True)
        if line is not None:
            (folder / "check.txt").write_text(line + "\n")


def submitted(repo: Repo, *words, **env):
    done = repo.bash("scripts/s18/submit_s18.sh", *words, **env)
    return done.returncode, repo.text("sbatch.txt").splitlines(), done.stderr


def test_submit_main_stage(tmp_path):
    repo = Repo(tmp_path / "repo")
    pilots(repo, "OK", "OK")
    code, jobs, err = submitted(repo, "s18_ordinary")
    assert code == 0, err
    assert len(jobs) == 5
    for k, job in enumerate(jobs, start=1):
        assert job.split() == ["--parsable", "--partition=gpu", "--account=pawsey1257-gpu", "--gres=gpu:8", "--dependency=singleton",
                               "--time=0:20:00", f"--job-name=s18_ordinary_{k}",
                               f"--output=results/s18/s18_ordinary/jobs/s18_ordinary_{k}_%j.out", "scripts/s18/run_slots.sh",
                               "results/s18/s18_ordinary", f"scripts/s18/lists/ordinary_{k}.txt"]
    code, jobs, _ = submitted(repo, "s18_ordinary", "3", "again")
    assert (code, len(jobs)) == (0, 6) and jobs[-1].endswith("ordinary_3.txt")
    assert repo.text("calls.txt").splitlines()[-1].endswith("--stage s18_ordinary --job 3 --again")


@pytest.mark.parametrize("stage,gres,time,name", [("s18_first", 8, "1:00:00", "first"), ("s18_timing", 8, "1:00:00", "timing"),
                                                  ("s18_32b", 3, "0:45:00", "timing_32b")])
def test_submit_other_stages(tmp_path, stage, gres, time, name):
    code, jobs, err = submitted(Repo(tmp_path / "repo"), stage)
    assert code == 0, err
    assert len(jobs) == 1 and f"--gres=gpu:{gres} " in jobs[0] and f"--time={time} " in jobs[0] and jobs[0].endswith(f"/{name}.txt")


PILOT_CHECK = ("submit_s18.sh", '!= OK ]; then\n      echo "!! $check', '= never ]; then\n      echo "!! $check')
TREE_CHECK = ("submit_s18.sh", 'if [ -n "$CHANGED" ]; then', "if false; then")
PREFLIGHT_CHECK = ("submit_s18.sh", 'echo "!! preflight failed; nothing submitted" >&2; exit 1;', "true;")


@pytest.mark.parametrize("name,edit", [("no pilot", PILOT_CHECK), ("one pilot", PILOT_CHECK), ("PROBLEM", PILOT_CHECK),
                                       ("tree", TREE_CHECK), ("new file", TREE_CHECK), ("preflight", PREFLIGHT_CHECK)])
def test_submit_refuses(tmp_path, name, edit):
    def check(folder, edit=None):
        repo, env = Repo(folder, edit), {}
        pilots(repo, "OK", {"one pilot": None, "PROBLEM": "PROBLEM"}.get(name, "OK"))
        if name == "no pilot":
            shutil.rmtree(repo.folder / "results/s18")
        if name == "tree":
            (repo.folder / "scripts/s18/run_slots.sh").open("a").write("# changed\n")
        if name == "new file":
            (repo.folder / "scripts/new.py").write_text("")
        if name == "preflight":
            env = {"PREFLIGHT": "FAILED"}
        code, jobs, err = submitted(repo, "s18_ordinary", **env)
        assert (code, jobs) == (1, [])
        assert "nothing submitted" in err
    check(tmp_path / "a")
    with pytest.raises(AssertionError):
        check(tmp_path / "b", edit)


@pytest.mark.parametrize("words", [(), ("other",), ("s18_ordinary", "6"), ("s18_first", "2"), ("s18_ordinary", "3", "x")])
def test_submit_refuses_wrong_words(tmp_path, words):
    code, jobs, _ = submitted(Repo(tmp_path / "repo"), *words)
    assert (code, jobs) == (2, [])


def test_submit_names_the_pilot_runs_of_the_kit():
    text = (KIT / "submit_s18.sh").read_text()
    assert f"for tag in {' '.join(run.tag for run in sc.PILOT_RUNS)}; do" in text


# ---- package ----

def test_package(tmp_path):
    repo = Repo(tmp_path / "repo")
    repo.launch("ordinary_2.txt")
    (repo.folder / "results/s18/s18_ordinary/jobs/s18_ordinary_2_1.out").write_text("x\n")
    done = repo.bash("scripts/s18/package_s18.sh", "s18_ordinary")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "results/s18/packages/s18_s18_ordinary.tar.gz: 7 run folders, 7 of them ended"
    archive = repo.folder / "results/s18/packages/s18_s18_ordinary.tar.gz"
    digest, name = archive.with_name(archive.name + ".sha256").read_text().split()
    assert (digest, name) == (hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    for end in ("/check.txt", ".log", ".meta"):
        assert f"s18_ordinary/runs/ordinary_natural_n8_s5202{end}" in names
    assert "s18_ordinary/jobs/s18_ordinary_2_1.out" in names
    before = archive.read_bytes()
    again = repo.bash("scripts/s18/package_s18.sh", "s18_ordinary")
    assert again.returncode == 1 and "not overwritten" in again.stderr and archive.read_bytes() == before
    assert repo.bash("scripts/s18/package_s18.sh", "s18_first").returncode == 1


def test_package_counts_a_stopped_run_as_not_ended(tmp_path):
    repo = Repo(tmp_path / "repo")
    repo.launch("timing_32b.txt", "s18_32b")
    meta = repo.folder / "results/s18/s18_32b/runs/timing_32b.meta"
    meta.write_text("".join(row + "\n" for row in meta.read_text().splitlines() if not row.startswith(("end=", "exit="))))
    done = repo.bash("scripts/s18/package_s18.sh", "s18_32b")
    assert done.stdout.strip().endswith("1 run folders, 0 of them ended")


# ---- preflight ----

def test_preflight_output_of_a_stage(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s18_preflight", KIT / "preflight.py")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    monkeypatch.setattr(sc, "REPO_ROOT", tmp_path)
    assert preflight.output_problems("s18_ordinary", None) == []
    (tmp_path / "results/s18/s18_ordinary/runs/ordinary_natural_n8_s5202").mkdir(parents=True)
    assert len(preflight.output_problems("s18_ordinary", None)) == 1
    assert len(preflight.output_problems("s18_ordinary", 2)) == 1
    assert preflight.output_problems("s18_ordinary", 1) == []
    assert preflight.output_problems("s18_first", 2) == ["stage s18_first has no job 2"]


def model_folder(folder: Path, *, complete: bool) -> Path:
    folder.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "part-1.safetensors", "part-2.safetensors")[:5 if complete else 4]:
        (folder / name).write_text("x")
    (folder / "model.safetensors.index.json").write_text('{"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}')
    return folder


def check_weights(module, tmp_path) -> None:
    absent = tmp_path / "absent"
    part, whole, later = (model_folder(tmp_path / name, complete=name != "part") for name in ("part", "whole", "later"))
    assert module.find_weights((str(absent), str(part), str(whole), str(later)), None) == (str(whole), whole)
    problems = module.find_weights((str(absent), str(part)), None)
    assert "no such folder" in problems[0] and "part-2.safetensors missing" in problems[1]


def test_weights(tmp_path):
    check_weights(sc, tmp_path / "a")
    rejects(check_weights, mutant("s18_common", ("if problem is None:", "if (REPO_ROOT / model).is_dir():")), tmp_path / "b")


def test_weights_in_the_cache(tmp_path):
    repo = tmp_path / "models--Org--Name"
    model_folder(repo / "snapshots" / "abc", complete=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc\n")
    assert sc.find_weights(("Org/Name",), str(tmp_path)) == ("Org/Name", repo / "snapshots" / "abc")
    assert isinstance(sc.find_weights(("Org/Other",), str(tmp_path)), list)


# ---- download of the 32B weights ----

HUB = """
import json, os
from pathlib import Path
def snapshot_download(repo, *, local_dir, token, allow_patterns):
    assert os.environ["HF_HUB_OFFLINE"] == "0" and token is False and repo == "Qwen/Qwen2.5-32B-Instruct"
    assert allow_patterns == ["*.safetensors", "*.json", "merges.txt", "vocab.json"]
    with open("results/downloads.txt", "a") as handle:
        handle.write(local_dir + "\\n")
    names = ["config.json", "tokenizer.json", "tokenizer_config.json", "a.safetensors"]
    for name in names[:int(os.environ["FILES"])]:
        Path(local_dir, name).write_text("x")
    Path(local_dir, "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "a.safetensors"}}))
"""


def test_fetch_32b(tmp_path):
    repo, target = Repo(tmp_path / "repo"), tmp_path / "models" / "Qwen2.5-32B-Instruct"
    common = (KIT / "s18_common.py").read_text().replace("/scratch/pawsey1257/quanla/models/Qwen2.5-32B-Instruct", str(target))
    (repo.folder / "scripts/s18/s18_common.py").write_text(common)
    (repo.folder / "scripts/s18/fetch_32b.sh").write_text((KIT / "fetch_32b.sh").read_text())
    for name in ("s8_common.py", "preflight.py"):
        shutil.copy(KIT.parent / "s8" / name, repo.folder / "scripts/s8" / name)
    (repo.folder / "scripts/s8/python_env_s8.sh").write_text(f'export HF_HUB_OFFLINE=1; exec "{sys.executable}" "$@"\n')
    (repo.folder / "hub").mkdir()
    (repo.folder / "hub/huggingface_hub.py").write_text(HUB)
    env = {"PYTHONPATH": str(repo.folder / "hub"), "HF_HUB_CACHE": str(tmp_path / "cache")}
    short = repo.bash("scripts/s18/fetch_32b.sh", FILES="3", **env)
    if "80 GB needed" in short.stderr:
        pytest.skip("less than 80 GB free here")
    assert short.returncode == 1 and "a.safetensors missing" in short.stderr
    done = repo.bash("scripts/s18/fetch_32b.sh", FILES="4", **env)
    assert (done.returncode, done.stdout.strip()) == (0, f"32B complete in {target}")
    again = repo.bash("scripts/s18/fetch_32b.sh", FILES="4", **env)
    assert again.returncode == 0 and repo.text("downloads.txt").splitlines() == [str(target)] * 2
