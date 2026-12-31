"""Which arguments reach vLLM, in which process each model runs, and what a run writes about it. Stand-ins, no GPU.

Each condition is also taken out of the code once, and the check of the test must then fail."""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
KIT = TESTS.parent
REPO = KIT.parents[1]
sys.path[:0] = [str(KIT), str(REPO / "scripts/s19/tests")]
from s19_tools import altered, rejects  # noqa: E402  (before vLLM)

import check_timing as ch  # noqa: E402
import draft_timing as dt  # noqa: E402
import placement_loop as pl  # noqa: E402
import s21_common as s21  # noqa: E402
import stand_in  # noqa: E402

BEFORE = "bdef5ba4e03ba7e120e773a96ee5d7eab37d8725"
FOR_THE_SCRIPTS = ("legacy/src", "scripts/s8", "scripts/s18", "scripts/s19", "configs")
s19 = s21.s19


def recorded(repo: Path, lines: list) -> list[list[dict]]:
    text = "".join(f"{line.script}\t{line.arguments}\n" for line in lines)
    environment = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    done = subprocess.run([sys.executable, "-B", str(TESTS / "record_arguments.py"), str(repo)], input=text, capture_output=True,
                          text=True, env=environment, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.rsplit("RESULT ", 1)[1])


def copy_of(commit: str, folder: Path) -> Path:
    packed = subprocess.run(["git", "archive", commit, "--", *FOR_THE_SCRIPTS], cwd=REPO, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
        tar.extractall(folder, filter="data")
    return folder


def without_mp(given: dict) -> dict:
    return {word: value for word, value in given.items() if word != "distributed_executor_backend"}


# ---- arguments ----

def test_the_old_lines_give_vllm_what_they_gave_before(tmp_path):
    lines = [line for name in sorted(s19.job_lists()) for line in s19.job_lists()[name]]
    assert len(lines) == 86
    now, before = recorded(REPO, lines), recorded(copy_of(BEFORE, tmp_path), lines)
    assert now == before
    assert all(one for one in now) and not any("distributed_executor_backend" in given for one in now for given in one)


def check_own(repo: Path) -> None:
    """The target of every loop and check of this kit has one worker process, the draft model none. Nothing else differs from the
    line of the earlier kit."""
    lines = [line for stage in ("s21_first", "s21_loop", "s21_ordinary") for line in s21.stage_lines(stage)]
    old = [types.SimpleNamespace(script=line.script, arguments=line.arguments.removesuffix(" --target-process own")) for line in lines]
    for line, given, usual in zip(lines, recorded(repo, lines), recorded(repo, old), strict=True):
        assert len(given) == (1 if line.script == s19.CHECK_SCRIPT else 2), line.tag
        target, *draft = given
        assert target.get("distributed_executor_backend") == "mp" and target["tensor_parallel_size"] == 1, line.tag
        assert not any("distributed_executor_backend" in one for one in draft), line.tag
        assert [without_mp(one) for one in given] == usual, line.tag


def test_a_process_of_its_own_for_the_target():
    check_own(REPO)


def test_a_loop_that_forgets_the_option_is_seen(tmp_path):
    for folder in FOR_THE_SCRIPTS:
        (tmp_path / folder).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-R", str(REPO / folder), str(tmp_path / folder)], check=True)
    path = tmp_path / "scripts/s19/placement_loop.py"
    text = path.read_text()
    option = '                **(ch.OWN_PROCESS if self.target_process == "own" else {}),\n'
    assert text.count(option) == 1
    path.write_text(text.replace(option, ""))
    rejects(check_own, tmp_path)


def test_arguments_of_the_step_lines():
    lines = sorted(s21.job_lists()["steps_1.txt"], key=lambda line: line.tag)
    given = recorded(REPO, lines)
    seen = [(Path(target["model"]).name.split("-")[1], target.get("distributed_executor_backend"), target["enforce_eager"],
             target["gpu_memory_utilization"], draft.get("distributed_executor_backend"), draft["enforce_eager"],
             draft["gpu_memory_utilization"]) for target, draft in given]
    assert seen == [
        ("7B", None, False, 0.70, None, False, 0.20),
        ("14B", None, False, 0.70, None, False, 0.20),
        ("7B", "mp", False, 0.70, None, False, 0.20),
        ("14B", "mp", False, 0.70, None, False, 0.20),
        ("14B", None, False, 0.70, "mp", False, 0.20),
        ("14B", None, False, 0.70, None, False, 0.20),
        ("14B", None, True, 0.70, None, False, 0.20),
        ("14B", "mp", False, 0.70, None, False, 0.15)]


@pytest.mark.parametrize("script, words", [
    ("check_timing.py", "--target 7b --check today --contexts 300 --target-process own"),
    ("placement_loop.py", "--target 7b --clients 16 --seed 5201 --client kind --check today --target-process own"),
    ("placement_loop.py", "--target 32b --clients 16 --seed 5201 --client kind --check open --target-process own"),
    ("draft_timing.py", "--contexts 300 --name ../x"), ("draft_timing.py", "--contexts 300 --draft-share 1.5"),
    ("draft_timing.py", "--contexts 300 --target 32b")])
def test_words_that_are_refused(tmp_path, script, words):
    done = subprocess.run([sys.executable, "-B", str(REPO / "scripts/s19" / script), *words.split(), "--out-dir", str(tmp_path), "--dry-run"],
                          capture_output=True, text=True)
    assert done.returncode == 2 and "error:" in done.stderr and not list(tmp_path.iterdir())


# ---- processes ----

NAMES = ["asked", "main_pid", "target_pid", "draft_pid", "main_threads", "target_threads", "draft_threads"]


def record(asked, main, target, draft=None):
    return dict(zip(NAMES, (asked, main, target, draft, 1, 1, None if draft is None else 1)))


def check_process_problems(module):
    def said(*words, dies=1):
        return module.process_problems(record(*words), dies)
    assert said("target", 101, 102, 101) == [] == said("none", 101, 101, 101) == said("draft", 101, 101, 102)
    assert said("target", 101, 102) == [] == said("none", 101, None)     # no draft model; a verifier that names no process
    assert said("none", 101, 102, 101, dies=2) == []                    # a target on two GPUs has workers anyway
    assert said("target", 101, 101, 101) == ["the target was asked for in a process of its own, but it runs in process 101 and the main program in "
                      "process 101"]
    assert len(said("target", 101, None)) == len(said("draft", 101, 101, 101)) == len(said("draft", 101, 101)) == 1
    assert len(said("none", 101, 102, 101)) == len(said("none", 101, 101, 102)) == len(said("target", 101, 102, 103)) == 1
    assert len(said("draft", 101, 102, 101)) == 2


def test_process_problems():
    check_process_problems(ch)
    rejects(check_process_problems, altered(ch, ("if pid is None or pid == main:", "if pid is None:")))
    rejects(check_process_problems, altered(ch, ("elif pid not in (None, main) and", "elif False and")))


def test_the_worker_process_of_vllm_gives_the_same_tokens():
    """vLLM starts its worker process, with the stand-in model in it: other process number, right tokens, draft model beside it."""
    done = subprocess.run([sys.executable, "-B", str(TESTS / "worker_process.py")], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert list(found["processes"]) == NAMES
    assert found["processes"]["target_pid"] != found["processes"]["main_pid"] == found["processes"]["draft_pid"]
    assert found["problems"] == [] and found["right"] and found["same"]


def small_draft_run(folder: Path, monkeypatch, *words: str, dry_run: bool = True) -> tuple[list[str], dict, set[str]]:
    """draft_timing.py with few sizes and blocks. dry_run=False: the same stand-in model, but the run takes itself for a real one."""
    for name, value in dict(SIZES={300: (16, 32)}, SHARP_SIZES=(), STEPS=16, ROUND_SIZES={300: (8,)}, ROUND_DRAFTS=(4,), ROUNDS=4,
                            SPLIT_SIZES=(8,), SAME={300: ((16, 8),)}, BLOCKS=2, HALF_WIDTH=1e9, DIFFERENT=1e9, T={1: 12.7062}).items():
        monkeypatch.setattr(dt, name, value)
    monkeypatch.setattr(s19, "MORE_UNTIL_S", s19.MORE_UNTIL_S)  # main sets it
    prepare(monkeypatch)
    folder.mkdir()
    arguments = ["--contexts", "300", "--out-dir", str(folder), *words]
    if dry_run:
        dt.main([*arguments, "--dry-run"])
    else:
        bench = stand_in.load_draft(dt.build_parser().parse_args(arguments))
        with monkeypatch.context() as patch:
            patch.setattr(dt, "DraftBench", lambda *_: bench)
            dt.main(arguments)
    with gzip.open(folder / "timing.csv.gz", "rt") as handle:
        kinds = {row["kind"] for row in csv.DictReader(handle)}
    return (folder / "check.txt").read_text().splitlines(), json.loads((folder / "meta.json").read_text()), kinds


def prepare(monkeypatch) -> None:
    monkeypatch.setattr(ch.od, "tree_problems", lambda *_: [])
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def check_last_block(module, monkeypatch) -> None:
    """The minutes of a line of the list decide when no further block begins."""
    arguments = s21.stage_lines("s21_steps")[0].arguments.split()
    now = s19.time.monotonic()
    with monkeypatch.context() as patch:
        patch.setattr(s19, "MORE_UNTIL_S", s19.MORE_UNTIL_S)  # main sets it
        patch.setattr(ch, "execute", lambda *_: 0)
        assert module.main([*arguments, "--out-dir", "unused"]) == 0
        for minutes, short in ((26, False), (28, True)):
            patch.setattr(s19, "STARTED", now - 60 * minutes)
            assert s19.time_is_short() is short, minutes


def test_the_minutes_of_the_last_block_count(monkeypatch):
    check_last_block(dt, monkeypatch)
    rejects(check_last_block, altered(dt, ("    s19.MORE_UNTIL_S = 60 * args.more_until\n", "")), monkeypatch)


def test_line_and_name_stand_in_meta_beside_the_processes(tmp_path, monkeypatch):
    first, meta, kinds = small_draft_run(tmp_path / "run", monkeypatch, "--target", "14b", "--own-process", "target", "--name", "line4_job2")
    assert first[0] == "DRY RUN OK"
    assert (meta["line"], meta["name"], meta["target"], meta["own_process"], meta["draft_share"]) == (4, "line4_job2", "14b", "target", 0.2)
    assert list(meta["processes"]) == NAMES and meta["processes"]["asked"] == "target"
    assert all(type(value) is int for name, value in meta["processes"].items() if name != "asked")
    assert meta["engine_arguments"]["distributed_executor_backend"] == "mp"  # what was asked stays visible in a dry run
    assert "distributed_executor_backend" not in meta["draft_engine_arguments"]
    assert any(line.startswith("NOTE a dry run starts no worker: the target was asked for") for line in first)
    assert meta["kv_tokens"] > 0 and meta["draft_kv_tokens"] > 0 and "step_split" in kinds


def check_split(folder, monkeypatch) -> None:
    first, meta, kinds = small_draft_run(folder, monkeypatch, "--target", "14b", "--own-process", "draft", "--name", "line5_job1")
    assert first[0] == "DRY RUN OK", first[:3]
    assert kinds == {"step", "step_beside", "round", "fresh", "fresh_without"}
    assert meta["processes"]["asked"] == "draft" and meta["draft_engine_arguments"]["distributed_executor_backend"] == "mp"
    assert "distributed_executor_backend" not in meta["engine_arguments"]


def test_no_split_steps_for_a_draft_model_in_another_process(tmp_path, monkeypatch):
    check_split(tmp_path / "a", monkeypatch)
    # expected although they are not timed
    monkeypatch.setattr(dt.DraftTimings, "missing", altered(dt, (" for size in SPLIT_SIZES if self.split}",
                                                                 " for size in SPLIT_SIZES}")).DraftTimings.missing)
    rejects(check_split, tmp_path / "b", monkeypatch)


def check_wrong_process(folder, monkeypatch) -> None:
    """A real run whose target stays in the main program although another process was asked for."""
    first, meta, _ = small_draft_run(folder, monkeypatch, "--own-process", "target", "--name", "line3_job1", dry_run=False)
    pid = os.getpid()
    assert meta["dry_run"] is False and meta["processes"]["target_pid"] == meta["processes"]["main_pid"] == pid
    assert first[0] == "PROBLEM"
    assert first[1] == (f"the target was asked for in a process of its own, but it runs in process {pid} and the main program in "
                        f"process {pid}")


def test_a_target_in_the_main_program_is_a_problem_if_another_process_was_asked_for(tmp_path, monkeypatch):
    check_wrong_process(tmp_path / "a", monkeypatch)
    monkeypatch.setattr(ch, "process_problems", lambda *_: [])
    rejects(check_wrong_process, tmp_path / "b", monkeypatch)


def test_more_threads_than_one_are_a_problem_if_one_was_asked_for(tmp_path, monkeypatch):
    usual = ch.processes_of
    monkeypatch.setattr(ch, "processes_of", lambda *words: {**usual(*words), "main_threads": 64})
    first, meta, _ = small_draft_run(tmp_path / "a", monkeypatch, "--one-thread", dry_run=False)
    assert first[:2] == ["PROBLEM", "one thread was asked for, but the main program has 64"] and meta["one_thread"] is True
    first, meta, _ = small_draft_run(tmp_path / "b", monkeypatch, dry_run=False)
    assert first[0] == "OK" and (meta["line"], meta["name"], meta["processes"]["asked"]) == (None, None, "none")


def check_loop(folder, monkeypatch, *words: str, dry_run: bool) -> tuple[list[str], dict]:
    prepare(monkeypatch)
    folder.mkdir()
    arguments = [*"--target 7b --clients 8 --seed 5201 --client kind --check open".split(), "--out-dir", str(folder), *words]
    usual = pl.run_placement_loop

    def short(args, place, bench, timer, **more):  # noqa: ANN001, ANN003, ANN202
        args.dry_run = dry_run
        return usual(args, place, bench, timer, end_ms=9000.0, window_ms=(1000.0, 9000.0), **more)
    with monkeypatch.context() as patch:
        patch.setattr(pl, "run_placement_loop", short)
        patch.setattr(s19, "PHI_7B_8_TOLERANCE", 0.5)  # a few checks only
        pl.main([*arguments, "--dry-run"])
    return (folder / "check.txt").read_text().splitlines(), json.loads((folder / "meta.json").read_text())


def test_the_loop_names_its_processes(tmp_path, monkeypatch):
    first, meta = check_loop(tmp_path / "dry", monkeypatch, "--target-process", "own", dry_run=True)
    assert first[0] == "DRY RUN OK" and any("starts no worker" in line for line in first)
    assert meta["target_process"] == "own" and list(meta["processes"]) == NAMES and meta["processes"]["asked"] == "target"
    assert meta["target_kv_tokens"] > 0 and meta["draft_kv_tokens"] > 0
    first, meta = check_loop(tmp_path / "real", monkeypatch, "--target-process", "own", dry_run=False)
    assert first[0] == "PROBLEM" and first[1].count(str(os.getpid())) == 2 and first[1].startswith("the target was asked for")
    first, meta = check_loop(tmp_path / "same", monkeypatch, dry_run=False)
    assert first[0] == "OK" and meta["processes"]["asked"] == "none" and meta["target_process"] == "same"
