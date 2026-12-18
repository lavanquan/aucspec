"""Tests of the stage wisp_fanout_wait: its 36 runs, the setting wait_for_all_drafts in the real simulator with drafts that take
time, the two columns it logs, and check_draft_overlap.py."""

from __future__ import annotations

import asyncio
import gzip
import re
import zlib
from pathlib import Path

import pandas as pd
import pytest
import yaml

import test_kit as tk
from test_kit import _simulator, crc, isolated_modules, kc, legacy_path, pf, pr  # noqa: F401 (fixtures)

import check_draft_overlap as cdo

STAGE = "wisp_fanout_wait"
WAIT_KEY = "verification_batching.wait_for_all_drafts"
# load: (job, x of lift, second target rate of lift, target rate of wisp_stop), written out
LOADS = {56: ("1", "5.4", "6.48", "9.72"), 64: ("2", "5.1", "6.12", "6.12")}
# (arm, seed) of the rows of both jobs. own: lift at the x of its row; second: lift at its second target rate.
ROWS = [("own", 1), ("second", 1), ("wisp", 1), ("second", 2), ("wisp", 2), ("own", 2), ("own", 3), ("wisp", 3), ("second", 3)]


def _tag(arm: str, n: int, word: str, seed: int) -> str:
    _, _, second, wisp = LOADS[n]
    return {"own": f"fanout_lift_n{n}_{word}_s{seed}", "second": f"fanout_lift_n{n}_{word}_x{second}_s{seed}",
            "wisp": f"fanout_wisp_stop_n{n}_{word}_x{wisp}_s{seed}"}[arm]


# --- the 36 runs ---------------------------------------------------------------

def test_jobs_and_slots():
    """One job per load. The runs of a row differ in the setting only; in each slot the setting changes from run to run; each
    arm has the setting on in both slots; and slot A starts with the setting on in job 1 and off in job 2."""
    assert [(j.job, j.mode, j.time, j.gate, j.list_a, j.list_b) for j in kc.read_stages() if j.stage == STAGE] == [
        (job, "fanout", "08:00:00", "go", f"{STAGE}_{job}A.txt", f"{STAGE}_{job}B.txt") for job in ("1", "2")]
    for first, (n, (job, *_)) in enumerate(LOADS.items()):
        shown = {slot: [kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{STAGE}_{job}{slot}.txt")]
                 for slot in "AB"}
        words = {slot: [("waiton", "waitoff")[(i + first + side) % 2] for i in range(9)] for side, slot in enumerate("AB")}
        assert shown == {slot: [_tag(arm, n, word, seed) for word, (arm, seed) in zip(words[slot], ROWS, strict=True)] for slot in "AB"}
        for arm in ("own", "second", "wisp"):
            assert {slot for slot in "AB" for word, (other, _) in zip(words[slot], ROWS) if (word, other) == ("waiton", arm)} == {"A", "B"}


def _measured_lines() -> dict[str, str]:
    """tag -> line of the stages that ran, for the arms and loads of this stage."""
    return {tag: line for stage in ("wisp_fanout_high_load", "wisp_fanout_mid_load")
            for tag, (_, _, line) in tk._lines_by_tag(stage).items()}


def test_every_line_is_the_measured_line_with_the_setting_added():
    """36 runs: 2 loads, 3 arms, 3 seeds, on and off. Word by word, a line is the line of the same arm, load, target and seed in
    the stages that ran, with the setting added and the word in the tag, and the run YAML differs in this one key."""
    measured, lines = _measured_lines(), tk._lines_by_tag(STAGE)
    wanted = {_tag(arm, n, word, seed): {"waiton": "true", "waitoff": "false"}[word]
              for n in LOADS for arm in ("own", "second", "wisp") for word in ("waiton", "waitoff") for seed in (1, 2, 3)}
    assert set(lines) == set(wanted) == kc.STAGE_TAGS[STAGE] and len(lines) == 36
    for tag, value in wanted.items():
        old_tag = re.sub("_wait(on|off)", "", tag)
        line = lines[tag][2]
        assert line.count(f" --set {WAIT_KEY}={value} ") == 1, tag
        assert line.replace(f" --set {WAIT_KEY}={value} ", " ").replace(tag, old_tag) == measured[old_tag], tag
        have, old = (pf.flatten(crc.config_of_line("fanout", text)) for text in (line, measured[old_tag]))
        differs = {key for key in set(have) | set(old) if have.get(key, "<absent>") != old.get(key, "<absent>")}
        assert differs - {"simulation.output_csv"} == {WAIT_KEY}, tag
        assert have[WAIT_KEY] is (value == "true"), tag
        _, x, second, wisp = LOADS[int(kc.TAG_RE.match(tag)["n"])]
        target = wisp if "wisp" in tag else second if "_x" in tag else x
        assert have["simulation.min_interactivity_tps"] == have["controller.min_interactivity_tps"] == float(target), tag
        assert have["simulation.seed"] == int(tag[-1])


ONE = f"{STAGE}_1A.txt"
BROKEN = {   # case: (line number, edit, part of the message)
    "setting off under the word on": (0, lambda s: s.replace("drafts=true", "drafts=false"), f"{WAIT_KEY} = False, expected True"),
    "setting on under the word off": (1, lambda s: s.replace("drafts=false", "drafts=true"), f"{WAIT_KEY} = True, expected False"),
    "setting missing": (0, lambda s: s.replace(f" --set {WAIT_KEY}=true", ""), f"{WAIT_KEY} = '<absent>', expected True"),
    "setting as a number": (0, lambda s: s.replace("drafts=true", "drafts=1"), f"{WAIT_KEY} = 1, expected True"),
    "word missing": (0, lambda s: s.replace("_waiton", ""), f"is not a run of stage {STAGE}"),
    "both words": (0, lambda s: s.replace("_waiton", "_waiton_waitoff"), f"is not a run of stage {STAGE}"),
    "another seed": (0, lambda s: s.replace("_s1 ", "_s4 ").replace("--seeds 1", "--seeds 4"), f"is not a run of stage {STAGE}"),
    "another request limit": (0, lambda s: s.replace("max_batch_size=32", "max_batch_size=64"), "max_batch_size = 64"),
    "another target": (1, lambda s: s.replace("--cells 6.48:", "--cells 5.4:"), "min_interactivity_tps = 5.4"),
}


@pytest.mark.parametrize("case", BROKEN)
def test_broken_line_fails(tmp_path, case):
    number, edit, message = BROKEN[case]
    folder = tmp_path / "lists"
    tk.shutil.copytree(kc.LISTS_DIR, folder)
    lines = (folder / ONE).read_text(encoding="utf-8").splitlines()
    assert edit(lines[number]) != lines[number]
    lines[number] = edit(lines[number])
    (folder / ONE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = tk.run_preflight("--split-rows", "7473", "--stage", STAGE, "--lists-dir", str(folder))
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_the_setting_stays_in_its_stage(tmp_path):
    """A line of another stage passes neither with the setting alone nor with the word."""
    for edit, message in ((lambda s: s + f" --set {WAIT_KEY}=true", f"{WAIT_KEY} = True"),
                          (lambda s: s.replace("_n56_s1", "_n56_waiton_s1") + f" --set {WAIT_KEY}=true", "the word waiton is not allowed")):
        folder = tmp_path / message[:8].strip()
        tk.shutil.copytree(kc.LISTS_DIR, folder)
        path = folder / "wisp_fanout_mid_load_1A.txt"
        first, _, rest = path.read_text(encoding="utf-8").partition("\n")
        path.write_text(edit(first) + "\n" + rest, encoding="utf-8")
        r = tk.run_preflight("--split-rows", "7473", "--stage", "wisp_fanout_mid_load", "--lists-dir", str(folder))
        assert r.returncode == 1 and message in r.stdout, r.stdout


def test_compare_run_config_sees_the_setting(tmp_path, capsys):
    tag = _tag("own", 56, "waiton", 1)
    path = tmp_path / "run_config.json"
    path.write_text(tk.json.dumps(crc.config_of_line(*crc.line_of_tag(tag)[1:])), encoding="utf-8")
    assert crc.main([str(path), _tag("own", 56, "waitoff", 1)]) == 1
    shown = [line for line in capsys.readouterr().out.splitlines() if line.startswith("DIFFERS")]
    assert shown == [line for line in shown if WAIT_KEY in line or "output_csv" in line]
    assert f"DIFFERS {WAIT_KEY}: file True, line False" in shown


# --- the real simulator with drafts that take time -------------------------------------

_FAKE_DRAFT = tk._FakeDraft   # before any test replaces it


def _slow_draft(step: int):
    """A draft worker whose commits and drafts give the event loop away a number of times that depends on the client. The order of
    events is then fixed, and other requests can be served before a draft ends."""
    class Slow(_FAKE_DRAFT):
        async def _work(self, client_id, turns):
            for _ in range(1 + zlib.crc32(f"{client_id} {step}".encode()) % turns):
                await asyncio.sleep(0)

        async def commit(self, client_id, ids):
            await self._work(client_id, 5)

        async def generate(self, request):
            await self._work(request.client_id, 60)
            return await super().generate(request)
    return Slow


def _run(sim, monkeypatch, tmp_path, tag: str, step: int = 1, output: Path | None = None, drop_key: bool = False) -> pd.DataFrame:
    cfg = crc.config_of_line(*crc.line_of_tag(tag, STAGE)[1:])
    if drop_key:
        del cfg["verification_batching"]["wait_for_all_drafts"]
    if output is not None:
        cfg["simulation"]["output_csv"] = str(output)
    monkeypatch.setattr(tk, "_FakeDraft", _slow_draft(step))
    rounds = tk._simulate(sim, monkeypatch, tmp_path, cfg, "run", wall_clock=output is not None, write=output is not None)
    if output is not None:
        output.with_suffix(".yaml").write_text(yaml.safe_dump(tk._written_for(cfg, STAGE, tag)), encoding="utf-8")
    return rounds


def _decisions(rounds: pd.DataFrame) -> int:
    """One number for which client was served in which batch, with which depth, in the order of the batches."""
    columns = ["verification_batch_id", "client_id", "round_id", "gamma", "accepted_length"]
    rows = rounds.sort_values(columns[:2])[columns].astype(int).to_numpy().tolist()
    return zlib.crc32(repr(rows).encode())


# The same runs with the simulator of the branch s8-runs-6, which does not have the setting
BEFORE = {("own", 56): 916988037, ("own", 64): 3492658500, ("second", 56): 3719188385, ("second", 64): 506238996,
          ("wisp", 56): 3796283436, ("wisp", 64): 123909658}


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("n", LOADS)
@pytest.mark.parametrize("arm", ["own", "second", "wisp"])
def test_the_default_decides_as_before(_simulator, monkeypatch, tmp_path, arm, n):
    rounds = _run(_simulator, monkeypatch, tmp_path, _tag(arm, n, "waitoff", 1))
    assert _decisions(rounds) == BEFORE[arm, n]
    absent = _run(_simulator, monkeypatch, tmp_path, _tag(arm, n, "waitoff", 1), drop_key=True)
    pd.testing.assert_frame_equal(rounds, absent, check_exact=True)
    # the early start is in these runs: without it, the test would show nothing
    assert (rounds["verification_batch_clients_drafting"] > 0).any()
    assert (rounds["verification_batch_eligible"] >= 32).any()


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("n", LOADS)
@pytest.mark.parametrize("arm", ["own", "second", "wisp"])
def test_true_waits_for_every_draft(_simulator, monkeypatch, tmp_path, arm, n):
    """No batch starts while a client drafts, also with 32 and more requests waiting; every client reaches the end of the window;
    and every batch starts in virtual time when the verifier is free and its requests have arrived."""
    rounds = _run(_simulator, monkeypatch, tmp_path, _tag(arm, n, "waiton", 1))
    assert (rounds["verification_batch_clients_drafting"] == 0).all()
    assert (rounds["verification_batch_eligible"] >= 32).any()
    assert set(rounds["client_id"]) == set(range(n))
    assert (rounds.groupby("client_id")["client_receive_ms"].max() >= rounds["experiment_measurement_end_ms"].iloc[0]).all()
    batches = rounds.groupby("verification_batch_id").agg(start=("batch_start_ms", "first"), end=("verify_finish_ms", "first"),
                                                          arrival=("server_arrival_ms", "max"))
    free = batches["end"].shift(1).fillna(0.0)
    assert (batches["start"] == pd.concat([free, batches["arrival"]], axis=1).max(axis=1)).all()


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("word, same", [("waiton", True), ("waitoff", False)])
def test_with_the_wait_the_speed_of_the_real_drafts_decides_nothing(_simulator, monkeypatch, tmp_path, word, same):
    """Two runs whose drafts and commits end in another order: with the wait they have the same batches, without it not."""
    one, two = (_decisions(_run(_simulator, monkeypatch, tmp_path, _tag("wisp", 64, word, 1), step=step)) for step in (1, 2))
    assert (one == two) is same


@pytest.mark.usefixtures("legacy_path")
def test_an_invalid_value_stops_before_a_model_is_loaded(_simulator, monkeypatch, tmp_path):
    cfg = crc.config_of_line(*crc.line_of_tag(_tag("own", 56, "waiton", 1))[1:])

    def load(**_):
        raise AssertionError("a model was loaded")

    monkeypatch.setattr(_simulator, "VLLMCandidateVerifier", load)
    path = tmp_path / "run.yaml"
    for key, value, message in (("wait_for_all_drafts", "true", "must be true or false"), ("causal_release_bound", False, "requires causal_release_bound")):
        bad = {**cfg, "verification_batching": {**cfg["verification_batching"], key: value}}
        path.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            _simulator.EdgeSpecSimulator(str(path))


# --- package and log check on the files the simulator writes -----------------------------

def _packed_run(sim, monkeypatch, tmp_path, tag: str) -> tuple[Path, Path]:
    """(run folder of the kit, the same run in the unpacked package)."""
    stages, lists, outdir = tk._fake_stage(tmp_path, STAGE, [tag])
    stages.write_text(stages.read_text().replace(" native ", " fanout "), encoding="utf-8")
    run_dir = outdir / "runs" / tag
    _run(sim, monkeypatch, tmp_path, tag, output=run_dir / "raw/label.csv")
    assert pr.package_stage(STAGE, outdir, tmp_path / "packages", stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: [f"p{i}" for i in range(count)]) == 0
    with tk.tarfile.open(tmp_path / f"packages/s8_{STAGE}_all.tar.gz") as tar:
        tar.extractall(tmp_path / "unpacked", filter="data")
    return run_dir, tmp_path / "unpacked" / f"s8_{STAGE}_all" / tag


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("arm, word", [("own", "waiton"), ("own", "waitoff"), ("wisp", "waiton"), ("wisp", "waitoff")])
def test_package_and_check(_simulator, monkeypatch, tmp_path, capsys, arm, word):
    tag = _tag(arm, 64, word, 1)
    run_dir, packed = _packed_run(_simulator, monkeypatch, tmp_path, tag)
    raw = tk.csv.DictReader((run_dir / "raw/label.csv").open(newline="", encoding="utf-8"))
    kept = ["verification_batch_id", "client_id", *pr.WAIT_COLUMNS]
    assert pr.WAIT_COLUMNS == ["verification_batch_eligible", "verification_batch_clients_drafting"]
    rows = tk._csv_rows((packed / "rounds_reduced.csv.gz").read_bytes())
    assert list(rows[0]) == pr.REDUCED_COLUMNS + pr.PAPER_COLUMNS + pr.WAIT_COLUMNS
    assert [[row[c] for c in kept] for row in rows] == [[row[c] for c in kept] for row in raw]
    sanity = dict(line.split("=", 1) for line in (packed / "sanity.txt").read_text(encoding="utf-8").splitlines())
    assert sanity["all_drafts_first"] == str(word == "waiton") and sanity["problems"] == "none"
    if arm == "wisp":   # the column is the number that the scheduler itself saw
        decisions = pd.read_csv(packed / "wisp_decisions.csv.gz")
        seen = decisions.groupby("batch_id")["eligible"].first().to_dict()
        assert {int(row["verification_batch_id"]): int(row["verification_batch_eligible"]) for row in rows} == seen
    capsys.readouterr()
    code = cdo.main([str(packed)])
    shown = capsys.readouterr()
    assert (code, shown.err) == (0, "")
    assert shown.out == f"{tag}: setting {'on, pass' if word == 'waiton' else 'off, files read'}\n"
    assert cdo.main([str(run_dir)]) == 0 and capsys.readouterr() == shown   # the raw run folder gives the same
    decisions = pd.read_csv(packed / "wisp_decisions.csv.gz") if arm == "wisp" else None
    faults = cdo.faults_by_batch(pd.read_csv(packed / "rounds_reduced.csv.gz"), decisions)
    if word == "waiton":
        assert not faults.any().any()
    else:   # the check finds the faults in these runs, although it prints none; these lift runs miss no arrival
        assert faults["drafting"].any() and faults["before commits"].any() and (faults["missed"].any() or arm != "wisp")


# --- the log check on runs made by hand -------------------------------------------------

ON, OFF = _tag("own", 56, "waiton", 1), _tag("own", 56, "waitoff", 1)
WISP_ON = _tag("wisp", 56, "waiton", 1)


def _hand_rounds(**edits) -> pd.DataFrame:
    """Five batches without a fault. Warmup ends at 100 ms and the window at 400 ms, so batch 0 starts before the window and
    batch 4 after it. Every verify call takes 100 ms and starts 100 ms before the first end of a round of its batch, after the
    last end of a round of the batches before. At the start of batch 2, at 250 ms, the two requests of the batch and the one of
    batch 3 have arrived. edits: column -> {row: value}."""
    rows = [  # batch, size, arrival, start, end of the round in wall time, eligible, clients drafting
        (0, 2, 10.0, 20.0, 300.0, 2, 0), (0, 2, 20.0, 20.0, 350.0, 2, 0),
        (1, 2, 150.0, 200.0, 500.0, 2, 0), (1, 2, 160.0, 200.0, 510.0, 2, 0),
        (2, 2, 210.0, 250.0, 700.0, 3, 0), (2, 2, 220.0, 250.0, 710.0, 3, 0),
        (3, 1, 230.0, 300.0, 900.0, 1, 0),
        (4, 2, 410.0, 450.0, 1100.0, 2, 0), (4, 2, 420.0, 450.0, 1110.0, 2, 0)]
    out = pd.DataFrame([{
        "verification_batch_id": b, "verification_batch_size": size, "server_arrival_ms": arrival, "batch_start_ms": start,
        "wall_clock_time_ms": wall, "verification_batch_eligible": eligible, "verification_batch_clients_drafting": drafting,
        "verification_batch_measured_service_ms": 100.0, "experiment_warmup_end_ms": 100.0, "experiment_measurement_end_ms": 400.0}
        for b, size, arrival, start, wall, eligible, drafting in rows])
    for column, cells in edits.items():
        for row, value in cells.items():
            out.loc[row, column] = value
    return out


WALL, SEEN, DRAFTING = "wall_clock_time_ms", "verification_batch_eligible", "verification_batch_clients_drafting"
ONE_FAULT = {   # case: (edits of the rounds, batches with the fault: before commits, drafting, missed)
    "started before a commit": ({WALL: {3: 601.0}}, (1, 0, 0)),
    "a client drafts": ({DRAFTING: {6: 1}}, (0, 1, 0)),
    "a request is missed": ({SEEN: {4: 2, 5: 2}}, (0, 0, 1)),
    "two batches, a client drafts": ({DRAFTING: {4: 3, 5: 3, 6: 1}}, (0, 2, 0)),
    "before the window, a client drafts": ({DRAFTING: {0: 1, 1: 1}}, (0, 1, 0)),
    "before the window, a request is missed": ({SEEN: {0: 1, 1: 1}}, (0, 0, 1)),
    "after the window, started before a commit": ({WALL: {6: 1001.0}}, (1, 0, 0)),
    "after the window, a client drafts": ({DRAFTING: {7: 1, 8: 1}}, (0, 1, 0)),
    "after the window, a request is missed": ({SEEN: {7: 1, 8: 1}}, (0, 0, 1)),
}


def _hand_run(stage_dir: Path, tag: str, rounds: pd.DataFrame | None = None, in_yaml="as the tag", in_json="as the tag") -> Path:
    """An unpacked run folder. in_yaml and in_json: the setting in the two files, or None for no such key."""
    folder = stage_dir / tag
    folder.mkdir(parents=True, exist_ok=True)
    rounds = _hand_rounds() if rounds is None else rounds
    with gzip.open(folder / "rounds_reduced.csv.gz", "wt", encoding="utf-8") as handle:
        rounds.to_csv(handle, index=False)
    for name, value, write in (("run.yaml", in_yaml, yaml.safe_dump), ("run_config.json", in_json, tk.json.dumps)):
        batching = {"scheduler": "wisp" if "wisp" in tag else "fcfs"}
        if value is not None:
            batching["wait_for_all_drafts"] = "_waiton_" in tag if value == "as the tag" else value
        (folder / name).write_text(write({"verification_batching": batching}), encoding="utf-8")
    if "wisp" in tag:
        seen = rounds[["verification_batch_id", SEEN]].set_axis(["batch_id", "eligible"], axis=1)
        seen.to_csv(folder / "wisp_decisions.csv.gz", index=False)
    return folder


def _stage(tmp_path: Path) -> Path:
    for tag in kc.STAGE_TAGS[STAGE]:
        _hand_run(tmp_path / "runs", tag)
    return tmp_path / "runs"


def _check(capsys, *folders: Path) -> tuple[int, list[str]]:
    """(exit code, lines of the output). Nothing may go to stderr."""
    capsys.readouterr()
    code = cdo.main([str(folder) for folder in folders])
    shown = capsys.readouterr()
    assert shown.err == ""
    return code, shown.out.splitlines()


@pytest.mark.parametrize("tag", [ON, WISP_ON])
@pytest.mark.parametrize("case", ONE_FAULT)
def test_one_fault_fails_a_run_with_the_setting_on(tmp_path, capsys, case, tag):
    """The complete output of a faulty run: the number of batches with each fault and nothing else."""
    edits, (commits, drafting, missed) = ONE_FAULT[case]
    folder = _hand_run(tmp_path, tag, _hand_rounds(**edits))
    assert _check(capsys, folder) == (1, [
        f"{tag}: setting on, FAIL, batches with a fault: before commits {commits}, drafting {drafting}, missed {missed}"])


def test_a_clean_run_shows_pass_and_no_number(tmp_path, capsys):
    assert _check(capsys, _hand_run(tmp_path, ON)) == (0, [f"{ON}: setting on, pass"])
    # a commit that ends exactly when the call starts at the latest is no fault
    assert _check(capsys, _hand_run(tmp_path, ON, _hand_rounds(**{WALL: {3: 600.0}})))[0] == 0


@pytest.mark.parametrize("case", [None, *ONE_FAULT])
def test_a_run_with_the_setting_off_shows_no_fault_and_no_number(tmp_path, capsys, case):
    rounds = _hand_rounds(**(ONE_FAULT[case][0] if case else {}))
    assert _check(capsys, _hand_run(tmp_path, OFF, rounds)) == (0, [f"{OFF}: setting off, files read"])


def test_the_whole_stage(tmp_path, capsys):
    """All 36 runs, the complete output. Then one bad run, first and last in the order: its exit code stays."""
    runs = _stage(tmp_path)
    (runs / "logs").mkdir()
    clean = [f"{tag}: setting {'on, pass' if '_waiton_' in tag else 'off, files read'}" for tag in sorted(kc.STAGE_TAGS[STAGE])]
    assert len(clean) == 36 and _check(capsys, runs) == (0, clean)
    on = [tag for tag in sorted(kc.STAGE_TAGS[STAGE]) if "_waiton_" in tag]
    bad = _hand_rounds(**ONE_FAULT["a client drafts"][0])
    for tag in (on[0], on[-1]):
        _hand_run(runs, tag, bad)
        code, lines = _check(capsys, runs)
        assert code == 1 and [a for a, b in zip(lines, clean, strict=True) if a != b] == [
            f"{tag}: setting on, FAIL, batches with a fault: before commits 0, drafting 1, missed 0"]
        _hand_run(runs, tag)
    good, faulty = runs / on[0], _hand_run(tmp_path / "other", on[1], bad)
    assert _check(capsys, faulty, good)[0] == _check(capsys, good, faulty)[0] == 1
    unread = _hand_run(tmp_path / "third", on[2], in_yaml=False)
    assert _check(capsys, unread, faulty, good)[0] == _check(capsys, good, faulty, unread)[0] == 2


@pytest.mark.parametrize("tag", [ON, OFF, _tag("wisp", 64, "waitoff", 3)])
def test_an_absent_run_is_named(tmp_path, capsys, tag):
    runs = _stage(tmp_path)
    tk.shutil.rmtree(runs / tag)
    code, lines = _check(capsys, runs)
    assert code == 2 and len(lines) == 36 and [line for line in lines if line.endswith("absent")] == [f"{tag}: absent"]
    (runs / tag).mkdir()     # the folder alone is not a run
    code, lines = _check(capsys, runs)
    assert code == 2 and f"{tag}: cannot be checked: no rounds file" in lines


def test_an_empty_stage_and_a_folder_that_is_not_there(tmp_path, capsys):
    (tmp_path / "runs").mkdir()
    for folder in (tmp_path / "runs", tmp_path / "no such folder"):
        assert _check(capsys, folder) == (2, [f"{tag}: absent" for tag in sorted(kc.STAGE_TAGS[STAGE])])


@pytest.mark.parametrize("tag, other", [(ON, False), (OFF, True)])
@pytest.mark.parametrize("name", ["yaml", "json"])
def test_the_setting_must_be_the_one_of_the_tag(tmp_path, capsys, tag, other, name):
    for value in (other, None, str(not other).lower(), int(not other)):
        folder = _hand_run(tmp_path, tag, **{f"in_{name}": value})
        assert _check(capsys, folder) == (2, [f"{tag}: cannot be checked: wait_for_all_drafts in the .{name} file is not the one of the tag"])
    path = folder / ("run.yaml" if name == "yaml" else "run_config.json")
    path.unlink()
    assert _check(capsys, folder) == (2, [f"{tag}: cannot be checked: no .{name} file with the settings of the run"])
    path.write_text("{}", encoding="utf-8")
    assert _check(capsys, folder)[0] == 2


def test_a_folder_name_without_the_setting(tmp_path, capsys):
    for tag in ("fanout_lift_n56_s1", "fanout_lift_n56_waiton_waitoff_s1", "run"):
        code, lines = _check(capsys, _hand_run(tmp_path, tag))
        assert code == 2 and len(lines) == 1 and lines[0].startswith(f"{tag}: cannot be checked: the folder name is not a tag")


UNREADABLE = {   # case: (edit of the rounds, the reason that is shown)
    "no eligible": (lambda df: df.drop(columns=SEEN), f"no column {SEEN} in the rounds file"),
    "no drafting": (lambda df: df.drop(columns=DRAFTING), f"no column {DRAFTING} in the rounds file"),
    "no wall clock": (lambda df: df.drop(columns=WALL), f"no column {WALL} in the rounds file"),
    "an empty cell": (lambda df: df.assign(**{SEEN: df[SEEN].astype(float).where(df.index != 6)}), f"a cell without a number in {SEEN}"),
    "a word in a cell": (lambda df: df.assign(**{DRAFTING: ["x" if i == 6 else 0 for i in df.index]}), f"a cell without a number in {DRAFTING}"),
    "no round": (lambda df: df.iloc[:0], "the rounds file is empty"),
    "a cut batch": (lambda df: df.drop(index=3), "the rounds file does not hold every request of every batch"),
    "an absent batch": (lambda df: df.drop(index=6), "the rounds file does not hold every request of every batch"),
    "two values in a batch": (lambda df: df.assign(**{DRAFTING: [int(i == 3) for i in df.index]}), "the rounds of one batch have different values of the batch"),
    "more eligible than arrived": (lambda df: df.assign(**{SEEN: 9}), "more eligible requests than requests that had arrived"),
}


@pytest.mark.parametrize("tag", [ON, OFF])
@pytest.mark.parametrize("case", UNREADABLE)
def test_a_run_that_cannot_be_checked(tmp_path, capsys, case, tag):
    """The complete output: the reason, without a number of the run, with the setting on and off."""
    edit, reason = UNREADABLE[case]
    assert _check(capsys, _hand_run(tmp_path, tag, edit(_hand_rounds()))) == (2, [f"{tag}: cannot be checked: {reason}"])


def test_the_decision_log_must_agree(tmp_path, capsys):
    folder = _hand_run(tmp_path, WISP_ON)
    path = folder / "wisp_decisions.csv.gz"
    log = pd.read_csv(path)
    for changed in (log.assign(eligible=log["eligible"] - 1), log[log["batch_id"] != 3]):
        changed.to_csv(path, index=False)
        assert _check(capsys, folder) == (2, [f"{WISP_ON}: cannot be checked: {SEEN} differs from eligible in the decision log"])
    path.unlink()
    assert _check(capsys, folder) == (2, [f"{WISP_ON}: cannot be checked: no decision log"])


def test_an_unexpected_error_does_not_quote_the_file(tmp_path, capsys):
    """pandas names the line of a broken row, and the YAML reader the line of the error; the output has neither."""
    folder = _hand_run(tmp_path, ON)
    path = folder / "rounds_reduced.csv.gz"
    text = gzip.decompress(path.read_bytes()).decode()
    path.write_bytes(gzip.compress((text + "1,2,3,4,5,6,7,8,9,10,11,12,13\n").encode()))
    assert _check(capsys, folder) == (2, [f"{ON}: cannot be checked: ParserError"])
    path.write_bytes(b"not a gzip file")
    assert _check(capsys, folder) == (2, [f"{ON}: cannot be checked: BadGzipFile"])
    (folder / "run.yaml").write_text("a: [1, 2\nb: }", encoding="utf-8")
    assert _check(capsys, folder) == (2, [f"{ON}: cannot be checked: ParserError"])


# --- README --------------------------------------------------------------------

def test_readme_section():
    text = tk._readme_section("## Fan-out at N = 56 and 64, with and without the wait for drafts")
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    tree = "/scratch/pawsey1257/quanla/wt_s8g"
    assert f"git worktree add {tree} origin/s8-runs-7" in lines
    assert {line for line in lines if line.startswith("export AUCSPEC_REPO=")} == {f"export AUCSPEC_REPO={tree}"}
    assert re.findall(r"^bash scripts/s8/submit_s8.sh (\S+) go +# (\d+) jobs, (\d+) runs, time limit (\d+) h each$", text, re.M) == [(STAGE, "2", "36", "8")]
    assert re.findall(r"PREFLIGHT OK \((\d+) runs\)", text) == ["251", "36"]
    run = "bash scripts/s8/python_env_s8.sh scripts/s8/"
    name = "draft_overlap_$(date +%Y%m%d_%H%M%S).txt"    # a repeated check writes a file of its own
    assert f"{run}check_draft_overlap.py results/s8/{STAGE}/runs > results/s8/{STAGE}/{name}; echo \"exit=$?\"" in lines
    assert f"`results/s8/{STAGE}/draft_overlap_*.txt`, every such file" in text
    assert f"{run}package_runs.py {STAGE} --population <population file>" in lines
    assert " ".join(text.split()).count("`verification_batch_eligible` is the number of requests in the server queue") == 1
    assert re.findall(r"^\| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", text, re.M) == [(str(n), *LOADS[n][1:]) for n in LOADS]
    shown = re.findall(r"^\| (\d+) \| `(\S+)` \| `(\S+)` \|$", text, re.M)
    rows = [row for job in ("1", "2") for row in zip(*([kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{STAGE}_{job}{slot}.txt")]
                                                       for slot in "AB"), strict=True)]
    assert [(a, b) for _, a, b in shown] == rows and [int(i) for i, _, _ in shown] == [*range(1, 10)] * 2
