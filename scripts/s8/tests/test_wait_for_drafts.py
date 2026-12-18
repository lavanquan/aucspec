"""Tests of the stage wisp_fanout_wait: its 36 runs, the setting wait_for_all_drafts in the real simulator with drafts that take
time, the two columns it logs, and check_draft_overlap.py."""

from __future__ import annotations

import asyncio
import gzip
import io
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
    shown = capsys.readouterr().out
    assert cdo.main([str(run_dir)]) == code == 0 and capsys.readouterr().out == shown   # the raw run folder gives the same
    counts = re.search(r"whole run: batches \d+, before commits (\d+), drafting (\d+), missed (\d+) requests", shown).groups()
    if word == "waiton":
        assert counts == ("0", "0", "0")
    else:
        assert int(counts[1]) > 0 and (int(counts[2]) > 0 or arm != "wisp")   # these lift runs overlap and miss no arrival
    _assert_fails_closed(packed, capsys, arm == "wisp")


def _assert_fails_closed(packed: Path, capsys, wisp: bool) -> None:
    """Without one of the columns, with other numbers in it, and with rounds missing, the check does not pass."""
    path = packed / "rounds_reduced.csv.gz"
    rounds = pd.read_csv(path)

    def check(changed: pd.DataFrame) -> str:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            changed.to_csv(handle, index=False)
        assert cdo.main([str(packed)]) == 2
        return capsys.readouterr().out

    shown = check(rounds.drop(columns="verification_batch_eligible"))
    assert "incomplete: no column verification_batch_eligible in" in shown
    assert ("(from wisp_decisions.csv)" if wisp else "missed not recorded") in shown
    assert "drafting not recorded" in check(rounds.drop(columns="verification_batch_clients_drafting"))
    assert "does not hold every request" in check(rounds.drop(index=rounds.index[rounds["verification_batch_size"] > 1][0]))
    assert "more eligible requests" in check(rounds.assign(verification_batch_eligible=999)) or wisp
    half = rounds.assign(verification_batch_eligible=rounds["verification_batch_eligible"].astype(float).where(rounds["verification_batch_id"] != 3))
    assert "is empty in some batches" in check(half)
    if wisp:
        assert "differs from eligible in the decision log" in check(rounds.assign(verification_batch_eligible=rounds["verification_batch_eligible"] - 1))
        (packed / "wisp_decisions.csv.gz").unlink()
        assert "wisp_decisions.csv.gz is missing" in check(rounds)


def _hand_rounds() -> pd.DataFrame:
    """Three batches by hand. Batch 1 is called at 500 - 100 = 400 ms or before, while client 1 of batch 0 commits at 450: before
    commits. At its start, 200, the requests of batches 1 and 2 with arrivals 150, 160 and 170 have arrived, and 2 were in the
    queue: 1 missed. Batch 2 is called at 900 - 100 = 800, after every commit."""
    rows = [  # batch, size, arrival, start, end of the round in wall time, eligible, clients drafting
        (0, 2, 10.0, 20.0, 300.0, 2, 0), (0, 2, 20.0, 20.0, 450.0, 2, 0),
        (1, 2, 150.0, 200.0, 500.0, 2, 1), (1, 2, 160.0, 200.0, 510.0, 2, 1),
        (2, 1, 170.0, 300.0, 900.0, 1, 0)]
    return pd.DataFrame([{
        "verification_batch_id": b, "verification_batch_size": size, "server_arrival_ms": arrival, "batch_start_ms": start,
        "wall_clock_time_ms": wall, "verification_batch_eligible": eligible, "verification_batch_clients_drafting": drafting,
        "verification_batch_measured_service_ms": 100.0, "experiment_warmup_end_ms": 100.0, "experiment_measurement_end_ms": 300.0}
        for b, size, arrival, start, wall, eligible, drafting in rows])


def _hand_folder(tmp_path: Path, rounds: pd.DataFrame, waits) -> Path:
    folder = tmp_path / "stage" / "run"
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "rounds_reduced.csv.gz", "wt", encoding="utf-8") as handle:
        rounds.to_csv(handle, index=False)
    (folder / "run.yaml").write_text(yaml.safe_dump({"verification_batching": {"scheduler": "fcfs", "wait_for_all_drafts": waits}}), encoding="utf-8")
    return folder


def test_check_by_hand(tmp_path, capsys):
    table = cdo.batch_table(_hand_rounds(), None)
    assert table[["before_commits", "drafting", "missed"]].astype(int).to_numpy().tolist() == [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
    assert table["in_window"].tolist() == [False, True, False]
    folder = _hand_folder(tmp_path, _hand_rounds(), False)
    assert cdo.main([str(folder.parent)]) == 0    # the folder that holds the run folders
    assert capsys.readouterr().out.splitlines() == [
        "run  wait_for_all_drafts=False",
        "  whole run: batches 3, before commits 1, drafting 1, missed 1 requests in 1 batches",
        "  window: batches 1, before commits 1, drafting 1, missed 1 requests in 1 batches"]
    _hand_folder(tmp_path, _hand_rounds(), True)
    assert cdo.main([str(folder)]) == 1 and "wait_for_all_drafts is true, and a batch is counted" in capsys.readouterr().out


def test_check_needs_a_run(tmp_path, capsys):
    (tmp_path / "stage/run_without_rounds").mkdir(parents=True)
    assert cdo.main([str(tmp_path / "stage")]) == 2 and "no rounds file" in capsys.readouterr().out
    assert cdo.main([str(tmp_path / "no such folder")]) == 2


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
    assert f"{run}check_draft_overlap.py results/s8/{STAGE}/runs > results/s8/{STAGE}/draft_overlap.txt; echo \"exit=$?\"" in lines
    assert f"{run}package_runs.py {STAGE} --population <population file>" in lines
    assert " ".join(text.split()).count("`verification_batch_eligible` is the number of requests in the server queue") == 1
    assert re.findall(r"^\| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", text, re.M) == [(str(n), *LOADS[n][1:]) for n in LOADS]
    shown = re.findall(r"^\| (\d+) \| `(\S+)` \| `(\S+)` \|$", text, re.M)
    rows = [row for job in ("1", "2") for row in zip(*([kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{STAGE}_{job}{slot}.txt")]
                                                       for slot in "AB"), strict=True)]
    assert [(a, b) for _, a, b in shown] == rows and [int(i) for i, _, _ in shown] == [*range(1, 10)] * 2
