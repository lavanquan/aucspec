"""The stages s17_*: answers that end at the end token of the model or at the limit of the stage. No GPU, no dataset."""

from __future__ import annotations

import functools
import gzip
import json
import re
import shutil
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tests"))

import check_draft_overlap as cdo  # noqa: E402
import package_runs as pr  # noqa: E402
import s8_common as kc  # noqa: E402
import test_full_stages as tf  # noqa: E402
import test_kit as tk  # noqa: E402
from test_cnn_stages import kit, submit  # noqa: E402, F401
from test_full_stages import ROWS, check, differ, settings, slots  # noqa: E402
from test_kit import _simulator, isolated_modules, legacy_path  # noqa: E402, F401

PILOT, ANSWERS, NATURAL, LIGHT = "s17_pilot", "s17_answers", "s17_natural", "s17_light"
LAG, FIXED = "fanout_lag_n40_sync_cap20_drawn_natural_s5200", "fanout_static_depth2_n40_sync_drawn_natural_x12.6_s5200"
END, LIMIT, LONG = 2, 512, 1024     # the end token of the made-up model, the limit of the runs, and that of s17_answers

# Made-up settings for the stages that wait for theirs: load -> (fixed depth 2, fixed depth 3, WISP, GoodSpeed, Target-LIFT, windowed fairness)
CHOSEN = {8: (12.6, 5.04, 9.45, 150, 12.6, 4e5), 16: (12.6, 5.04, 9.45, 100, 12.6, 1.25e6),
          40: (12.6, 5.04, 9.45, 100, 12.6, 1e6), 64: (7.65, 5.61, 10.8, 100, 6.885, 6e5)}
SCALE = {8: "betatuned4e5", 16: "betatuned1.25e6", 40: "betatuned1e6", 64: "betatuned"}


def heads(n):
    """The tags of the nine methods at one load, without the seed, written by hand."""
    two, three, wisp, budget, lift, _ = CHOSEN[n]
    words = "drawn_natural"
    return {f"fanout_lag_n{n}_sync_cap20_{words}", f"fanout_lag_n{n}_sync_cap20_add-k0.3half-first-stallfix-ratio_{words}",
            f"fanout_fcfs_depth4_n{n}_sync_{words}", f"fanout_static_depth2_n{n}_sync_{words}_x{two}", f"fanout_static_depth3_n{n}_sync_{words}_x{three}",
            f"fanout_wisp_stop_n{n}_sync_{words}_x{wisp}", f"fanout_goodspeed_n{n}_sync{'' if budget == 100 else f'_gs{budget}'}_{words}",
            f"fanout_lift_n{n}_sync_{words}_x{lift}", f"fanout_beta1_n{n}_sync_{SCALE[n]}_{words}"}


# --- lists and settings -------------------------------------------------------------------------------------------------------------------

def test_the_runs_of_the_two_stages():
    assert slots(PILOT, 1) == [[LAG], [FIXED]]      # side by side, in the two slots of one job
    assert slots(ANSWERS, 1) == [["agreement_train_natural"], ["agreement_test_natural"]]
    assert [(j.stage, j.job, j.mode, j.gate) for j in kc.read_stages() if j.stage in (PILOT, ANSWERS)] == [
        (PILOT, "1", "fanout", "go"), (ANSWERS, "1", "agreement", "go")]
    for stage in (PILOT, ANSWERS):
        r = tk.run_preflight("--split-rows", ROWS, "--stage", stage)
        assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (2 runs)"], r.stdout


def test_the_lists_of_the_answers_ask_for_1024_tokens_and_the_others_for_192():
    for old, slot, split, count in zip(kc.read_list(kc.LISTS_DIR / "agreement_1A.txt"), "AB", ("train", "test"), (7424, 1280), strict=True):
        new, = kc.read_list(kc.LISTS_DIR / f"{ANSWERS}_1{slot}.txt")
        assert f"--split {split} --num-prompts {count} --max-tokens 192 " in old
        assert new == old.replace("--max-tokens 192", "--max-tokens 1024") + "_natural"


def test_each_stage_has_its_limit():
    assert kc.ANSWER_LIMITS == {PILOT: LIMIT, NATURAL: LIMIT, LIGHT: LIMIT, ANSWERS: LONG}
    for stage, limit in kc.ANSWER_LIMITS.items():
        assert kc.word_settings(stage, "natural", None) == {"dataset.max_new_tokens": limit}
        assert kc.word_settings(stage, "cap20", None) == {"controller.lag_rule_surplus_cap": 20.0}
    assert kc.word_settings("s15_own", "natural", None) == {}
    assert (kc.agreement_tokens(ANSWERS), kc.agreement_tokens("agreement"), kc.agreement_tokens("pair2_agreement")) == (LONG, 192, 192)


def test_the_longest_prompt_and_answer_fit_the_context_of_the_server():
    """The longest prompt of both splits has 264 tokens with the chat template, as counted in the earlier agreement runs."""
    config = yaml.safe_load((kc.REPO_ROOT / kc.AGREEMENT_CONFIGS["natural"]).read_text(encoding="utf-8"))
    assert 264 + max(kc.ANSWER_LIMITS.values()) + kc.PAPER_DEPTH + 1 <= config["models"]["target_max_model_len"] == 4096


def test_a_natural_run_differs_from_an_older_one_in_the_limit_and_the_seed():
    """The lag rule on 40 drawn clients is a run of s15_own. Only the clients and prompts of the seed and the limit differ."""
    def seed(keys):
        return {key for key in keys if key.startswith("clients.client_classes") or key in ("dataset.seed", "simulation.seed")}
    old, new = settings("fanout_lag_n40_sync_cap20_drawn_s5011"), settings(LAG)
    assert differ(old, new) == {"dataset.max_new_tokens"} | seed(differ(old, new)) and {"dataset.seed", "simulation.seed"} <= differ(old, new)
    assert (old["dataset.max_new_tokens"], new["dataset.max_new_tokens"]) == (96, LIMIT)
    fixed = settings(FIXED)
    assert not seed(differ(new, fixed)) and fixed["dataset.max_new_tokens"] == LIMIT    # the same clients and prompts for both
    assert (fixed["controller.fixed_gamma"], fixed["simulation.min_interactivity_tps"]) == (2, 12.6)
    for cfg in (new, fixed):
        assert (cfg["experiment.warmup_seconds"], cfg["experiment.measurement_seconds"], cfg["simulation.questions_per_client"]) == (30.0, 120.0, 20)


def test_the_word_stands_beside_no_other_length():
    assert "both set the length" in kc.words_problem("lag", ["natural", "cnn"])
    assert kc.words_problem("lag", ["drawn", "natural"]) is None


# --- the two main stages and their settings ---------------------------------------------------------------------------------------------------

NAMES = ("fixed_depth_2", "fixed_depth_3", "wisp", "goodspeed", "target_lift", "windowed_fairness")


def choose(script, settings_by_load):
    """Writes settings into the copy of the kit, as an editor would, and its lists."""
    path = script.repo / "scripts/s8/s8_common.py"
    text = path.read_text(encoding="utf-8")
    for n, values in settings_by_load.items():
        row = ", ".join(f'"{name}": {value!r}' for name, value in zip(NAMES, values, strict=True))
        text, count = re.subn(rf'^    {n}: \{{"fixed_depth_2": .*\}},$', f"    {n}: {{{row}}},", text, flags=re.M)
        assert count == 1
    path.write_text(text, encoding="utf-8")
    r = script("balanced_lists.py")
    assert r.returncode == 0, r.stderr


def test_a_stage_without_its_settings_is_refused(submit):  # noqa: F811
    def run_in_repo(name, *args):
        return subprocess.run([sys.executable, "-B", str(submit.repo / "scripts/s8" / name), *args],
                              capture_output=True, text=True, cwd=str(submit.repo), check=False)
    run_in_repo.repo = submit.repo
    choose(run_in_repo, {n: (None,) * 6 for n in (8, 16, 40, 64)})
    submit.git("commit", "-q", "-a", "-m", "clear settings")
    for stage, loads in ((NATURAL, (40, 64)), (LIGHT, (8, 16))):
        r = submit(stage, "go")
        assert r.returncode == 1 and "nothing submitted" in r.stderr and submit.sent() == 0
        assert f"stage {stage} cannot run: not chosen yet in NATURAL_SETTINGS" in r.stdout
        for n in loads:
            for name in NAMES:
                assert f"{name} at N = {n}" in r.stdout


def test_the_shipped_main_stages_pass_preflight():
    for stage, loads in ((NATURAL, (40, 64)), (LIGHT, (8, 16))):
        assert set(kc.PLANS[stage].arms) == set(loads) and not kc.PLANS[stage].unset
        r = tk.run_preflight("--split-rows", ROWS, "--stage", stage)
        assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (90 runs)"], r.stdout
    r = tk.run_preflight("--split-rows", ROWS)
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (1468 runs)"], r.stdout


def test_with_their_settings_the_two_stages_have_every_method_in_every_job(kit):  # noqa: F811
    script = kit()
    old = {path.name: path.read_text(encoding="utf-8") for folder in ("lists", "configs") for path in (script.repo / "scripts/s8" / folder).iterdir() if path.is_file()}
    choose(script, CHOSEN)
    limits = {j.stage: int(j.time[:2]) for j in kc.read_stages() if j.stage in (NATURAL, LIGHT)}
    for stage, loads in ((NATURAL, (40, 64)), (LIGHT, (8, 16))):
        r = check(script, stage)
        assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (90 runs)"], r.stdout
        for job in range(1, 6):
            lines = [kc.read_list(script.lists / f"{stage}_{job}{slot}.txt") for slot in "AB"]
            tags = [[kc.tag_of(kc.split_words(line)) for line in slot] for slot in lines]
            assert sorted(sum(tags, [])) == sorted(f"{head}_s{5200 + job}" for n in loads for head in heads(n))
            assert all(f"--config scripts/s8/configs/drawn_{5200 + job}.yaml " in line and "dataset.max_new_tokens=512" in line for line in sum(lines, []))
            hours = max(sum(kc.NATURAL_MINUTES[int(re.search(r"_n(\d+)_", tag)[1])] for tag in slot) for slot in tags) / 60
            assert hours < 0.75 * limits[stage], (stage, job, hours)
    r = check(script)
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (1468 runs)"], r.stdout    # 1288 + 180
    new = {path.name: path.read_text(encoding="utf-8") for folder in ("lists", "configs") for path in (script.repo / "scripts/s8" / folder).iterdir() if path.is_file()}
    assert new.keys() == old.keys() and {name for name in old if new[name] != old[name]} == {
        f"{stage}_{job}{slot}.txt" for stage in (NATURAL, LIGHT) for job in range(1, 6) for slot in "AB"}


def test_another_limit_of_the_two_stages_is_a_change_of_one_line(kit):  # noqa: F811
    """With 768 the lists of both change, those of the pilot and of the answers do not, and lists with 512 are refused."""
    script = kit()
    choose(script, CHOSEN)
    pilot = (script.lists / f"{PILOT}_1A.txt").read_text(encoding="utf-8")
    path = script.repo / "scripts/s8/s8_common.py"
    text, old = path.read_text(encoding="utf-8"), '("s17_natural", "s17_light"), 512)'
    assert text.count(old) == 1
    path.write_text(text.replace(old, old.replace("512", "768")), encoding="utf-8")
    r = check(script, NATURAL)
    assert r.returncode == 1 and "dataset.max_new_tokens = 512, expected 768" in r.stdout, r.stdout
    assert script("balanced_lists.py").returncode == 0
    for stage, runs in ((NATURAL, 90), (LIGHT, 90), (PILOT, 2), (ANSWERS, 2)):
        r = check(script, stage)
        assert r.returncode == 0 and r.stdout.splitlines() == [f"PREFLIGHT OK ({runs} runs)"], r.stdout
    assert all("max_new_tokens=768" in line for stage in (NATURAL, LIGHT) for line in kc.read_list(script.lists / f"{stage}_3B.txt"))
    assert (script.lists / f"{PILOT}_1A.txt").read_text(encoding="utf-8") == pilot and "max_new_tokens=512" in pilot


def test_one_setting_that_is_not_chosen_holds_back_its_stage_only(kit):  # noqa: F811
    script = kit()
    choose(script, {**CHOSEN, 64: (7.65, 5.61, 10.8, None, 6.885, 6e5)})
    r = check(script, NATURAL)
    assert r.returncode == 1 and "not chosen yet in NATURAL_SETTINGS of s8_common.py: goodspeed at N = 64\n" in r.stdout, r.stdout
    assert check(script, LIGHT).returncode == 0


def test_a_method_missing_in_a_job_or_with_other_clients_is_refused(kit):  # noqa: F811
    script = kit()
    choose(script, CHOSEN)
    path = script.lists / f"{NATURAL}_1A.txt"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    for changed, message in (("".join(lines[1:]), kc.tag_of(kc.split_words(lines[0]))),
                             (text.replace("drawn_5201.yaml", "drawn_5202.yaml", 1), "dataset.seed = 5202, expected 5201"),
                             (text.replace("questions_per_client=20", "questions_per_client=19", 1), "questions_per_client = 19")):
        assert changed != text
        path.write_text(changed, encoding="utf-8")
        r = check(script, NATURAL)
        assert r.returncode == 1 and message in r.stdout, r.stdout


# --- lines that preflight refuses ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stage, name, old, new, message", [
    (PILOT, "s17_pilot_1A.txt", "max_new_tokens=512", "max_new_tokens=96", "dataset.max_new_tokens = 96, expected 512"),
    (PILOT, "s17_pilot_1A.txt", "--set dataset.max_new_tokens=512 ", "", "dataset.max_new_tokens = 96, expected 512"),
    (PILOT, "s17_pilot_1A.txt", "_natural_", "_", "is not a run of stage s17_pilot"),
    (PILOT, "s17_pilot_1B.txt", "drawn_5200.yaml", "drawn_5201.yaml", "dataset.seed = 5201, expected 5200"),
    (PILOT, "s17_pilot_1B.txt", "--config scripts/s8/configs/drawn_5200.yaml ", "", "clients.client_classes."),
    (PILOT, "s17_pilot_1B.txt", "fixed_gamma=2", "fixed_gamma=3", "fixed_gamma = 3, expected 2"),
    ("s15_own", "s15_own_1A.txt", "--tag ", "--set dataset.max_new_tokens=512 --tag ", "dataset.max_new_tokens = 512, expected 96"),
    (ANSWERS, "s17_answers_1A.txt", "--max-tokens 1024", "--max-tokens 512", "--max-tokens 512, layout says 1024"),
    (ANSWERS, "s17_answers_1B.txt", "--num-prompts 1280", "--num-prompts 1319", "--num-prompts 1319, layout says 1280"),
    ("agreement", "agreement_1A.txt", "--max-tokens 192", "--max-tokens 512", "--max-tokens 512, layout says 192")])
def test_preflight_refuses_a_wrong_line(tmp_path, stage, name, old, new, message):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    path = lists / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    r = tk.run_preflight("--split-rows", ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_preflight_misses_a_run_of_the_pilot(tmp_path):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    (lists / "s17_pilot_1B.txt").write_text("", encoding="utf-8")
    r = tk.run_preflight("--split-rows", ROWS, "--stage", PILOT, "--lists-dir", str(lists))
    assert r.returncode == 1 and FIXED in r.stdout, r.stdout


def test_submit(submit):  # noqa: F811
    for count, stage in enumerate((PILOT, ANSWERS), 1):
        r = submit(stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr
        r = submit(stage, "go")
        assert r.returncode == 0 and "PREFLIGHT OK (2 runs)" in r.stdout and submit.sent() == count, r.stdout + r.stderr
    (submit.repo / "scripts/s8/configs/drawn_5200.yaml").write_text("x: 1\n", encoding="utf-8")
    for stage in (PILOT, ANSWERS):
        r = submit(stage, "go")
        assert r.returncode == 1 and "drawn_5200.yaml" in r.stderr and "the worktree is changed" in r.stderr and submit.sent() == 2


def test_submit_one_job(submit):  # noqa: F811
    log = submit.repo.parent / "sbatch.log"
    for bad in ("99", "01"):
        r = submit(PILOT, "go", bad)
        assert r.returncode == 2 and f"unknown job {bad}" in r.stderr and submit.sent() == 0
    r = submit(PILOT, "go", "1")
    assert r.returncode == 0 and "PREFLIGHT OK (2 runs)" in r.stdout and submit.sent() == 1, r.stdout + r.stderr
    assert f"--job-name=s8_{PILOT}_1 " in log.read_text(encoding="utf-8")

    def run_in_repo(name, *args):
        return subprocess.run([sys.executable, "-B", str(submit.repo / "scripts/s8" / name), *args],
                              capture_output=True, text=True, cwd=str(submit.repo), check=False)
    run_in_repo.repo = submit.repo
    choose(run_in_repo, CHOSEN)
    submit.git("commit", "-q", "-a", "-m", "choose settings")
    log.unlink()

    r = submit(NATURAL, "go", "99")
    assert r.returncode == 2 and "unknown job 99" in r.stderr and submit.sent() == 0
    r = submit(NATURAL, "go", "1")
    assert r.returncode == 0 and "PREFLIGHT OK (90 runs)" in r.stdout and submit.sent() == 1, r.stdout + r.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and f"--job-name=s8_{NATURAL}_1 " in lines[0] and f"{NATURAL}_1A.txt" in lines[0]
    log.unlink()

    r = submit(NATURAL, "go")
    assert r.returncode == 0 and "PREFLIGHT OK (90 runs)" in r.stdout and submit.sent() == 5, r.stdout + r.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    assert [f"--job-name=s8_{NATURAL}_{job} " in line for job, line in zip(range(1, 6), lines, strict=True)] == [True] * 5


# --- the program and the packager ------------------------------------------------------------------------------------------------------------------

def length_of(question):
    """The tokens of an answer without a limit, with the end token: 1 to 640."""
    return 1 + zlib.crc32(f"answer {question}".encode()) % 640


class _Ending(tk._FakeTarget):
    """The made-up verifier with answers that end: the first token of a context names the question."""

    def build_context_token_ids(self, prompt, history):
        return [1000 + int(prompt[1:]), *[1] * 19, *history]

    def verify_batch_sync(self, payload):
        results = super().verify_batch_sync(payload)
        for (context, draft, remaining), result in zip(payload, results):
            left = length_of(context[0] - 1000) - (len(context) - 20)
            if result.accepted_length + 1 >= left:
                result.accepted_length = left - 1
                result.committed_token_ids = [*[7] * (left - 1), END][:remaining]
                result.acceptance_probabilities = [1.0] * (left - 1) + [0.0] * (left - 1 < len(draft.token_ids))
                result.reached_eos = END in result.committed_token_ids
        return results


class _Draft(tk._FakeDraft):
    @staticmethod
    def cache_stats():
        return {"cached_clients": 0, "cached_tokens": 0}


@pytest.fixture
def natural_run(_simulator, legacy_path, monkeypatch, tmp_path):  # noqa: F811
    """natural_run(tag) runs a line of the pilot through the program and the packager: (rounds, sanity, exit code, raw folder, packed columns)."""
    program = _simulator.EdgeSpecSimulator
    monkeypatch.setattr(tk, "_FakeTarget", _Ending)
    monkeypatch.setattr(tk, "_FakeDraft", _Draft)
    monkeypatch.setattr(_simulator, "EdgeSpecSimulator", functools.partial(program, detailed_log=True))    # as scripts/v2_smoke.py

    def run(tag, **options):
        rounds, sanity, code, runs = tf.run_and_pack(_simulator, monkeypatch, tmp_path, tag, PILOT, **options)
        members = tk._members(tmp_path / f"packages/s8_{PILOT}_all.tar.gz")
        packed = tk._csv_rows(members[f"s8_{PILOT}_all/{tag}/rounds_reduced.csv.gz"])
        return rounds, sanity, code, runs, packed
    return run


@pytest.mark.parametrize("tag", [LAG, FIXED])
def test_a_run_through_the_program_and_the_packager(natural_run, tag):
    rounds, sanity, code, runs, packed = natural_run(tag)
    assert sanity["problems"] == "none" and code == 0
    assert cdo.main(["--stage", PILOT, str(runs)]) == 0
    assert len(packed) == len(rounds) and {*pr.WORK_COLUMNS, *pr.TOKEN_COLUMNS} <= set(packed[0]) and sanity["missing_columns"] == "none"
    assert len(pr.WORK_COLUMNS) == 10 and all(row[column] for row in packed for column in pr.WORK_COLUMNS)
    # the counts of sanity.txt, from the lengths that the made-up model has
    done, open_answers = [], 0
    for (_, prompt), rows in rounds.groupby(["client_id", "prompt"]):
        tokens, wanted = int(rows["useful_tokens"].sum()), length_of(int(prompt[1:]))
        assert tokens <= min(wanted, LIMIT)
        if tokens == min(wanted, LIMIT):
            done.append((tokens, wanted <= LIMIT))
        else:
            open_answers += 1
    ended = sum(end for _, end in done)
    assert 0 < ended < len(done) and 0 < open_answers <= 40
    assert {key: int(sanity[key]) for key in ("answers_started", "answers_finished", "answers_ended_by_end_token", "answers_cut_at_limit")} == {
        "answers_started": len(done) + open_answers, "answers_finished": len(done), "answers_ended_by_end_token": ended, "answers_cut_at_limit": len(done) - ended}
    assert float(sanity["answers_share_cut"]) == pytest.approx(1 - ended / len(done), abs=5e-5)
    lengths = pd.Series([tokens for tokens, _ in done])
    assert [float(x) for x in sanity["answer_tokens_min_median_mean_max"].split(", ")] == pytest.approx(
        [lengths.min(), lengths.median(), lengths.mean(), lengths.max()], abs=0.051)
    later = rounds[rounds["batch_start_ms"] >= 30000.0]
    new = Counter(later[later["round_id"] == 0]["verification_batch_id"])
    assert (int(sanity["batches_after_warmup"]), int(sanity["batches_with_a_new_question"])) == (later["verification_batch_id"].nunique(), len(new))
    assert float(sanity["new_questions_in_such_a_batch_mean"]) == pytest.approx(sum(new.values()) / len(new), abs=5e-4)
    assert not any(word in key for key in sanity for word in ("goodput", "batch_size", "throughput", "latency"))


def test_a_broken_answer_is_a_problem_of_the_package(natural_run):
    """Each change of the good rounds of a run, and the problem that it must give. Without a change there is none."""
    rounds, *_ = natural_run(LAG)
    good = rounds.reset_index(drop=True)
    text = good.assign(**{name: good[name].map(str) for name in ("committed_token_ids", "proposed_token_ids", "history_token_ids")})
    counts, problems = pr.natural_answers(text, LIMIT)
    assert problems == [] and counts["answers_finished"] > 20
    assert f"answers: rounds with a limit other than 768: {len(text)}" in pr.natural_answers(text, 768)[1]    # the limit of another stage
    client = text[text["client_id"] == 0].sort_values("draft_start_ms")
    last = client[client["reached_eos"]].index[0]                                   # the last round of an answer that ended
    middle = client[(client["round_id"] == 1)].index[0]
    long = text[(text["accepted_length"] >= 1) & ~text["reached_eos"]].index[0]
    question = client[client["round_id"] == 0].index[1]                             # the first round of the second question
    before = client.loc[client.index[list(client.index).index(question) - 1]]

    def change(**cells):
        out = text.copy()
        for name, (row, value) in cells.items():
            out.loc[row, name] = value
        return out
    cases = {
        "rounds with a limit other than 512": text.assign(max_new_tokens=96),
        "rounds whose number is not their place": text.drop(index=middle),
        "rounds whose tokens do not add up": change(generated_for_sample=(middle, 400)),
        "rounds with another number of tokens than they count": change(committed_token_ids=(long, "[7]" if text.at[long, "useful_tokens"] != 1 else "[7, 7]")),
        "rounds that did not start from the tokens of this answer alone": change(history_token_ids=(question, before["history_token_ids"])),
        "rounds that accepted other tokens than were drafted": change(proposed_token_ids=(long, str([8] * int(text.at[long, "gamma"])))),
        "rounds that accepted more tokens than were drafted": change(gamma=(long, 0)),
        "rounds after which a finished answer went on": change(reached_eos=(middle, True)),
        "answers that stopped before the end token and the limit": change(reached_eos=(last, False)),
        "questions that came twice": text.assign(sample_id=text["sample_id"].where(text["client_id"] != 1, text["sample_id"].iloc[0])),
        "questions with the prompt of the one before": text.assign(prompt="p0"),
        "the end token has 2 ids": change(committed_token_ids=(last, text.at[last, "committed_token_ids"].replace(f"{END}]", "3]"))),
        "rounds with the end token before their last token": change(committed_token_ids=(long, str([END] * int(text.at[long, "useful_tokens"])))),
        "work_batch_ms is empty in 1 rounds": change(work_batch_ms=(middle, float("nan"))),
        "the answers were not checked, columns missing: history_token_ids": text.drop(columns="history_token_ids"),
    }
    for message, broken in cases.items():
        found = "; ".join(pr.natural_answers(broken, LIMIT)[1])
        assert message in found, (message, found)


def test_a_run_with_the_usual_limit_does_not_pass_as_a_natural_one(natural_run):
    def usual(cfg):
        cfg["dataset"]["max_new_tokens"] = 96
    _, sanity, code, *_ = natural_run(LAG, change=usual)
    assert code == 1 and "dataset.max_new_tokens is 96, the list line says 512" in sanity["problems"] and "rounds with a limit other than 512" in sanity["problems"]


def test_a_run_without_the_timers_does_not_pass(natural_run, monkeypatch):
    """Rounds of a program without the columns: they are named as missing."""
    read = pr.read_raw_rounds
    monkeypatch.setattr(pr, "read_raw_rounds", lambda path: read(path).drop(columns=pr.WORK_COLUMNS))
    _, sanity, code, *_ = natural_run(FIXED)
    assert code == 1 and f"columns missing: {','.join(pr.WORK_COLUMNS)}" in sanity["problems"]


# --- the answers of the model alone ----------------------------------------------------------------------------------------------------------------

def pack_answers(tmp_path, lengths, change=lambda rows, info: rows, exit_code=0, clean=True):
    """lengths: (tokens, whether the last one is the end token) of each prompt. Packs them as an output of agreement_by_position.py."""
    tag = "agreement_test_natural"
    stages, lists, outdir = tk._fake_stage(tmp_path, ANSWERS, [tag])
    stages.write_text(stages.read_text().replace(" native ", " agreement "), encoding="utf-8")
    meta = outdir / "runs" / f"{tag}.meta"
    meta.write_text(meta.read_text().replace("exit=0", f"exit={exit_code}"), encoding="utf-8")
    info = {"split": "test", "num_prompts": len(lengths), "prompt_catalog_sha256": "x", "max_tokens": LONG, "tree_clean": clean}
    rows = change(pd.DataFrame([{"split": "test", "sample_id": f"gsm8k-test-{k}", "catalog_index": k, "context_tokens": 60, "pos": pos, "target_token_id": 7,
                                 "draft_token_id": 7, "match": 1, "target_is_eos": int(ended and pos == count - 1), "continuation_tokens": count}
                                for k, (count, ended) in enumerate(lengths) for pos in range(count)]), info)
    run = outdir / "runs" / tag
    shutil.rmtree(run / "raw")
    with gzip.open(run / "gsm8k_test_agreement_by_position.csv.gz", "wt", encoding="utf-8") as handle:
        rows.to_csv(handle, index=False)
    (run / "meta.json").write_text(json.dumps(info), encoding="utf-8")
    code = pr.package_stage(ANSWERS, outdir, tmp_path / "packages", None, stages_file=stages, lists_dir=lists)
    members = tk._members(tmp_path / f"packages/s8_{ANSWERS}_all.tar.gz")
    assert f"s8_{ANSWERS}_all/{tag}/gsm8k_test_agreement_by_position.csv.gz" in members
    return code, tk._sanity(members, tag, ANSWERS)


GOOD = [(100, True), (600, True), (LONG, True), (LONG, False)]


def test_the_package_of_the_answers_has_their_lengths(tmp_path):
    code, sanity = pack_answers(tmp_path, GOOD)
    assert code == 0 and sanity["problems"] == "none"
    assert {key: value for key, value in sanity.items() if key.startswith("answer")} == {
        "answers": "4", "answers_ended_by_end_token": "3", "answers_cut_at_limit": "1", "answers_share_cut": "0.2500",
        "answer_tokens_min_median_mean_max": "100, 812, 687.0, 1024"}


def _with(info_change):
    return lambda rows, info: (info.update(info_change), rows)[1]


@pytest.mark.parametrize("lengths, options, message", [
    (GOOD, {"change": _with({"max_tokens": 192})}, "max_tokens=192, not 1024"),
    (GOOD, {"change": _with({"max_tokens": LIMIT})}, "max_tokens=512, not 1024"),
    ([*GOOD, (LIMIT, False)], {}, "answers that stopped before the end token and the limit: 1"),
    ([*GOOD, (1100, True)], {}, "answers beyond the limit: 1"),
    (GOOD, {"change": lambda rows, info: rows.assign(target_is_eos=rows["target_is_eos"].where(rows.index != 5, 1))}, "positions with the end token before the last one: 1"),
    (GOOD, {"change": lambda rows, info: rows.drop(index=5)}, "positions are missing"),
    (GOOD, {"change": _with({"num_prompts": 5})}, "answers: 4 of 5 prompts"),
    (GOOD, {"exit_code": 1}, "exit=1"), (GOOD, {"clean": False}, "tree_clean=no")])
def test_wrong_answers_are_a_problem_of_the_package(tmp_path, lengths, options, message):
    code, sanity = pack_answers(tmp_path, lengths, **options)
    assert code == 1 and message in sanity["problems"], sanity["problems"]


# --- README ----------------------------------------------------------------------------------------------------------------------------------------

README = "## Main runs with natural answers"


def test_the_readme_starts_with_the_stages_of_this_commit():
    text = (KIT / "README.md").read_text(encoding="utf-8")
    opening = text[:text.index("\n## ")]
    assert set(re.findall(r"`(s\d+_\w+)`", opening)) == {PILOT, ANSWERS, NATURAL, LIGHT} and "`s17-natural`" in opening
    assert "two main stages, 180 runs in\n10 jobs: `s17_natural` and `s17_light`" in opening
    assert {j.stage for j in kc.read_stages() if j.stage.startswith(("s13_", "s15_", "s17_")) and j.gate == "go"} == {PILOT, ANSWERS, NATURAL, LIGHT}
    assert re.findall(r"^## .*$", text, re.M)[:3] == [README, "## Pilot of the natural answers", "## README of the second group of `s15-full`"]


def test_the_readme_gives_the_steps_in_order():
    env, text = "bash scripts/s8/python_env_s8.sh scripts/s8/", tk._readme_section(README)
    commands = [line.split("   #")[0].strip() for block in text.split("```")[1::2] for line in block.removeprefix("bash\n").splitlines()]
    assert [line for line in commands if line.startswith(("bash ", "git "))] == [
        "git fetch origin", "git worktree add <new worktree> <commit named in the message>", "git rev-parse --short=7 HEAD", "git status --short",
        f"{env}preflight.py --split-rows {ROWS}", f"bash scripts/s8/submit_s8.sh {NATURAL} go", f"bash scripts/s8/submit_s8.sh {LIGHT} go",
        f'{env}check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${{st}}_overlap.txt"; echo "overlap exit=$?"',
        f'{env}package_runs.py "$st" --dest "$P"']
    assert "PREFLIGHT OK (90 runs), then 5 jobs, about 3.8 h each" in text
    assert "PREFLIGHT OK (90 runs), then 5 jobs, about 2.0 h each" in text
    assert "`natural`" in text and "`drawn`" in text


def test_the_setup_check_of_the_readme_passes():
    line, = (line for line in tk._readme_section(README).splitlines() if "preflight.py --split-rows" in line)
    command, comment = line.split("   #")
    r = tk.run_preflight(*command.split("preflight.py ")[1].split())
    assert r.returncode == 0 and r.stdout.splitlines() == [re.search(r"PREFLIGHT OK \(\d+ runs\)", comment)[0]], r.stdout
