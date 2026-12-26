"""The words for the added parts of the controller, for other clients and for long runs: what preflight accepts, what the package keeps
and checks, and the order that balanced_lists.py finds."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tests"))

import balanced_lists as bl  # noqa: E402
import check_draft_overlap as cdo  # noqa: E402
import compare_run_config as crc  # noqa: E402
import package_runs as pr  # noqa: E402
import preflight as pf  # noqa: E402
import s8_common as kc  # noqa: E402
import test_kit as tk  # noqa: E402
import test_stall_event_package as base  # noqa: E402
from test_cnn_stages import MISSING, kit, population_of  # noqa: E402, F401
from test_kit import _simulator, isolated_modules, legacy_path  # noqa: E402, F401

ADD, WITHOUT_FIRST = "add-k0.3half-first-stallfix-ratio", "add-k0.3half-stallfix-ratio"
JOINED = "add-k0.3half-first-shared-stallfix-ratio"     # for clients that join
SHARED = {"controller.lag_rule_shared_acceptance"}
SHORTENED = "add-k0.3half-first-shared-stallfix-ratio-shorten"   # in one short stage
NATIVE = "add-k0.3half-first-shared-stallfix-natratio"            # under the native verifier
CONSTANTS = tuple(f"add-k{constant}half-first-stallfix-ratio" for constant in ("0.15", "0.6"))
SHORTEN = {"controller.lag_rule_shorten_to_fit"}
ROWS = "train=7473,test=1319,cnn_dailymail/test=11490"
Arm = kc.S12Arm


# --- combinations ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm, words, message", [
    ("lag", "sync cap20", None), ("lift", "sync", None), ("lift", "", None),
    *(("lag", f"sync cap20 {word}", None) for word in ("k0.3half", "first", "order", "shared", "stallfix", "ratio", "shorten", "natratio", ADD, WITHOUT_FIRST, JOINED, SHORTENED, NATIVE, *CONSTANTS)),
    ("lag", f"sync cap20 {WITHOUT_FIRST} dyn510", None), ("lift", "sync mixed", None), ("goodspeed", "sync gs600", None),
    ("lag", f"sync cap20 {ADD} train long450", None),
    ("lag", "sync cap20 first ratio", "unknown combination first + ratio"),
    ("lag", "sync cap20 ratio ratio", "unknown combination ratio + ratio"),
    ("lag", f"sync cap20 {ADD} first", f"unknown combination {ADD} + first"),
    ("lag", f"sync cap20 {ADD} {WITHOUT_FIRST}", "unknown combination"), ("lag", f"sync cap20 {ADD} shared", f"unknown combination {ADD} + shared"),
    ("lag", "sync cap20 first order", "unknown combination first + order"),
    ("lift", "sync ratio", "the word ratio needs the arm lag"), ("lag", "cap20 stallfix", "and the word sync"),
    ("lag", "sync cap20 long450", "long450 needs the word train"), ("lag", "sync cap20 mixed long300", "long300 needs the word train"),
    ("lag", "sync cap20 train long300 long450", "unknown combination long300 + long450"), ("lag", "sync cap20 mixed train long300", None)])
def test_the_known_combinations(arm, words, message):
    problem = kc.words_problem(arm, words.split())
    assert problem is None if message is None else message in problem


def test_a_word_names_the_parts_that_are_on():
    assert kc.ADDED_WORD == ADD and kc.JOIN_WORD == JOINED and kc.SHORTEN_WORD == SHORTENED
    assert list(kc.ADDED_WORDS) == [ADD, WITHOUT_FIRST, JOINED, SHORTENED, NATIVE, *CONSTANTS]
    for word, parts in kc.ADDED_WORDS.items():
        assert word.removeprefix("add-").split("-") == list(parts)
        assert kc.VARIANTS[word](None) == {key: value for part in parts for key, value in kc.SWITCHES[part].items()}
    m = kc.TAG_RE.match(f"fanout_lag_n64_sync_cap20_{WITHOUT_FIRST}_dyn510_s1")
    assert kc.tag_words(m) == ["sync", "cap20", WITHOUT_FIRST, "dyn510"]


def _set(script, name, value):
    """Changes the one line of s8_common.py that begins with this name."""
    path = script.repo / "scripts/s8/s8_common.py"
    text, count = re.subn(rf"(?m)^{name}\b[^=\n]*=[^\n]*$", lambda m: f"{name} = {value}", path.read_text(encoding="utf-8"))
    assert count == 1, name
    path.write_text(text, encoding="utf-8")


def test_the_contents_of_the_added_controller_stand_in_one_line(kit):  # noqa: F811
    """One line changes the settings and the tag of all its runs and of nothing else; the lists written before are refused."""
    script = kit()
    old = {path.name: path.read_text(encoding="utf-8") for path in script.lists.glob("s13_*.txt")}
    _set(script, "ADDED_SWITCHES", '("k0.3half", "first", "ratio")')
    r = script("preflight.py", "--split-rows", ROWS, "--stage", "s13_cnn_smoke")
    assert r.returncode == 1 and "is in no job" in r.stdout, r.stdout
    assert script("cnn_lists.py").returncode == 0
    r = script("preflight.py", "--split-rows", ROWS)
    assert r.returncode == 1 and "s13_fanout_smoke" in r.stdout, r.stdout     # its lists are those of the other program
    assert script("balanced_lists.py").returncode == 0
    r = script("preflight.py", "--split-rows", ROWS)
    assert r.returncode == 0 and "PREFLIGHT OK (1284 runs)" in r.stdout, r.stdout
    changed = 0
    for path in script.lists.glob("s13_*.txt"):
        for a, b in zip(old[path.name].splitlines(), path.read_text(encoding="utf-8").splitlines(), strict=True):
            if ADD in a or WITHOUT_FIRST in a or JOINED in a:
                assert b == a.replace(ADD, "add-k0.3half-first-ratio").replace(WITHOUT_FIRST, "add-k0.3half-ratio").replace(
                    JOINED, "add-k0.3half-first-shared-ratio").replace(
                    "--set controller.stall_repair=true ", "")
                changed += 1
            else:
                assert a == b
    assert changed == 11 + 3 + 10 + 5 + 5 + 15 + 2


def test_one_more_part_needs_two_entries(kit):  # noqa: F811
    """A made-up part with an option that no program has: its word, its settings and its place in the added controller are enough for
    the tags, the lists and the checks, and preflight names the option that is missing."""
    script = kit()
    path = script.repo / "scripts/s8/s8_common.py"
    text = path.read_text(encoding="utf-8")
    assert text.count('SWITCHES = {\n    "k0.3half"') == 1
    path.write_text(text.replace('SWITCHES = {\n    "k0.3half"', 'SWITCHES = {\n    "newpart": {"controller.made_up_option": True},\n    "k0.3half"'),
                    encoding="utf-8")
    _set(script, "ADDED_SWITCHES", '("k0.3half", "first", "stallfix", "ratio", "newpart")')
    _set(script, "LEFT_OUT", '("first", "newpart")')
    assert script("cnn_lists.py").returncode == 0
    r = script("preflight.py", "--split-rows", ROWS, "--stage", "s13_cnn_smoke")
    assert r.returncode == 1 and "does not read made_up_option" in r.stdout, r.stdout
    (script.repo / "legacy/src/edge_specsim/part.py").write_text('OPTION = "made_up_option"\n', encoding="utf-8")
    r = script("preflight.py", "--split-rows", ROWS, "--stage", "s13_cnn_smoke")
    assert r.returncode == 0 and "PREFLIGHT OK (9 runs)" in r.stdout, r.stdout
    assert script("balanced_lists.py").returncode == 0   # the new part is in the word for clients that join too
    assert "_add-k0.3half-first-shared-stallfix-ratio-newpart_dyn510_" in (script.lists / "s13_trace_1B.txt").read_text(encoding="utf-8")
    assert "_add-k0.3half-first-stallfix-ratio-newpart_cnn_" in (script.lists / "s13_cnn_smoke_1A.txt").read_text(encoding="utf-8")


def test_options_are_looked_up_in_the_source(tmp_path, monkeypatch):
    source = tmp_path / "legacy/src/edge_specsim"
    source.mkdir(parents=True)
    (source / "a.py").write_text('x = cfg.get("stall_repair")\n# lag_rule_first_requests\n', encoding="utf-8")
    monkeypatch.setattr(kc, "REPO_ROOT", tmp_path)
    assert pf.missing_options(["sync", "cap20", "cnn"]) == [] and pf.missing_options(["stallfix"]) == []
    assert pf.missing_options(["rtt200", "first"]) == ["lag_rule_first_requests", "rtt_ms_range"]
    assert pf.missing_options([ADD]) == ["lag_rule_depth_form", "lag_rule_first_requests", "lag_rule_price_profile"]
    assert pf.missing_options([JOINED]) == ["lag_rule_depth_form", "lag_rule_first_requests", "lag_rule_price_profile", "lag_rule_shared_acceptance"]


# --- a planned stage, from its arms to preflight -----------------------------------------------------------------------------------

PLANS = """{
    "s13_long": Plan("fanout", {40: (S12Arm("lag", ("sync", "cap20", ADDED_WORD, "train", "long450"), minutes=59.0),
                                     S12Arm("lag", ("sync", "cap20", "train", "long450"), minutes=59.0),
                                     S12Arm("beta1", ("sync", "betatuned", "train", "long450"), minutes=59.0),
                                     S12Arm("lift", ("sync", "train"), x=9.2, minutes=24.0))}, {"1": (8941,), "2": (8942,)}),
    "s13_clients": Plan("fanout", {32: (S12Arm("lag", ("sync", "cap20", added_word("first"), "rtt200")), S12Arm("lag", ("sync", "cap20", "mixed")),
                                        S12Arm("fcfs_depth4", ("sync", "rtt200")), S12Arm("lag", ("sync", "cap20", "k0.3half")))}, {"1": (8921, 8922)}),
    "s13_dyn": Plan("fanout", {64: (S12Arm("lag", ("sync", "cap20", added_word("first"), "dyn510"), minutes=66.0),
                                      S12Arm("beta1", ("sync", "betatuned", "joinwarm3s", "dyn510"), minutes=66.0))}, {"1": (8911,)}),
    "s13_native": Plan("native", {128: (S12Arm("lag", ("sync", "cap20"), minutes=52.0),
                                        S12Arm("goodspeed", ("sync", "gs600"), minutes=52.0))}, {"1": (8961, 8962)}),
}""".replace("\n", " ")
JOBS = """
s13_long 1 fanout 06:00:00 go s13_long_1A.txt s13_long_1B.txt
s13_long 2 fanout 06:00:00 go s13_long_2A.txt s13_long_2B.txt
s13_clients 1 fanout 05:00:00 go s13_clients_1A.txt s13_clients_1B.txt
s13_dyn 1 fanout 04:00:00 go s13_dyn_1A.txt s13_dyn_1B.txt
s13_native 1 native 05:00:00 go s13_native_1A.txt s13_native_1B.txt
"""


@pytest.fixture
def planned(kit):  # noqa: F811
    """A copy of the kit with four planned stages. planned(stage) runs preflight on one of them."""
    script = kit()
    path = script.repo / "scripts/s8/s8_common.py"
    text = path.read_text(encoding="utf-8")
    assert text.count("def stage_mode(") == 1
    path.write_text(text.replace("def stage_mode(", f"PLANS |= {PLANS}\n\n\ndef stage_mode("), encoding="utf-8")
    r = script("balanced_lists.py")
    assert r.returncode == 0 and "Wrote 114 list files (527 runs total)" in r.stdout, r.stdout + r.stderr
    with (script.repo / "scripts/s8/stages.txt").open("a", encoding="utf-8") as handle:
        handle.write(JOBS)

    def check(stage):
        return script("preflight.py", "--split-rows", ROWS, "--stage", stage)
    check.script, check.lists = script, script.lists
    return check


def _line(lists, tag):
    line, = (line for path in lists.glob("s13_*.txt") for line in kc.read_list(path) if f"--tag {tag} " in line)
    return line


def test_planned_stages_pass_preflight(planned):
    for stage, runs in (("s13_long", 8), ("s13_clients", 8), ("s13_dyn", 2), ("s13_native", 4)):
        r = planned(stage)
        assert r.returncode == 0 and r.stdout.splitlines() == [f"PREFLIGHT OK ({runs} runs)"], r.stdout


def test_the_settings_of_the_planned_runs(planned):
    def settings(tag):
        return pf.flatten(crc.config_of_line(tag.split("_")[0], _line(planned.lists, tag)))
    long = settings(f"fanout_lag_n40_sync_cap20_{ADD}_train_long450_s8941")
    assert {key: long[key] for key in ("experiment.warmup_seconds", "experiment.measurement_seconds", "dataset.split",
                                       "simulation.questions_per_client", "simulation.population_n_max")} == {
        "experiment.warmup_seconds": 30.0, "experiment.measurement_seconds": 420.0, "dataset.split": "train",
        "simulation.questions_per_client": 116, "simulation.population_n_max": 64}
    assert "simulation.cycle_prompts" not in long     # no question comes twice
    usual = settings("fanout_lift_n40_sync_train_x9.2_s8941")
    assert (usual["experiment.measurement_seconds"], usual["dataset.split"], usual["simulation.min_interactivity_tps"]) == (120.0, "train", 9.2)
    clients = settings(f"fanout_lag_n32_sync_cap20_{WITHOUT_FIRST}_rtt200_s8921")
    assert clients["clients.rtt_ms_range"] == [200.0, 200.0] and "controller.lag_rule_first_requests" not in clients
    assert clients["controller.lag_rule_price_profile.per_position_ms"] == 1.701 and "clients.draft_speed_factors" not in clients
    assert settings("fanout_lag_n32_sync_cap20_mixed_s8921")["clients.draft_speed_factors"] == [2.0, 0.5]
    trace = settings("fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510_s8911")
    old = pf.flatten(crc.config_of_line("fanout", crc.line_of_tag("fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510_s3501")[2]))
    assert {key for key in trace | old if trace.get(key) != old.get(key)} == {"simulation.seed", "simulation.output_csv"}
    native = settings("native_goodspeed_n128_tail8_sync_gs600_s8961")
    old = pf.flatten(crc.config_of_line("native", crc.line_of_tag("native_goodspeed_n128_tail8_sync_gs600_s3301")[2]))
    assert {key for key in native | old if native.get(key) != old.get(key)} == {"simulation.seed", "simulation.output_csv"}


@pytest.mark.parametrize("stage, tag, old, new, message", [
    ("s13_long", f"fanout_lag_n40_sync_cap20_{ADD}_train_long450_s8941", "--measurement-seconds 420", "--measurement-seconds 120",
     "experiment.measurement_seconds = 120.0, expected 420.0"),
    ("s13_long", "fanout_lift_n40_sync_train_x9.2_s8941", "questions_per_client=116", "questions_per_client=20",
     "simulation.questions_per_client = 20, expected 116"),
    ("s13_long", f"fanout_lag_n40_sync_cap20_{ADD}_train_long450_s8941", "--tag ", "--set simulation.cycle_prompts=true --tag ",
     "simulation.cycle_prompts = True"),
    ("s13_long", f"fanout_lag_n40_sync_cap20_{ADD}_train_long450_s8941", "_train_long450_", "_long450_", "long450 needs the word train"),
    ("s13_clients", f"fanout_lag_n32_sync_cap20_{WITHOUT_FIRST}_rtt200_s8921", "[200.0,200.0]", "[15.0,100.0]",
     "clients.rtt_ms_range = [15.0, 100.0], expected [200.0, 200.0]"),
    ("s13_clients", "fanout_lag_n32_sync_cap20_mixed_s8921", "[2.0,0.5]", "[0.5,2.0]", "clients.draft_speed_factors = [0.5, 2.0], expected [2.0, 0.5]"),
    ("s13_clients", "fanout_lag_n32_sync_cap20_mixed_s8921", "_mixed_", "_", "is not a run of stage s13_clients"),
    ("s13_native", "native_goodspeed_n128_tail8_sync_gs600_s8961", "budget_tokens=600", "budget_tokens=500", "budget_tokens = 500, expected 600"),
])
def test_preflight_refuses_a_wrong_line_of_a_planned_stage(planned, stage, tag, old, new, message):
    path, = (path for path in planned.lists.glob(f"{stage}_*.txt") if f"--tag {tag} " in path.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    at, = (i for i, line in enumerate(lines) if f"--tag {tag} " in line)
    assert old in lines[at]
    lines[at] = lines[at].replace(old, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = planned(stage)
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_a_job_with_too_little_time_is_refused(planned):
    """Two or three runs of 59 min in one slot need more than two thirds of 2:30."""
    path = planned.script.repo / "scripts/s8/stages.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("s13_long 1 fanout 06:00:00", "s13_long 1 fanout 02:30:00"), encoding="utf-8")
    r = planned("s13_long")
    assert r.returncode == 1 and re.search(r"!! s13_long_1[AB]\.txt: planned for \d+ min, more than 67% of the limit 02:30:00 of job 1", r.stdout), r.stdout


@pytest.mark.parametrize("word", ["mixed", "rtt200", "late20", "stall20never", "betatuned1e6", "ratio", "first", "stallfix", "k0.3half", "order", "shared", ADD, WITHOUT_FIRST, JOINED, "train"])
def test_the_new_words_stay_out_of_every_older_stage(tmp_path, word):
    r = tk.run_preflight("--split-rows", ROWS, "--stage", "s12_depths_fanout", "--lists-dir", str(
        tk._lists_with(tmp_path, "s12_depths_fanout_1A.txt", lambda line: line.replace("_sync_cap20_", f"_sync_cap20_{word}_"))))
    assert r.returncode == 1 and "is not a run of stage s12_depths_fanout" in r.stdout, r.stdout


# --- the stages with the added controller and its rivals ----------------------------------------------------------------------------

P, F, F0 = "fanout_lag_n{}_sync_cap20", f"fanout_lag_n{{}}_sync_cap20_{ADD}", f"fanout_lag_n{{}}_sync_cap20_{WITHOUT_FIRST}"
# Written out: stage -> (verifier, limit, seeds of every job, tags without the seed)
MAIN = {
    "s13_trace": ("fanout", "04:00:00", [[s] for s in range(3911, 3916)], [
        f"fanout_lag_n64_sync_cap20_{JOINED}_dyn510", F0.format(64) + "_dyn510", P.format(64) + "_dyn510", "fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510"]),
    "s13_rtt200": ("fanout", "04:00:00", [[3921, 3922, 3923], [3924, 3925]], [
        F.format(32) + "_rtt200", P.format(32) + "_rtt200", "fanout_fcfs_depth4_n32_sync_rtt200", "fanout_beta1_n32_sync_betatuned3.5e5_rtt200"]),
    "s13_mixed": ("fanout", "07:00:00", [[3931, 3932, 3933, 3934, 3935]], [F.format(64) + "_mixed_train_long300", P.format(64) + "_mixed_train_long300"]),
    "s13_steady": ("fanout", "06:00:00", [[s] for s in range(3941, 3946)], [
        F.format(24), P.format(24), "fanout_beta1_n24_sync_betatuned1e6", "fanout_lift_n24_sync_x22.5",
        F.format(32), P.format(32), "fanout_beta1_n32_sync_betatuned1e6", "fanout_lift_n32_sync_x13.36",
        F.format(40) + "_train_long450", P.format(40) + "_train_long450", "fanout_beta1_n40_sync_betatuned_train_long450",
        "fanout_lift_n40_sync_train_x12.6"]),
    "s13_stall": ("fanout", "03:00:00", [[3951, 3952, 3953]], [P.format(40) + "_stall20never", P.format(40) + "_stallfix_stall20never"]),
    "s13_light": ("fanout", "02:00:00", [[3971, 3972, 3973, 3974, 3975]], [P.format(16), "fanout_static_depth4_n16_sync"]),
}


def _tags_of_slots(stage, job):
    return [[kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{stage}_{job}{slot}.txt")] for slot in "AB"]


@pytest.mark.parametrize("stage", MAIN)
def test_the_runs_of_the_main_stages(stage):
    mode, limit, jobs, heads = MAIN[stage]
    assert [(j.job, j.mode, j.time, j.gate) for j in kc.read_stages() if j.stage == stage] == [
        (str(k), mode, limit, "closed" if stage in tk.CLOSED else "go") for k in range(1, len(jobs) + 1)]
    for job, seeds in enumerate(jobs, 1):
        slots = _tags_of_slots(stage, job)
        assert sorted(sum(slots, [])) == sorted(f"{head}_s{seed}" for head in heads for seed in seeds)
        for slot in slots:      # in each slot the seeds follow each other
            order = [int(tag.rsplit("_s", 1)[1]) for tag in slot]
            assert order == sorted(order)


def test_the_main_stages_the_articles_and_the_short_runs_are_178_runs_in_21_jobs(kit):  # noqa: F811
    stages = ["s13_trace", "s13_rtt200", "s13_cnn_fanout", "s13_mixed", "s13_steady", "s13_stall", "s13_shorten_smoke", "s13_light"]
    assert set(stages) == {*MAIN, "s13_cnn_fanout", "s13_shorten_smoke"} and sum(j.stage in stages for j in kc.read_stages()) == 21
    r = kit()("preflight.py", "--split-rows", ROWS, *(word for stage in stages for word in ("--stage", stage)))
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (178 runs)"], r.stdout


def test_the_long_runs_of_a_seed_are_in_both_slots():
    for job in range(1, 6):
        assert sorted(sum("_long450" in tag for tag in slot) for slot in _tags_of_slots("s13_steady", job)) == [1, 2]
    for slot in _tags_of_slots("s13_mixed", 1):
        assert sorted(tag.rsplit("_s", 1)[1] for tag in slot) == ["3931", "3932", "3933", "3934", "3935"]


def test_the_settings_of_the_main_stages():
    """Against an older run of the same controller: only the settings that the words name, the load and the seed differ."""
    added = {key for settings in kc.SWITCHES.values() for key in settings} - SHARED - SHORTEN
    first, load = {"controller.lag_rule_first_requests"}, {"simulation.num_clients", "simulation.min_interactivity_tps", "controller.min_interactivity_tps"}
    long = {"dataset.split", "simulation.questions_per_client", "dataset.num_questions", "experiment.measurement_seconds"}   # both lists are for 64
    rtt, scale = {"clients.rtt_ms_range"}, {"controller.beta_fair_scale"}
    small = {"simulation.questions_per_client", "simulation.population_n_max", "dataset.num_questions"}     # the usual list below N = 25
    event = {f"simulation.stall_event.{key}" for key in base.EVENT}
    lag40, lag64, fair40, lift24 = ("fanout_lag_n40_sync_cap20_s3751", "fanout_lag_n64_sync_cap20_s3751", "fanout_beta1_n40_sync_betatuned_s3401",
                                    "fanout_lift_n24_sync_x15.8_s3101")
    trace = "fanout_lag_n64_sync_cap20_dyn510_s3501"
    old = {
        "s13_trace": [(trace, added | SHARED), (trace, added - first), (trace, set()), ("fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510_s3501", set())],
        "s13_rtt200": [(lag40, load | rtt | added), (lag40, load | rtt), ("fanout_static_depth2_n40_sync_x12.6_s3751", None),
                       (fair40, load | rtt | scale)],
        "s13_mixed": [(lag64, more | long | {"clients.draft_speed_factors"}) for more in (added, set())],
        "s13_steady": [(lag40, load | small | added), (lag40, load | small), (fair40, load | small | scale), None,
                       (lag40, load | added), (lag40, load), (fair40, load | scale), None,
                       (lag40, long | added), (lag40, long), (fair40, long), None],
        "s13_stall": [(lag40, event), (lag40, event | {"controller.stall_repair"})],
        "s13_light": [("fanout_lag_n16_sync_cap20_s3301", set()), None]}     # the fixed depth: test_the_two_arms_at_light_load

    def settings(tag):
        return pf.flatten(crc.config_of_line(tag.split("_")[0], crc.line_of_tag(tag)[2]))
    for stage, (_, _, jobs, heads) in MAIN.items():
        for head, reference in zip(heads, old[stage], strict=True):
            a = settings(f"{head}_s{jobs[0][0]}")
            assert a["experiment.stop_at_measurement_end"] is True and a["experiment.warmup_seconds"] == 30.0
            window = {"dyn510": 480.0, "long300": 270.0, "long450": 420.0}
            assert a["experiment.measurement_seconds"] == next((s for word, s in window.items() if word in head), 120.0)
            if reference and reference[1] is not None:
                b = settings(reference[0])
                assert {key for key in a | b if a.get(key) != b.get(key)} == {"simulation.seed", "simulation.output_csv"} | reference[1], head
    # by hand: the values that no older run has
    lift = {tag: settings(tag) for tag in ("fanout_lift_n24_sync_x22.5_s3941", "fanout_lift_n32_sync_x13.36_s3941", "fanout_lift_n40_sync_train_x12.6_s3941")}
    assert [(a["simulation.min_interactivity_tps"], a["controller.min_interactivity_tps"], a["simulation.num_clients"],
             a["simulation.questions_per_client"], a["dataset.split"]) for a in lift.values()] == [
        (22.5, 22.5, 24, 50, "test"), (13.36, 13.36, 32, 20, "test"), (12.6, 12.6, 40, 116, "train")]
    fcfs = settings("fanout_fcfs_depth4_n32_sync_rtt200_s3921")
    assert fcfs["verification_batching.scheduler"] == "fcfs" and fcfs["controller.fixed_gamma"] == 4 and fcfs["clients.rtt_ms_range"] == [200.0, 200.0]
    assert settings("fanout_beta1_n32_sync_betatuned3.5e5_rtt200_s3921")["controller.beta_fair_scale"] == 350000.0
    joined = settings(f"fanout_lag_n64_sync_cap20_{JOINED}_dyn510_s3911")
    assert joined["controller.lag_rule_shared_acceptance"] is True and joined["controller.lag_rule_first_requests"] is True
    assert settings("fanout_beta1_n24_sync_betatuned1e6_s3941")["controller.beta_fair_scale"] == 1000000.0


def test_a_seed_that_was_used_before_is_refused(planned):
    """3751 belongs to an older stage with the fan-out verifier."""
    path = planned.script.repo / "scripts/s8/s8_common.py"
    path.write_text(path.read_text(encoding="utf-8").replace("(8911,)", "(3751,)"), encoding="utf-8")
    r = planned("s13_dyn")
    assert r.returncode == 1 and "!! s13_dyn: seed 3751 was used before, in s12_depths_fanout" in r.stdout, r.stdout
    assert kc.seeds_of_other_stages("s13_trace")[3751] == "s12_depths_fanout" and 2 in kc.seeds_of_other_stages("s13_trace")
    assert kc.seeds_of_other_stages("s12_limits_native64").get(3751) is None     # the native verifier
    for stage in (*kc.PLANS, *kc.CNN_STAGES):
        assert not kc.seeds_of_other_stages(stage).keys() & {seed for seeds in kc.JOB_SEEDS[stage].values() for seed in seeds}


# --- the short stage of the added parts ------------------------------------------------------------------------------------------------

SMOKES = {("s13_fanout_smoke", "A"): [f"fanout_lag_n64_sync_cap20_{ADD}_dynsmoke_s3900", "fanout_lag_n40_sync_cap20_stallfix_late20_s3900"],
          ("s13_fanout_smoke", "B"): [f"fanout_lag_n32_sync_cap20_{ADD}_rtt200_s3900", f"fanout_lag_n64_sync_cap20_{ADD}_mixed_s3900"]}


def test_the_runs_of_the_short_stage(kit):  # noqa: F811
    script = kit()
    for (stage, slot), tags in SMOKES.items():
        assert [kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{stage}_1{slot}.txt")] == tags
    assert [(j.stage, j.job, j.mode, j.time, j.gate) for j in kc.read_stages() if j.stage == "s13_fanout_smoke"] == [
        ("s13_fanout_smoke", "1", "fanout", "02:00:00", "closed")]
    r = script("preflight.py", "--split-rows", ROWS, "--stage", "s13_fanout_smoke")
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (4 runs)"], r.stdout


def test_the_settings_of_the_short_stage():
    """The usual settings are those of older runs with the same clients and trace; only the words, the seed and the window differ."""
    added = {key for settings in kc.SWITCHES.values() for key in settings} - SHARED - SHORTEN
    window = {"capacity_search.warmup_seconds", "experiment.warmup_seconds", "experiment.measurement_seconds"}
    always = {"simulation.seed", "simulation.output_csv"}
    trace, late, far, mixed = (tag for key in SMOKES for tag in SMOKES[key])
    x = {"simulation.min_interactivity_tps", "controller.min_interactivity_tps", "simulation.num_clients"}
    for tag, old, more in (
            (trace, "fanout_lag_n64_sync_cap20_dyn510_s3501", window | added | {"simulation.membership_event"}),
            (late, "fanout_lag_n40_sync_cap20_s3751", window | {"controller.stall_repair"} | {f"simulation.stall_event.{key}" for key in base.EVENT}),
            (far, "fanout_lag_n40_sync_cap20_s3751", window | added | x | {"clients.rtt_ms_range"}),
            (mixed, "fanout_lag_n64_sync_cap20_s3751", window | added | {"clients.draft_speed_factors"})):
        a, b = (pf.flatten(crc.config_of_line(name.split("_")[0], crc.line_of_tag(name)[2])) for name in (tag, old))
        assert {key for key in a | b if a.get(key) != b.get(key)} == always | more, tag
        assert (a["experiment.warmup_seconds"], a["experiment.measurement_seconds"]) == (15.0, 60.0)
        assert a["experiment.stop_at_measurement_end"] is True     # a late request needs it


def test_the_runs_with_shortened_drafts(kit):  # noqa: F811
    """Two seeds side by side, one in each slot. Their settings are those of the first short run with clients that join, and only the
    batch rule, the shared acceptance and the seed are new. The parts are those of the arm in s13_trace, and the batch rule."""
    tags = [f"fanout_lag_n64_sync_cap20_{SHORTENED}_dynsmoke_s{seed}" for seed in (3961, 3962)]
    assert [(j.job, j.mode, j.time, j.gate, j.list_a, j.list_b) for j in kc.read_stages() if j.stage == "s13_shorten_smoke"] == [
        ("1", "fanout", "01:00:00", "closed", "s13_shorten_smoke_1A.txt", "s13_shorten_smoke_1B.txt")]
    assert _tags_of_slots("s13_shorten_smoke", 1) == [[tag] for tag in tags]
    for tag in tags:
        new, old = (pf.flatten(crc.config_of_line("fanout", crc.line_of_tag(name)[2])) for name in (tag, SMOKES["s13_fanout_smoke", "A"][0]))
        assert {key for key in new | old if new.get(key) != old.get(key)} == {"simulation.seed", "simulation.output_csv"} | SHORTEN | SHARED
        assert new["controller.lag_rule_shorten_to_fit"] is True and new["controller.lag_rule_shared_acceptance"] is True and new["simulation.seed"] == int(tag[-4:])
    trace = pf.flatten(crc.config_of_line("fanout", crc.line_of_tag(f"fanout_lag_n64_sync_cap20_{JOINED}_dyn510_s3911")[2]))
    parts = {key for settings in kc.SWITCHES.values() for key in settings} - SHORTEN
    assert {key: new.get(key) for key in parts} == {key: trace.get(key) for key in parts}
    r = kit()("preflight.py", "--split-rows", ROWS, "--stage", "s13_shorten_smoke")
    assert r.returncode == 0 and r.stdout.splitlines() == ["PREFLIGHT OK (2 runs)"], r.stdout


def test_the_two_arms_at_light_load(tmp_path):
    """The lag rule has the settings of its arm in s13_steady but for the load, and the fixed depth those of s12_depths_fanout but for the
    load, the depth and the target. The two arms of a seed run side by side with the same clients, questions and window. A batch can hold
    every request."""
    def settings(tag):
        return pf.flatten(crc.config_of_line("fanout", crc.line_of_tag(tag)[2]))

    def other_keys(a, b):
        return {key for key in a | b if a.get(key) != b.get(key)} - {"simulation.output_csv"}
    lag, fixed = (settings(f"{head}_s3971") for head in MAIN["s13_light"][3])
    load = {"simulation.num_clients", "simulation.population_n_max", "simulation.questions_per_client", "simulation.seed"}
    target = {"simulation.min_interactivity_tps", "controller.min_interactivity_tps"}
    assert other_keys(lag, settings("fanout_lag_n24_sync_cap20_s3941")) == load | target | {"dataset.num_questions"}
    assert other_keys(fixed, settings("fanout_static_depth3_n40_sync_x5.04_s3751")) == load | target | {"controller.fixed_gamma"}
    assert fixed["controller.fixed_gamma"] == 4 and fixed["verification_batching.scheduler"] == lag["verification_batching.scheduler"] == "capacity_knapsack"
    assert {key.split(".")[0] for key in other_keys(lag, fixed)} == {"controller"}
    assert lag["simulation.questions_per_client"] == 80 and lag["experiment.measurement_seconds"] == 120.0
    assert 16 * (4 + 1) <= fixed["verification_batching.verify_token_budget"] and 16 <= fixed["verification_batching.max_batch_size"]
    for a, b in zip(*_tags_of_slots("s13_light", 1), strict=True):
        assert a.rsplit("_s", 1)[1] == b.rsplit("_s", 1)[1] and a.split("_")[1] != b.split("_")[1]


@pytest.mark.parametrize("old, new, message", [
    ("controller.fixed_gamma=4", "controller.fixed_gamma=3", "controller.fixed_gamma = 3, expected 4"),
    ("_n16_sync_s3971", "_n16_sync_cap20_s3971", "is not a run of stage s13_light"),
    ("--seeds 3971", "--seeds 3972", "simulation.seed = 3972, expected 3971"),
    ("scheduler=capacity_knapsack", "scheduler=fcfs", "scheduler = 'fcfs', expected 'capacity_knapsack'")])
def test_preflight_refuses_a_wrong_line_at_light_load(tmp_path, old, new, message):
    assert _tags_of_slots("s13_light", 1)[1][0] == "fanout_static_depth4_n16_sync_s3971"     # the line that is changed
    r = tk.run_preflight("--split-rows", ROWS, "--stage", "s13_light", "--lists-dir", str(
        tk._lists_with(tmp_path, "s13_light_1B.txt", lambda line: line.replace(old, new))))
    assert r.returncode == 1 and message in r.stdout, r.stdout


def test_the_late_request_lies_inside_the_short_window():
    """It is sent after 30 s and arrives about 20 s later, so that the client is taken out and comes back before the run ends at 75 s."""
    event = {key.split(".")[-1]: value for key, value in kc.CLIENT_WORDS["late20"].items()}
    assert kc.SMOKE_WINDOW["warmup_seconds"] * 1000 < event["start_ms"]
    assert event["start_ms"] + event["delay_ms"] + 15000 < 1000 * sum(kc.SMOKE_WINDOW.values())


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("tag", [tag for tags in SMOKES.values() for tag in tags] + [
    f"fanout_lag_n64_sync_cap20_{SHORTENED}_dynsmoke_s3961", f"{P.format(40)}_stall20never_s3951", f"{P.format(40)}_stallfix_stall20never_s3951", "fanout_fcfs_depth4_n32_sync_rtt200_s3921",
    "fanout_beta1_n32_sync_betatuned3.5e5_rtt200_s3921", "fanout_lift_n24_sync_x22.5_s3941",
    f"fanout_lag_n64_sync_cap20_{JOINED}_dyn510_s3911", f"fanout_lag_n64_sync_cap20_{WITHOUT_FIRST}_dyn510_s3911"])
def test_a_short_run_through_the_simulator_and_the_packager(_simulator, monkeypatch, tmp_path, capsys, tag):  # noqa: F811
    """The settings of a shipped line, with made-up models: the program accepts them and reports every part, and the package has no problem."""
    words = kc.tag_words(kc.TAG_RE.match(tag))
    missing = pf.missing_options(words)
    if missing:
        pytest.skip(f"the program of this repository does not read {', '.join(missing)}")
    stage, _, line = crc.line_of_tag(tag)
    mode = tag.split("_")[0]
    stages, lists, outdir = tk._fake_stage(tmp_path, stage, [tag])
    stages.write_text(stages.read_text().replace(" native ", f" {mode} "), encoding="utf-8")
    raw = outdir / "runs" / tag / "raw"
    cfg = crc.config_of_line(mode, line)
    cfg["simulation"]["output_csv"] = str(raw / "label.csv")
    if mode == "fanout":
        monkeypatch.setattr(tk, "_FakeTarget", type("Fanout", (tk._FakeTarget,), {"verify_mode": "prefix_fanout"}))
    set_window = tk.yaml.safe_dump

    window = dict(cfg["experiment"])

    def with_the_window_of_the_line(settings, *args, **kwargs):   # the helper of the older tests cuts every run to 22 s
        settings["experiment"].update(window)
        return set_window(settings, *args, **kwargs)
    monkeypatch.setattr(tk.yaml, "safe_dump", with_the_window_of_the_line)
    rounds = tk._simulate(_simulator, monkeypatch, tmp_path, cfg, "run", wall_clock=True, write=True)
    (raw / "label.yaml").write_text(set_window(tk._written_for(cfg, stage, tag)), encoding="utf-8")
    (outdir / "runs" / f"{tag}.log").write_text(f"Wrote {len(rounds)} records to label.csv\n", encoding="utf-8")
    catalog = [f"p{k}" for k in range(cfg["simulation"]["population_n_max"] * cfg["simulation"]["questions_per_client"])]
    code = pr.package_stage(stage, outdir, tmp_path / "packages", population_of(rounds, cfg, tmp_path), stages_file=stages, lists_dir=lists, catalog_fn=lambda ds, count: catalog[:count])
    members = tk._members(tmp_path / f"packages/s8_{stage}_all.tar.gz")
    sanity = tk._sanity(members, tag, stage)
    assert sanity["problems"] == "none" and code == 0
    assert cdo.main(["--stage", stage, str(raw.parent)]) == 0 and "setting on, pass" in capsys.readouterr().out
    first = rounds.sort_values("draft_start_ms").groupby("client_id").first()
    if "stall20never" in words:     # its request is served in the last batch, after the window
        late = rounds[rounds["stall_delay_ms"] > 0]
        assert late["client_id"].tolist() == [20] and late["draft_start_ms"].min() >= 60000.0 and late["batch_start_ms"].min() >= 150000.0
        summary = json.loads(members[f"s8_{stage}_all/{tag}/summary.json"])["lag_rule"]
        assert [event[0] for event in summary.get("stall_removed_events", [])] == ([20] if "stallfix" in words else [])
    header, *rows = csv.reader(io.StringIO(gzip.decompress(members[f"s8_{stage}_all/{tag}/rounds_reduced.csv.gz"]).decode(), newline=""))
    assert len(rows) == len(rounds)
    if {JOINED, SHORTENED} & set(words):     # the 48 clients that join have the columns in their first round and later empty cells; the first 16 never
        assert sanity["shared_acceptance"] == "True" and sanity["first_requests"] == "True"
        client, start, cells = header.index("client_id"), header.index("draft_start_ms"), [header.index(name) for name in pr.LAG_SHARED_COLUMNS]
        seen = {}
        for row in sorted(rows, key=lambda row: float(row[start])):
            seen.setdefault(int(row[client]), []).append([row[k] for k in cells])
        joiners = {c for c, values in seen.items() if values[0] != [""] * 3}
        assert joiners == set(range(16, 64)) and all(values[-1] == [""] * 3 for values in seen.values())
        assert all(len(text.split(",")) == 4 for c in joiners for text in seen[c][0])
        assert all(values == [[""] * 3] * len(values) for c, values in seen.items() if c < 16)
        used = sum(value != [""] * 3 for values in seen.values() for value in values)
        assert used == json.loads(members[f"s8_{stage}_all/{tag}/summary.json"])["lag_rule"]["shared_acceptance_decisions"]
    else:
        assert not set(pr.LAG_SHARED_COLUMNS) & set(header) and "shared_acceptance" not in sanity
    if "dynsmoke" in words:     # the clients that join have no draft in their first round
        joined = first[first["draft_start_ms"] > 0]
        assert len(joined) == 48 and set(joined["selected_gamma"]) == {0}
    if "late20" in words:
        assert rounds[rounds["stall_delay_ms"] > 0]["client_id"].tolist() == [20]
        summary = json.loads(members[f"s8_{stage}_all/{tag}/summary.json"])
        assert [event[0] for event in summary["lag_rule"]["stall_removed_events"]] == [20]
    if "mixed" in words:
        fast, slow = (first.loc[ids, "draft_tokens_per_second"] for ids in (range(32), range(32, 64)))
        assert 40 <= fast.min() and fast.max() <= 120 and 10 <= slow.min() and slow.max() <= 30
    if "rtt200" in words:
        assert set(first["rtt_ms"]) == {200.0}


# --- the order ------------------------------------------------------------------------------------------------------------------

def _plan(loads, seeds_of_jobs, mode="fanout"):
    """loads: {load: minutes of each arm}."""
    seeds, job_seeds = iter(range(100, 200)), {}
    for job, count in enumerate(seeds_of_jobs, 1):
        job_seeds[str(job)] = tuple(next(seeds) for _ in range(count))
    return kc.Plan(mode, {n: tuple(Arm(f"static_depth{k}", ("sync",), minutes=m) for k, m in enumerate(minutes)) for n, minutes in loads.items()},
                   job_seeds)


SHAPES = [({64: [66] * 4}, [1] * 5), ({32: [25] * 4}, [3]), ({40: [25] * 3}, [5]), ({40: [25] * 3}, [3]), ({40: [25] * 5}, [3, 2]),
          ({24: [18] * 4, 32: [22] * 4, 40: [59, 59, 59, 24]}, [1] * 5), ({128: [52] * 2}, [3]), ({16: [15] * 4}, [5]),
          ({48: [35, 35, 8, 35, 35], 64: [35, 35, 8, 35, 35]}, [1] * 5)]


@pytest.mark.parametrize("loads, seeds", SHAPES)
def test_the_order_keeps_its_rules(loads, seeds):
    """Counted here again and not with the functions of the module."""
    plan = _plan(loads, seeds)
    jobs = bl.balanced_order(plan)
    everything = {(n, k) for n, minutes in loads.items() for k in range(len(minutes))}
    longest, in_a = max(m for minutes in loads.values() for m in minutes), dict.fromkeys(everything, 0)
    assert {job: len(blocks) for job, blocks in jobs.items()} == {str(k): count for k, count in enumerate(seeds, 1)}
    for blocks in jobs.values():
        ends, busy = [0, 0], [[], []]
        for block in blocks:
            assert sorted(block[0] + block[1]) == sorted(everything)
            for slot in (0, 1):
                for n, k in block[slot]:
                    busy[slot] += [k] * loads[n][k]     # the arm of every minute
                    ends[slot] += loads[n][k]
            for run in block[0]:
                in_a[run] += 1
        assert abs(ends[0] - ends[1]) <= longest
        assert not any(a == b for a, b in zip(*busy))   # no arm in both slots in the same minute
    assert all(count in (sum(seeds) // 2, (sum(seeds) + 1) // 2) for count in in_a.values())
    assert bl.broken_rules(plan, jobs) == [] and bl.balanced_order(plan) == jobs


def test_an_order_by_hand_has_every_run_once():
    from dataclasses import replace
    plan = replace(_plan({40: [25, 25]}, [1]), order=(((40, 1), (40, 0)), ()))
    assert bl.balanced_order(plan) == {"1": [([(40, 1), (40, 0)], [])]}
    with pytest.raises(bl.NoOrder, match="does not have every run once"):
        bl.balanced_order(replace(plan, order=(((40, 1),), ((40, 1),))))


def test_broken_orders_are_found():
    plan = _plan({40: [25, 25, 25]}, [2])
    good = {"1": [([(40, 0)], [(40, 1), (40, 2)]), ([(40, 1), (40, 2)], [(40, 0)])]}
    assert bl.broken_rules(plan, good) == []
    for blocks, message in (
            ([([(40, 0)], [(40, 1), (40, 1)]), ([(40, 1), (40, 2)], [(40, 0)])], "seed 100 does not have every run once"),
            ([([(40, 0), (40, 1), (40, 2)], []), ([(40, 1), (40, 2)], [(40, 0)])], "the slots of job 1 differ by 100 min"),
            ([([(40, 0)], [(40, 1), (40, 2)]), ([(40, 2), (40, 1)], [(40, 0)])], "arm 2 runs in both slots of job 1 together for 25 min"),
            ([([(40, 0)], [(40, 1), (40, 2)]), ([(40, 0), (40, 1)], [(40, 2)])], "the run (40, 0) is 2 times of 2 in slot A")):
        assert any(message in line for line in bl.broken_rules(plan, {"1": blocks})), message


def test_long_runs_in_one_slot_are_found():
    long = [Arm(f"static_depth{k}", ("sync", "train", "long450"), minutes=59.0) for k in range(3)]
    plan = kc.Plan("fanout", {40: (*long, Arm("lift", ("sync", "train"), minutes=59.0))}, {"1": (100,)})
    assert bl.broken_rules(plan, {"1": [([(40, 0), (40, 1)], [(40, 2), (40, 3)])]}) == []
    broken = bl.broken_rules(plan, {"1": [([(40, 0), (40, 1), (40, 2)], [(40, 3)])]})
    assert "the long runs of seed 100 are not divided between the slots" in broken


def test_a_stage_that_cannot_be_balanced_gives_no_list():
    """One arm at two loads: it runs in both slots together, or one slot is empty."""
    with pytest.raises(bl.NoOrder, match="slot"):
        bl.balanced_order(_plan({40: [25], 64: [25]}, [2]))


def test_the_lists_of_the_planned_stages_are_those_of_the_generator():
    assert bl.all_lists() == {path.name: path.read_text(encoding="utf-8") for stage in kc.PLANS for path in kc.LISTS_DIR.glob(f"{stage}_*.txt")}


# --- clients ---------------------------------------------------------------------------------------------------------------------

def _clients_like_the_file(n=40):
    """(rounds with the standard clients, population file of 128 clients with three decimals)."""
    rounds, pop, _ = tk._clients(1.0)
    pop["rtt"] = [round(15.0 + 0.6 * k, 3) for k in range(128)]
    rounds["rtt_ms"] = pop["rtt"]
    return rounds[rounds["client_id"] < n].reset_index(drop=True), pop


def _check_clients(rounds, pop, clients, n=40):
    cfg = {"simulation": {"num_clients": n}, "clients": {"rtt_ms_range": [15.0, 100.0], **clients}}
    return pr.population_check(rounds, pop, pr.device_settings(cfg)[1], *pr.client_settings(cfg))["clients_param_mismatch"]


MIXED, RTT = {"draft_speed_factors": [2.0, 0.5]}, {"rtt_ms_range": [200.0, 200.0]}


def test_mixed_devices_against_the_population_file():
    rounds, pop = _clients_like_the_file()
    assert _check_clients(rounds, pop, {}) == 0 and _check_clients(rounds, pop, MIXED) == 40   # a program that ignored the option
    fast = rounds.assign(draft_tokens_per_second=rounds["draft_tokens_per_second"] * ([2.0] * 20 + [0.5] * 20))
    assert _check_clients(fast, pop, MIXED) == 0 and _check_clients(fast, pop, {}) == 40
    swapped = rounds.assign(draft_tokens_per_second=rounds["draft_tokens_per_second"] * ([0.5] * 20 + [2.0] * 20))
    assert _check_clients(swapped, pop, MIXED) == 40
    fast.loc[20, "draft_tokens_per_second"] *= 4.0   # the block begins one client late
    assert _check_clients(fast, pop, MIXED) == 1


def test_one_round_trip_for_all_against_the_population_file():
    rounds, pop = _clients_like_the_file()
    assert _check_clients(rounds, pop, RTT) == 40    # the round trips of the file, and not 200 ms
    far = rounds.assign(rtt_ms=200.0)
    assert _check_clients(far, pop, RTT) == 0 and _check_clients(far, pop, {}) == 40
    far.loc[3, "rtt_ms"] = 100.0
    far.loc[4, "draft_tokens_per_second"] *= 1.01    # the other settings of a client are still those of the file
    assert _check_clients(far, pop, RTT) == 2
    assert _check_clients(rounds.assign(rtt_ms=200.0, draft_tokens_per_second=rounds["draft_tokens_per_second"] * ([2.0] * 20 + [0.5] * 20)),
                          pop, MIXED | RTT) == 0


def test_the_block_of_a_client():
    def factors(n, values):
        return pr.client_settings({"simulation": {"num_clients": n}, "clients": {"draft_speed_factors": values}})[1]
    assert factors(4, [2.0, 0.5]) == [2.0, 2.0, 0.5, 0.5] and factors(6, [3, 2, 1]) == [3.0, 3.0, 2.0, 2.0, 1.0, 1.0]
    assert pr.client_settings({"simulation": {"num_clients": 4}}) == (None, [])
    assert pr.client_settings({"simulation": {"num_clients": 4}, "clients": {"rtt_ms_range": [15.0, 100.0]}}) == (None, [])


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("word", ["rtt200", pytest.param("mixed", marks=pytest.mark.skipif(
    "draft_speed_factors" in MISSING, reason="the program of this repository does not read draft_speed_factors"))])
def test_the_clients_of_the_simulator_pass_the_check(_simulator, monkeypatch, tmp_path, word):  # noqa: F811
    """The clients that the real simulator draws with the word: only the setting of the word differs from the usual clients."""
    line = crc.line_of_tag("fanout_lag_n40_sync_cap20_s3751")[2]
    monkeypatch.setattr(tk, "_FakeTarget", type("Fanout", (tk._FakeTarget,), {"verify_mode": "prefix_fanout"}))
    frames = {}
    for name, clients in (("usual", {}), (word, {key.split(".")[1]: value for key, value in kc.CLIENT_WORDS[word].items()})):
        cfg = crc.config_of_line("fanout", line)
        cfg["clients"].update(clients)
        frames[name] = tk._simulate(_simulator, monkeypatch, tmp_path, cfg, name).groupby("client_id", as_index=False).first(), cfg
    usual = frames["usual"][0]
    pop = pd.DataFrame({"client_id": usual["client_id"], "rtt": usual["rtt_ms"].round(3), "dfix": usual["draft_fixed_latency_ms"].round(3),
                        "tau_d": (1000.0 / usual["draft_tokens_per_second"]).round(3)})
    for name, (rounds, cfg) in frames.items():
        assert pr.population_check(rounds, pop, 1.0, *pr.client_settings(cfg)) == {
            "clients_checked": 40, "clients_param_mismatch": 0, "clients_not_in_population_file": 0}, name
        assert pr.population_check(rounds, pop)["clients_param_mismatch"] == (0 if name == "usual" else 40)


def test_the_sanity_file_names_the_clients_only_if_they_are_not_the_usual_ones():
    cfg = base._config()
    assert not {"rtt_of_every_client_ms", "draft_speed_factors", "depth_form", "first_requests", "price_profile"} & set(base._sanity(cfg))
    cfg["clients"] = MIXED | RTT
    fields = base._sanity(cfg)
    assert fields["rtt_of_every_client_ms"] == "200" and fields["draft_speed_factors"] == "2,0.5"


# --- the depth of native runs ------------------------------------------------------------------------------------------------------------

def _native_rounds(*rounds):
    """(client, start of the draft in ms, depth)."""
    return pd.DataFrame(rounds, columns=["client_id", "draft_start_ms", "selected_gamma"])


@pytest.mark.parametrize("change, first_requests, count", [
    ({}, True, 0),                                             # client 1 joins at 30 s and has no draft in its first round
    ({}, False, 1),                                            # without the option, its depth 0 is an error
    ({3: 0}, True, 1),                                         # its second round needs full depth again
    ({0: 0}, True, 1),                                         # client 0 was there from the start
    ({2: 4}, True, 1),                                         # the option had no effect
    ({4: 3}, True, 1), ({2: 4}, False, 0)])
def test_full_depth_in_every_native_round_but_the_first_of_a_joiner(change, first_requests, count):
    rounds = [(0, 0.0, 4), (0, 500.0, 4), (1, 30000.0, 0), (1, 30400.0, 4), (0, 31000.0, 4)]
    for place, depth in change.items():
        rounds[place] = (*rounds[place][:2], depth)
    cfg = {"controller": {"lag_rule": True, "gamma_choices": [0, 1, 2, 3, 4], **({"lag_rule_first_requests": True} if first_requests else {})}}
    assert pr.native_depth_violations(_native_rounds(*rounds), cfg) == count
    assert pr.native_depth_violations(_native_rounds(*rounds[::-1]), cfg) == count     # the order of the rows does not count


@pytest.mark.parametrize("stage, depth, problems", [("s13_native", 4, 0), ("s13_native", 0, 1), ("another_stage", 0, 0)])
@pytest.mark.parametrize("largest", [4, 8])
def test_the_package_of_a_planned_native_run_says_if_a_depth_is_wrong(tmp_path, monkeypatch, stage, depth, problems, largest):
    """With the depth set 0 to 8 the number of such rounds is reported, and it is no problem."""
    monkeypatch.setattr(kc, "PLANS", {"s13_native": kc.Plan("native", {}, {})})
    raw = tmp_path / "out/runs/x/raw"
    raw.mkdir(parents=True)
    for name in ("x.log", "x.meta"):
        (raw.parents[1] / name).write_text("exit=0\n")
    cfg = base._config()
    cfg["controller"] = {"policy": "capacity_dpp", "lag_rule": True, "gamma_choices": list(range(largest + 1))}
    (raw / "run.yaml").write_text(yaml.safe_dump(cfg))
    df = base._rounds(**{name: [1.0, 2.0] for name in pr.PAPER_COLUMNS + pr.WAIT_COLUMNS + pr.LAG_COLUMNS}, selected_gamma=[largest, largest if depth == 4 else depth])
    df.to_csv(raw / "run.csv", index=False)
    fields, found = pr.package_run(stage, "native", "x", tmp_path / "out", tmp_path / "staging", lambda ds, count: [], None)
    # the made-up run is in no list and was not checked against clients or prompts, which the packager says too
    assert [problem for problem in found if "full depth" in problem] == ["1 native rounds are not at full depth"] * (problems if largest == 4 else 0)
    assert fields.get("native_rounds_not_at_full_depth") == (None if stage == "another_stage" else problems)


# --- the options that the program reported -------------------------------------------------------------------------------------------

OPTIONS = {"lag_rule_shared_acceptance": True, "lag_rule_shorten_to_fit": True, "stall_repair": True, "lag_rule_depth_form": {"reaction": 0.3, "half_round": True}, "lag_rule_first_requests": True,
           "lag_rule_price_profile": {"fixed_ms": 45.72, "per_request_ms": 0.0, "per_position_ms": 1.701}}
REPORT = {"shared_acceptance": True, "shorten_to_fit": True, "stall_repair": True, "depth_form": {"reaction": 0.3, "half_round": True}, "first_requests": True,
          "price_profile": {"fixed_ms": 45.72, "per_request_ms": 0.0, "per_position_ms": 1.701}, "price_ratio": 1.04, "quiet_batches": 77}


def _problems(tmp_path, options, report):
    path = tmp_path / "run_config.json"
    path.write_text(json.dumps({"lag_rule_startup": report}), encoding="utf-8")
    return pr.option_problems({"controller": {"lag_rule": True, **options}}, pd.DataFrame(), path)


def test_the_options_of_the_words_are_all_checked():
    """A part of the added controller whose option the packager does not check would run without a sign that it was ignored."""
    assert {key.split(".")[1] for settings in kc.SWITCHES.values() for key in settings} == set(pr.REPORTED_OPTIONS) == set(OPTIONS)


def test_options_that_the_program_reported_are_no_problem(tmp_path):
    assert _problems(tmp_path, OPTIONS, REPORT) == [] and _problems(tmp_path, {}, {}) == []
    assert _problems(tmp_path, {"stall_repair": False, "lag_rule_first_requests": False}, {}) == []


@pytest.mark.parametrize("option", list(OPTIONS))
def test_an_option_that_was_set_but_not_reported_is_a_problem(tmp_path, option):
    name = pr.REPORTED_OPTIONS[option]
    for report in ({key: value for key, value in REPORT.items() if key != name}, {**REPORT, name: False}, {**REPORT, name: None}):
        problem, = _problems(tmp_path, OPTIONS, report)
        assert problem.startswith(f"controller.{option} is ") and problem.endswith("the program did not report it at its start")


@pytest.mark.parametrize("option, value", [
    ("lag_rule_first_requests", "order_only"),
    ("lag_rule_depth_form", {"reaction": 0.5, "half_round": True}), ("lag_rule_depth_form", {"reaction": 0.3, "half_round": False}),
    ("lag_rule_price_profile", {"fixed_ms": 45.72, "per_request_ms": 0.0, "per_position_ms": 1.7})])
def test_an_option_with_another_value_is_a_problem(tmp_path, option, value):
    assert len(_problems(tmp_path, OPTIONS, {**REPORT, pr.REPORTED_OPTIONS[option]: value})) == 1


def test_the_order_only_value_is_not_taken_for_true(tmp_path):
    problem, = _problems(tmp_path, {**OPTIONS, "lag_rule_first_requests": "order_only"}, REPORT)
    assert problem == "controller.lag_rule_first_requests is order_only, but the program did not report it at its start"
    assert _problems(tmp_path, {**OPTIONS, "lag_rule_first_requests": "order_only"}, {**REPORT, "first_requests": "order_only"}) == []
    cfg = base._config()
    for value, shown in ((True, "True"), (False, "False"), ("order_only", "order_only")):
        cfg["controller"] = {"policy": "capacity_dpp", "lag_rule": True, "lag_rule_first_requests": value}
        assert str(base._sanity(cfg)["first_requests"]) == shown


def test_the_sanity_file_names_the_parts():
    cfg = base._config()
    cfg["controller"] = {"policy": "capacity_dpp", "lag_rule": True, **OPTIONS}
    fields = base._sanity(cfg)
    assert {key: fields[key] for key in ("depth_form", "first_requests", "price_profile", "shared_acceptance", "shorten_to_fit", "stall_repair")} == {
        "shared_acceptance": True, "shorten_to_fit": True,
        "depth_form": "reaction 0.3, half_round True", "first_requests": True, "stall_repair": True,
        "price_profile": "fixed_ms 45.72, per_request_ms 0.0, per_position_ms 1.701"}
    assert yaml.safe_dump(cfg)   # a run YAML can hold them
