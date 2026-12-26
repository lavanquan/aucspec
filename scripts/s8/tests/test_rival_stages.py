"""The stages s15_steady, s15_rtt200, s15_trace, s15_cnn and s15_mixed: the added controller beside its rivals, each with one setting. No GPU,
no dataset."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tests"))

import check_draft_overlap as cdo  # noqa: E402
import s8_common as kc  # noqa: E402
import test_full_stages as tf  # noqa: E402
import test_kit as tk  # noqa: E402
from test_cnn_stages import kit, reopen, submit  # noqa: E402, F401
from test_full_stages import F, ROWS, check, clients_of, differ, run_and_pack, settings, slots  # noqa: E402
from test_kit import _simulator, isolated_modules, legacy_path  # noqa: E402, F401

RIVAL = ("s15_steady", "s15_rtt200", "s15_trace", "s15_cnn", "s15_mixed")
SEEDS = {"s15_steady": [[5011], [5012], [5013], [5014], [5015]], "s15_rtt200": [[5021, 5022, 5023], [5024, 5025]],
         "s15_trace": [[5031], [5032], [5033], [5034], [5035]], "s15_cnn": [[5041], [5042], [5043]], "s15_mixed": [[5051], [5052], [5053], [5054], [5055]]}
RUNS = {"s15_steady": 115, "s15_rtt200": 30, "s15_trace": 30, "s15_cnn": 18, "s15_mixed": 30}
TUNED_WORD = {8: "betatuned4e5", 16: "betatuned1.25e6", 40: "betatuned1e6", 64: "betatuned"}
TUNED_SCALE = {8: 4e5, 16: 1.25e6, 40: 1e6, 64: 6e5}


def rivals(n, words="", fair_join="", lift_join=""):
    """The tags of the rivals at one load, without the seed, written by hand. words: with a _ before each."""
    return {"windowed_fairness": f"fanout_beta1_n{n}_sync_betatuned{fair_join}{words}", "target_lift": f"fanout_lift_n{n}_sync{lift_join}{words}_x6.885",
            "wisp": f"fanout_wisp_stop_n{n}_sync{words}_x10", "fixed_depth": f"fanout_static_depth3_n{n}_sync{words}_x4",
            "fcfs": f"fanout_fcfs_depth4_n{n}_sync{words}"}


# stage -> {(load, name of the arm): tag without the seed}
HEADS = {
    "s15_steady": {(n, name): tag for n, words in ((8, ""), (16, ""), (40, "_drawn"), (64, "_drawn")) for name, tag in {
        "added_controller": f"fanout_lag_n{n}_sync_cap20_{F}_beside{words}", "windowed_fairness_tuned": f"fanout_beta1_n{n}_sync_{TUNED_WORD[n]}{words}",
        **rivals(n, words)}.items() if name != "fcfs"},
    "s15_rtt200": {(32, "added_controller"): f"fanout_lag_n32_sync_cap20_{F}_rtt200", **{(32, name): tag for name, tag in rivals(32, "_rtt200").items()}},
    "s15_trace": {(64, "added_controller"): "fanout_lag_n64_sync_cap20_add-k0.3half-first-shared-stallfix-ratio_dyn510",
                  **{(64, name): tag for name, tag in rivals(64, "_dyn510", "_joinwarm3s", "_liftjoin").items()}},
    "s15_cnn": {(64, "added_controller"): f"fanout_lag_n64_sync_cap20_{F}_cnn", **{(64, name): tag for name, tag in rivals(64, "_cnn").items()}},
    "s15_mixed": {(64, "added_controller"): f"fanout_lag_n64_sync_cap20_{F}_beside_mixed_drawn_train_long300",
                  **{(64, name): tag for name, tag in rivals(64, "_mixed_drawn_train_long300").items()}},
}


def test_preflight_passes_on_each_stage():
    for stage, runs in RUNS.items():
        r = tk.run_preflight("--split-rows", ROWS, "--stage", stage)
        assert r.returncode == 0 and r.stdout.splitlines() == [f"PREFLIGHT OK ({runs} runs)"], r.stdout


@pytest.mark.parametrize("stage", RIVAL)
def test_the_runs_of_a_stage(stage):
    """All arms of a seed are in one job, the added controller too, and every run has its name or names."""
    heads, found = set(HEADS[stage].values()), []
    for job, seeds in enumerate(SEEDS[stage], 1):
        a, b = slots(stage, job)
        assert sorted(a + b) == sorted(f"{head}_s{seed}" for head in heads for seed in seeds)
        for slot in (a, b):
            order = [int(tag.rsplit("_s", 1)[1]) for tag in slot]
            assert order == sorted(order)
        found += a + b
    assert len(found) == len(set(found)) == RUNS[stage]
    jobs = [j for j in kc.read_stages() if j.stage == stage]
    assert [(j.job, j.mode, j.gate) for j in jobs] == [(str(k), "fanout", "closed") for k in range(1, len(SEEDS[stage]) + 1)]
    assert all(int(j.time[:2]) * 60 + int(j.time[3:5]) <= 480 for j in jobs)
    for (n, name), head in HEADS[stage].items():
        both = stage == "s15_steady" and n == 64 and name.startswith("windowed_fairness")
        assert kc.arm_names(stage, f"{head}_s{SEEDS[stage][0][0]}") == (["windowed_fairness_tuned", "windowed_fairness"] if both else [name])


def test_two_equal_arms_are_one_run_with_two_names(kit):  # noqa: F811
    """With another scale at N = 64 the stage has five runs more, and with that of N = 8 five fewer."""
    script = kit()
    path = script.repo / "scripts/s8/s8_common.py"
    text = path.read_text(encoding="utf-8")
    for old, new, runs in (("    64: 600000.0,", "    64: 700000.0,", 120), ("    8: 400000.0,", "    8: 600000.0,", 110)):
        assert text.count(old) == 1
        path.write_text(text.replace(old, new), encoding="utf-8")
        assert script("balanced_lists.py").returncode == 0
        r = check(script, "s15_steady")
        assert r.returncode == 0 and r.stdout.splitlines() == [f"PREFLIGHT OK ({runs} runs)"], r.stdout


# --- settings --------------------------------------------------------------------------------------------------------------------------------

ALWAYS, TARGET = {"simulation.seed"}, {"simulation.min_interactivity_tps", "controller.min_interactivity_tps"}
CNN = {"dataset.name", "dataset.split", "dataset.max_article_chars", "dataset.streaming"}
TRACE = {"simulation.membership_event", "dataset.split", "simulation.questions_per_client", "dataset.num_questions", "experiment.measurement_seconds"}


def test_the_settings_against_older_runs_of_the_same_arms():
    """Only the settings that the words name, the load, the seed and the one setting of the family differ."""
    old = {"added_controller": f"fanout_lag_n32_sync_cap20_{F}_s3941", "windowed_fairness": "fanout_beta1_n32_sync_betatuned1e6_s3941",
           "windowed_fairness_tuned": "fanout_beta1_n32_sync_betatuned1e6_s3941", "target_lift": "fanout_lift_n32_sync_x13.36_s3941",
           "wisp": "fanout_wisp_stop_n64_sync_x6.12_s3201", "fixed_depth": "fanout_static_depth2_n64_sync_x7.65_s3751", "fcfs": "fanout_fcfs_depth4_n32_sync_rtt200_s3921"}
    own = {"windowed_fairness": {"controller.beta_fair_scale"}, "windowed_fairness_tuned": {"controller.beta_fair_scale"}, "fixed_depth": {"controller.fixed_gamma"},
           "fcfs": tf.RTT}
    words = {"s15_steady": set(), "s15_rtt200": tf.RTT, "s15_cnn": CNN, "s15_mixed": tf.LONG | tf.MIXED, "s15_trace": TRACE}
    joins = {"windowed_fairness": {"controller.beta_fair_join_warmup_ms"}, "target_lift": {"controller.lift_join_active_mean"},
             "added_controller": {"controller.lag_rule_shared_acceptance"}}
    for stage, more in words.items():
        for (n, name), head in HEADS[stage].items():
            new, before = settings(f"{head}_s{SEEDS[stage][0][0]}"), settings(old[name])
            allowed = ALWAYS | tf.LOAD | more | own.get(name, set()) | (tf.SMALL if n < 25 else set()) | (joins.get(name, set()) if stage == "s15_trace" else set())
            allowed |= tf.of_the_seed(new) if "_drawn" in head else set()
            assert differ(new, before) <= allowed, (head, differ(new, before) - allowed)
            # and what they must have
            window = {"s15_trace": 480.0, "s15_mixed": 270.0}.get(stage, 120.0)
            assert (new["experiment.warmup_seconds"], new["experiment.measurement_seconds"]) == (30.0, window)
            assert new["verification_batching.wait_for_all_drafts"] is True and new["controller.gamma_choices"] == [0, 1, 2, 3, 4]
            assert new["simulation.num_clients"] == n and new["models.target_verify_mode"] == "prefix_fanout"
            assert (new["dataset.name"], new["dataset.split"]) == {"s15_cnn": ("cnn_dailymail", "test"), "s15_mixed": ("gsm8k", "train"),
                                                                    "s15_trace": ("gsm8k", "train")}.get(stage, ("gsm8k", "test"))
            assert new.get("clients.draft_speed_factors") == ([2.0, 0.5] if stage == "s15_mixed" else None)
            assert (new["clients.rtt_ms_range"] == [200.0, 200.0]) is (stage == "s15_rtt200")
            assert new.get("simulation.membership_event") == ("fanout_dyn_510s" if stage == "s15_trace" else None)
            if name.startswith("windowed"):
                scale = TUNED_SCALE[n] if name.endswith("tuned") else 6e5
                assert (new["controller.beta_fair_scale"], new["controller.beta_fair_rate_window_ms"], new["controller.beta_fair_alpha_age"]) == (scale, 60000.0, 0.1)
            if name in ("target_lift", "wisp", "fixed_depth"):
                assert {new[key] for key in TARGET} == {{"target_lift": 6.885, "wisp": 10.0, "fixed_depth": 4.0}[name]}
            if name in ("fixed_depth", "fcfs"):
                assert (new["controller.fixed_gamma"], new["verification_batching.scheduler"]) == ((3, "capacity_knapsack") if name == "fixed_depth" else (4, "fcfs"))


def test_the_treatment_of_clients_that_join():
    """In the trace each arm whose program part has an option for clients that join has it. The others have no such option."""
    trace = {name: settings(f"{head}_s5031") for (_, name), head in HEADS["s15_trace"].items()}
    joins = {"controller.beta_fair_join_warmup_ms": 3000.0, "controller.lift_join_active_mean": True, "controller.lag_rule_shared_acceptance": True,
             "controller.lag_rule_first_requests": True}
    assert {name: {key for key, on in joins.items() if have.get(key) == on} for name, have in trace.items()} == {
        "added_controller": {"controller.lag_rule_first_requests", "controller.lag_rule_shared_acceptance"},
        "windowed_fairness": {"controller.beta_fair_join_warmup_ms"}, "target_lift": {"controller.lift_join_active_mean"},
        "wisp": set(), "fixed_depth": set(), "fcfs": set()}


def test_the_added_controller_runs_again_with_the_same_settings():
    """In s15_steady and s15_mixed it has another tag than in s15_own and s15_mixed_own, and every setting is the same."""
    count = 0
    for stage, own in (("s15_steady", "s15_own"), ("s15_mixed", "s15_mixed_own")):
        for (n, name), head in HEADS[stage].items():
            for seed in sum(SEEDS[stage], []) if name == "added_controller" else ():
                first = f"{tf.HEADS[own][n, 'F']}_s{seed}"
                assert differ(settings(f"{head}_s{seed}", stage), settings(first, own)) == set() and f"{head}_s{seed}" != first
                count += 1
    assert count == 25


def test_clients_and_prompts_are_those_of_the_first_stages():
    """Every arm of a seed has the clients and prompts that the seed has in s15_own or s15_mixed_own; the other stages have the usual ones."""
    def part(tag, stage):
        return json.dumps({key: v for key, v in settings(tag, stage).items() if key.startswith("clients.") or key == "dataset.seed"}, sort_keys=True)
    for stage in RIVAL:
        for tag in kc.PLANNED_RUNS[stage]:
            m, own = kc.TAG_RE.match(tag), {"s15_steady": "s15_own", "s15_mixed": "s15_mixed_own"}.get(stage)
            if own:
                assert part(tag, stage) == part(f"{tf.HEADS[own][int(m['n']), 'P']}_s{m['seed']}", own)
            else:
                assert settings(tag, stage)["dataset.seed"] == 42 and not tf.of_the_seed(settings(tag, stage)) - {"dataset.seed", "clients.draft_tokens_per_second_range"}


# --- seeds ------------------------------------------------------------------------------------------------------------------------------------

def test_the_seeds_are_new_or_those_of_the_partner(kit):  # noqa: F811
    own = {stage: set(sum(jobs, [])) for stage, jobs in SEEDS.items()}
    others = {int(tag.rsplit("_s", 1)[1]) for stage, tags in kc.STAGE_TAGS.items() if stage not in RIVAL for tag in tags if "_s" in tag}
    assert own["s15_steady"] == set(sum(tf.SEEDS["s15_own"], [])) and own["s15_mixed"] < set(sum(tf.SEEDS["s15_mixed_own"], []))
    assert not (own["s15_rtt200"] | own["s15_trace"] | own["s15_cnn"]) & others
    script = kit()
    path = script.repo / "scripts/s8/s8_common.py"
    text = path.read_text(encoding="utf-8")
    for old, new, stage, message in (
            ("(5050 + job,) for job in range(1, 6)", "(5060 + job,) for job in range(1, 6)", "s15_mixed", "seed 5061 is not a seed of s15_mixed_own"),
            ('"2": (5024, 5025)', '"2": (5024, 5015)', "s15_rtt200", "seed 5015 was used before, in s15_"),
            ("(5050 + job,) for job in range(1, 6)", "(3930 + job,) for job in range(1, 6)", "s15_mixed", "seed 3931 was used before, in s13_mixed")):
        assert text.count(old) == 1
        path.write_text(text.replace(old, new), encoding="utf-8")
        assert script("balanced_lists.py").returncode == 0
        r = check(script, stage)
        assert r.returncode == 1 and message in r.stdout, r.stdout


@pytest.mark.parametrize("stage, head, old, new, message", [
    ("s15_steady", HEADS["s15_steady"][16, "windowed_fairness_tuned"], "beta_fair_scale=1250000.0", "beta_fair_scale=1000000.0", "beta_fair_scale = 1000000.0, expected 1250000.0"),
    ("s15_cnn", HEADS["s15_cnn"][64, "target_lift"], "--cells 6.885:64", "--cells 9.0:64", "min_interactivity_tps = 9.0, expected 6.885"),
    ("s15_mixed", HEADS["s15_mixed"][64, "fixed_depth"], "controller.fixed_gamma=3", "controller.fixed_gamma=2", "fixed_gamma = 2, expected 3"),
    ("s15_rtt200", HEADS["s15_rtt200"][32, "wisp"], "rtt_ms_range=[200.0,200.0]", "rtt_ms_range=[100.0,100.0]", "rtt_ms_range = [100.0, 100.0], expected"),
    ("s15_trace", HEADS["s15_trace"][64, "windowed_fairness"], "--set controller.beta_fair_join_warmup_ms=3000.0 ", "", "beta_fair_join_warmup_ms = '<absent>', expected 3000.0"),
    ("s15_steady", HEADS["s15_steady"][40, "wisp"], "drawn_", "drawn_x", "FileNotFoundError")])
def test_preflight_refuses_a_line_with_another_setting(tmp_path, stage, head, old, new, message):
    lists, tag = tmp_path / "lists", f"{head}_s{SEEDS[stage][0][0]}"
    tk.shutil.copytree(kc.LISTS_DIR, lists)
    path, = (path for path in lists.glob(f"{stage}_*.txt") if f"--tag {tag} " in path.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    at, = (k for k, line in enumerate(lines) if f"--tag {tag} " in line)
    assert old in lines[at]
    lines[at] = lines[at].replace(old, new, 1)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = tk.run_preflight("--split-rows", ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


# --- the program and the packager --------------------------------------------------------------------------------------------------------------

def one_run_of_each_arm():
    return [pytest.param(stage, f"{head}_s{SEEDS[stage][-1][-1]}", id=f"{stage}-{n}-{name}") for stage, heads in HEADS.items() for (n, name), head in heads.items()
            if stage != "s15_steady" or n in (8, 40) or (n, name) == (64, "windowed_fairness")]


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("stage, tag", one_run_of_each_arm())
def test_a_run_through_the_program_and_the_packager(_simulator, monkeypatch, tmp_path, stage, tag):  # noqa: F811
    rounds, sanity, code, runs = run_and_pack(_simulator, monkeypatch, tmp_path, tag, stage)
    assert sanity["problems"] == "none" and code == 0
    assert cdo.main(["--stage", stage, str(runs)]) == 0
    m = kc.TAG_RE.match(tag)
    assert sanity["clients_checked"] == m["n"] and sanity["clients_param_mismatch"] == "0"
    assert sanity["arm_names"].split(",") == kc.arm_names(stage, tag) != []
    first = rounds.sort_values("draft_start_ms").groupby("client_id").first()
    found = [tuple(row) for row in first[["rtt_ms", "draft_fixed_latency_ms", "draft_tokens_per_second"]].itertuples(index=False)]
    if "_drawn_" in tag:
        wanted = [(trip, fixed, speed * ((2.0 if k < 32 else 0.5) if stage == "s15_mixed" else 1.0)) for k, (trip, fixed, speed) in enumerate(clients_of(int(m["seed"])))]
        assert all(a == pytest.approx(b, rel=1e-9) for a, b in zip(found, wanted[:int(m["n"])], strict=True)) and sanity["dataset_seed"] == m["seed"]
    else:
        assert [(round(trip, 3), round(fixed, 3), round(1000.0 / speed, 3)) for trip, fixed, speed in found[:3]] == [
            (200.0 if stage == "s15_rtt200" else trip, fixed, ms) for trip, fixed, ms in tf.POPULATION] and "dataset_seed" not in sanity


# --- submit and README -------------------------------------------------------------------------------------------------------------------------

def test_submit(submit):  # noqa: F811
    """They ran from an earlier commit, in which their gate was go. Here they are closed, and nothing is sent."""
    for stage in RIVAL:
        r = submit(stage, "go")
        assert r.returncode == 2 and f"stage {stage} is closed" in r.stderr and submit.sent() == 0
    reopen(submit, *RIVAL)
    for stage in RIVAL:
        r = submit(stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr
        before = submit.sent()
        r = submit(stage, "go")
        assert r.returncode == 0 and f"PREFLIGHT OK ({RUNS[stage]} runs)" in r.stdout and submit.sent() == before + len(SEEDS[stage]), r.stdout + r.stderr
    before = submit.sent()
    (submit.repo / "scripts/s8/configs/drawn_5011.yaml").write_text("x: 1\n", encoding="utf-8")
    r = submit("s15_steady", "go")
    assert r.returncode == 1 and "drawn_5011.yaml" in r.stderr and "the worktree is changed" in r.stderr and submit.sent() == before


def test_no_earlier_stage_of_these_branches_can_be_sent_again():
    assert {j.stage for j in kc.read_stages() if j.stage.startswith(("s13_", "s15_")) and j.gate != "closed"} == set()


README = "## Five stages from one commit"


def test_the_readme_names_the_stages_of_the_second_group():
    text = (KIT / "README.md").read_text(encoding="utf-8")
    opening = text[text.index("\n## README of the second group of `s15-full`\n"):text.index(f"\n{README}\n")]
    assert set(re.findall(r"`(s\d+_\w+)`", opening)) == set(RIVAL) and "`s15-full`" in opening
    assert "223 runs in 20 jobs" in opening and (sum(RUNS.values()), sum(map(len, SEEDS.values()))) == (223, 20)
    headings = re.findall(r"^## .*$", text, re.M)
    assert headings[headings.index(README):][:3] == [README, "## README of the first group of stages", tf.README]


def test_the_readme_gives_the_steps_in_order():
    env, text = "bash scripts/s8/python_env_s8.sh scripts/s8/", tk._readme_section(README)
    commands = [line.split("   #")[0].strip() for block in text.split("```")[1::2] for line in block.removeprefix("bash\n").splitlines()]
    assert [line for line in commands if line.startswith(("bash ", "git "))] == [
        "git fetch origin", "git worktree add <new worktree> <commit named in the message>", "git rev-parse --short=7 HEAD", "git status --short",
        f"{env}preflight.py --split-rows {ROWS}", *(f"bash scripts/s8/submit_s8.sh {stage} go" for stage in RIVAL),
        f'{env}check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${{st}}_overlap.txt"; echo "overlap exit=$?"',
        f'{env}package_runs.py "$st" --dest "$P" --population <population file>']
    for stage in RIVAL:
        found = re.search(rf"submit_s8.sh {stage} go +# PREFLIGHT OK \((\d+) runs\), then (\d+) jobs?, about ([\d.]+) h(?: and ([\d.]+) h)?", text)
        assert (int(found[1]), int(found[2])) == (RUNS[stage], len(SEEDS[stage]))
        hours = [max(sum(kc.PLANNED_RUNS[stage][tag][1].minutes for tag in slot) for slot in slots(stage, job)) / 60 for job in (1, len(SEEDS[stage]))]
        assert abs(float(found[3]) - hours[0]) < 0.12 and (found[4] is None or abs(float(found[4]) - hours[1]) < 0.12), (stage, hours)


def test_the_setup_check_of_the_readme_passes():
    line, = (line for line in tk._readme_section(README).splitlines() if "preflight.py --split-rows" in line)
    command, comment = line.split("   #")
    r = tk.run_preflight(*command.split("preflight.py ")[1].split())
    said = int(re.search(r"PREFLIGHT OK \((\d+) runs\)", comment)[1])   # that of its own commit, without the stages added since
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == f"PREFLIGHT OK ({said + sum(tk.S17_RUNS.values())} runs)", r.stdout


def test_the_readme_names_every_stage_seed_and_word():
    text = tk._readme_section(README)
    table = [line for line in text[text.index("### 6. The runs"):].splitlines() if line.startswith("|")]
    rows = {line.split("`")[1]: [cell.strip() for cell in line.split("|")[2:5]] for line in table if line.startswith("| `s15_")}
    assert rows == {stage: [str(len(jobs)), f"{jobs[0][0]} to {jobs[-1][-1]}", {
        "s15_steady": "8, 16, 40, 64", "s15_rtt200": "32", "s15_trace": "16, 48, 64, 24 in turn"}.get(stage, "64")] for stage, jobs in SEEDS.items()}
    explained = {name for line in table if not line.startswith("| `s15_") for name in re.findall(r"`([^`]+)`", line.split("|")[1])}
    used = {name for stage in RIVAL for _, arm in kc.PLANNED_RUNS[stage].values() for name in arm.words} - {"sync", "cap20"}
    assert explained == {name for name in used if not name.startswith("betatuned")} | {"betatuned"}
