"""The stages s15_*: the added controller beside its base form and its variants, and clients and prompts drawn by the seed. No GPU, no
dataset."""

from __future__ import annotations

import copy
import json
import random
import re
import subprocess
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
from test_cnn_stages import kit, population_of, submit  # noqa: E402, F401
from test_kit import _simulator, isolated_modules, legacy_path  # noqa: E402, F401

ROWS = "train=7473,test=1319,cnn_dailymail/test=11490"
SENT = ("s15_own", "s15_mixed_own", "s15_native_trace")
FULL = (*SENT, "s15_native_steady")
F, NATIVE = "add-k0.3half-first-stallfix-ratio", "add-k0.3half-first-shared-stallfix-natratio"
SEEDS = {"s15_own": [[5011], [5012], [5013], [5014], [5015]], "s15_mixed_own": [[5051, 5052, 5053, 5054, 5055], [5056, 5057, 5058, 5059, 5060]],
         "s15_native_trace": [[5071], [5072], [5073], [5074], [5075]], "s15_native_steady": [[5081, 5082], [5083, 5084], [5085]]}
# stage -> {(load, name of the arm): tag without the seed}, written by hand
HEADS = {
    "s15_own": {
        (8, "F"): f"fanout_lag_n8_sync_cap20_{F}", (8, "P"): "fanout_lag_n8_sync_cap20", (8, "FCFS"): "fanout_fcfs_depth4_n8_sync",
        (16, "F"): f"fanout_lag_n16_sync_cap20_{F}", (16, "P"): "fanout_lag_n16_sync_cap20", (16, "FCFS"): "fanout_fcfs_depth4_n16_sync",
        (16, "0.15"): "fanout_lag_n16_sync_cap20_add-k0.15half-first-stallfix-ratio",
        (16, "0.6"): "fanout_lag_n16_sync_cap20_add-k0.6half-first-stallfix-ratio",
        (40, "F"): f"fanout_lag_n40_sync_cap20_{F}_drawn", (40, "P"): "fanout_lag_n40_sync_cap20_drawn", (40, "FCFS"): "fanout_fcfs_depth4_n40_sync_drawn",
        (40, "0.15"): "fanout_lag_n40_sync_cap20_add-k0.15half-first-stallfix-ratio_drawn",
        (40, "0.6"): "fanout_lag_n40_sync_cap20_add-k0.6half-first-stallfix-ratio_drawn",
        (40, "never"): f"fanout_lag_n40_sync_cap20_{F}_holdnever_drawn",
        (64, "F"): f"fanout_lag_n64_sync_cap20_{F}_drawn", (64, "P"): "fanout_lag_n64_sync_cap20_drawn", (64, "FCFS"): "fanout_fcfs_depth4_n64_sync_drawn",
        (64, "0.15"): "fanout_lag_n64_sync_cap20_add-k0.15half-first-stallfix-ratio_drawn",
        (64, "0.6"): "fanout_lag_n64_sync_cap20_add-k0.6half-first-stallfix-ratio_drawn",
        (64, "never"): f"fanout_lag_n64_sync_cap20_{F}_holdnever_drawn"},
    "s15_mixed_own": {(64, "F"): f"fanout_lag_n64_sync_cap20_{F}_mixed_drawn_train_long300", (64, "P"): "fanout_lag_n64_sync_cap20_mixed_drawn_train_long300"},
    "s15_native_trace": {(128, "F"): f"native_lag_n128_tail9_sync_cap20_{NATIVE}_gmax8_natdyn510_cyc", (128, "P"): "native_lag_n128_tail9_sync_cap20_gmax8_natdyn510_cyc"},
    "s15_native_steady": {(n, name): f"native_lag_n{n}_tail9_sync_cap20{word}_gmax8" for n in (64, 128) for name, word in (("F", f"_{NATIVE}"), ("P", ""))},
}
RUNS = {"s15_own": 100, "s15_mixed_own": 20, "s15_native_trace": 10, "s15_native_steady": 20}


def settings(tag, stage=None):
    return pf.flatten(crc.config_of_line(tag.partition("_")[0], crc.line_of_tag(tag, stage)[2]))


def differ(a, b):
    return {key for key in a | b if a.get(key) != b.get(key)} - {"simulation.output_csv"}


def slots(stage, job):
    return [[kc.tag_of(kc.split_words(line)) for line in kc.read_list(kc.LISTS_DIR / f"{stage}_{job}{slot}.txt")] for slot in "AB"]


def check(script, *stages):
    return script("preflight.py", "--split-rows", ROWS, *(part for stage in stages for part in ("--stage", stage)))


def test_preflight_passes_on_each_stage():
    for stage, runs in RUNS.items():
        r = tk.run_preflight("--split-rows", ROWS, "--stage", stage)
        assert r.returncode == 0 and r.stdout.splitlines() == [f"PREFLIGHT OK ({runs} runs)"], r.stdout


# --- the lists -------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stage", FULL)
def test_the_runs_of_a_stage(stage):
    heads, found = set(HEADS[stage].values()), []
    for job, seeds in enumerate(SEEDS[stage], 1):
        a, b = slots(stage, job)
        assert sorted(a + b) == sorted(f"{head}_s{seed}" for head in heads for seed in seeds)    # all arms of a seed in one job
        for slot in (a, b):
            order = [int(tag.rsplit("_s", 1)[1]) for tag in slot]
            assert order == sorted(order)
        found += a + b
    assert len(found) == RUNS[stage]
    jobs, mode = [j for j in kc.read_stages() if j.stage == stage], "native" if "native" in stage else "fanout"
    assert [(j.job, j.mode, j.gate) for j in jobs] == [(str(k), mode, "go" if stage in SENT else "closed") for k in range(1, len(SEEDS[stage]) + 1)]
    assert all(int(j.time[:2]) * 60 + int(j.time[3:5]) <= 480 for j in jobs)


def test_the_order_of_the_lists_keeps_its_rules():
    for stage in FULL:
        plan, jobs = kc.PLANS[stage], {}
        for job in plan.job_seeds:
            places = [[(int(m["n"]), next(k for k in range(len(plan.arms[int(m["n"])])) if kc.s12_tag(stage, int(m["n"]), plan.arms[int(m["n"])][k], int(m["seed"])) == m[0]),
                        int(m["seed"])) for m in map(kc.TAG_RE.match, slot)] for slot in slots(stage, job)]
            jobs[job] = [tuple([(n, k) for n, k, s in slot if s == seed] for slot in places) for seed in plan.job_seeds[job]]
        assert bl.broken_rules(plan, jobs) == [], stage


def test_the_lists_and_the_config_files_are_those_of_the_generator():
    assert {name: (REPO / kc.DRAWN_FOLDER / name).read_text(encoding="utf-8") for name in bl.drawn_configs()} == bl.drawn_configs()
    assert {path.name for path in (KIT / "configs").glob("drawn_*.yaml")} == {f"drawn_{seed}.yaml" for seed in (*range(5011, 5016), *range(5051, 5061))}
    assert {name for name in bl.all_lists() if name.startswith("s15_")} == {path.name for path in kc.LISTS_DIR.glob("s15_*.txt")}


ALWAYS = {"simulation.seed"}
LOAD = {"simulation.num_clients", "simulation.min_interactivity_tps", "controller.min_interactivity_tps"}
SMALL = {"simulation.questions_per_client", "simulation.population_n_max", "dataset.num_questions"}
LONG = {"dataset.split", "simulation.questions_per_client", "dataset.num_questions", "experiment.measurement_seconds"}
RTT, MIXED = {"clients.rtt_ms_range"}, {"clients.draft_speed_factors"}
PARTS = {f"controller.{key}" for key in ("lag_rule_depth_form.reaction", "lag_rule_depth_form.half_round", "lag_rule_first_requests", "stall_repair",
                                         "lag_rule_price_profile.fixed_ms", "lag_rule_price_profile.per_request_ms", "lag_rule_price_profile.per_position_ms")} | {"controller.lag_rule_shared_acceptance"}


def of_the_seed(have):
    return {key for key in have if key.startswith("clients.client_classes.")} | {"dataset.seed", "clients.draft_tokens_per_second_range"}


def test_the_settings_against_older_runs_of_the_same_arms():
    """Only the settings that the words name, the load and the seed differ from runs that were made before."""
    fanout = {"F": f"fanout_lag_n32_sync_cap20_{F}_s3941", "P": "fanout_lag_n32_sync_cap20_s3941", "FCFS": "fanout_fcfs_depth4_n32_sync_rtt200_s3921"}
    base = settings("native_lag_n128_tail8_sync_cap20_natdyn510_cyc_s3301")
    for stage in FULL:
        for (n, name), head in HEADS[stage].items():
            new = settings(f"{head}_s{SEEDS[stage][0][0]}")
            if "native" in stage:
                allowed = ALWAYS | {"controller.gamma_choices", "simulation.gamma_max", "models.target_native_tail"} | (PARTS if name == "F" else set())
                if stage == "s15_native_steady":
                    allowed |= LOAD | SMALL | {"simulation.membership_event", "simulation.cycle_prompts", "experiment.measurement_seconds"}
                assert differ(new, base) <= allowed, (head, differ(new, base) - allowed)
                assert new["controller.gamma_choices"] == list(range(9)) and new["simulation.gamma_max"] == 8 and new["models.target_native_tail"] == 9
                assert new["models.target_verify_mode"] == "v1_native" and new["dataset.seed"] == 42
                trace = stage == "s15_native_trace"
                assert (new.get("simulation.membership_event"), new.get("simulation.cycle_prompts")) == (("native_dyn_510s", True) if trace else (None, None))
                assert new["experiment.measurement_seconds"] == (480.0 if trace else 120.0)
            else:
                before = settings(fanout.get(name, fanout["F"]))
                allowed = ALWAYS | LOAD | {"0.15": {"controller.lag_rule_depth_form.reaction"}, "0.6": {"controller.lag_rule_depth_form.reaction"},
                                           "never": {"controller.lag_rule_hold_back_mode"}, "FCFS": RTT}.get(name, set())
                allowed |= (SMALL if n < 25 else of_the_seed(new)) | (LONG | MIXED if stage == "s15_mixed_own" else set())
                assert differ(new, before) <= allowed, (head, differ(new, before) - allowed)
                mixed = stage == "s15_mixed_own"
                assert new["experiment.measurement_seconds"] == (270.0 if mixed else 120.0) and new.get("clients.draft_speed_factors") == ([2.0, 0.5] if mixed else None)
                assert (new["dataset.split"], new["simulation.questions_per_client"]) == (("train", 116) if mixed else ("test", {8: 80, 16: 80}.get(n, 20)))
                assert new["controller.gamma_choices"] == [0, 1, 2, 3, 4] and new["models.target_verify_mode"] == "prefix_fanout"
                assert new["clients.rtt_ms_range"] == [15.0, 100.0]
            assert new["verification_batching.wait_for_all_drafts"] is True and new["experiment.warmup_seconds"] == 30.0 and new["simulation.num_clients"] == n
            if name == "FCFS":
                assert new["controller.fixed_gamma"] == 4 and new["verification_batching.scheduler"] == "fcfs"
            else:
                assert new["controller.lag_rule"] is True and new["controller.lag_rule_surplus_cap"] == 20.0


def test_the_added_parts():
    """Every value of the parts, under both verifiers, and none of them in the base form."""
    def parts(head, seed):
        return {key.removeprefix("controller."): value for key, value in settings(f"{head}_s{seed}").items()
                if key in PARTS | {"controller.lag_rule_hold_back_mode", "controller.lag_rule_shorten_to_fit"}}
    fanout = {"lag_rule_depth_form.reaction": 0.3, "lag_rule_depth_form.half_round": True, "lag_rule_first_requests": True, "stall_repair": True,
              "lag_rule_price_profile.fixed_ms": 45.72, "lag_rule_price_profile.per_request_ms": 0.0, "lag_rule_price_profile.per_position_ms": 1.701}
    native = fanout | {"lag_rule_shared_acceptance": True, "lag_rule_price_profile.fixed_ms": 20.5, "lag_rule_price_profile.per_request_ms": 3.86,
                       "lag_rule_price_profile.per_position_ms": 0.028}
    wanted = {"F": fanout, "P": {}, "FCFS": {}, "0.15": fanout | {"lag_rule_depth_form.reaction": 0.15}, "0.6": fanout | {"lag_rule_depth_form.reaction": 0.6},
              "never": fanout | {"lag_rule_hold_back_mode": "never"}}
    for stage in FULL:
        for (_, name), head in HEADS[stage].items():
            assert parts(head, SEEDS[stage][-1][-1]) == (native if "native" in stage and name == "F" else wanted[name]), head


def test_the_variants_differ_from_the_added_controller_in_one_setting():
    """At every load and seed, so that each pair shows one thing."""
    keys, count = {"0.15": "controller.lag_rule_depth_form.reaction", "0.6": "controller.lag_rule_depth_form.reaction", "never": "controller.lag_rule_hold_back_mode"}, 0
    for (n, name), head in HEADS["s15_own"].items():
        for seed in range(5011, 5016) if name in keys else ():
            assert differ(settings(f"{head}_s{seed}"), settings(f"{HEADS['s15_own'][n, 'F']}_s{seed}")) == {keys[name]}
            count += 1
    assert count == 40


def test_the_added_controller_is_the_same_under_both_verifiers():
    """In the native stages it has every part that it has in s13_trace, where clients join too. Only the times of a batch are others."""
    native, fanout = (settings(tag) for tag in (f"{HEADS['s15_native_trace'][128, 'F']}_s5071", "fanout_lag_n64_sync_cap20_add-k0.3half-first-shared-stallfix-ratio_dyn510_s3911"))
    parts = [{key: value for key, value in have.items() if key.startswith(("controller.lag_rule", "controller.stall"))} for have in (native, fanout)]
    assert differ(*parts) == {"controller.lag_rule_price_profile.fixed_ms", "controller.lag_rule_price_profile.per_request_ms", "controller.lag_rule_price_profile.per_position_ms"}


@pytest.mark.parametrize("stage, tag, old, new, message", [
    ("s15_native_trace", f"{HEADS['s15_native_trace'][128, 'F']}_s5071", "--gamma-choices 0,1,2,3,4,5,6,7,8 ", "", "controller.gamma_choices = [0, 1, 2, 3, 4], expected"),
    ("s15_native_trace", f"{HEADS['s15_native_trace'][128, 'F']}_s5071", "per_position_ms=0.028", "per_position_ms=1.701", "per_position_ms = 1.701, expected 0.028"),
    ("s15_native_trace", f"{HEADS['s15_native_trace'][128, 'F']}_s5071", "lag_rule_first_requests=true", "lag_rule_first_requests=order_only", "lag_rule_first_requests = 'order_only', expected True"),
    ("s15_native_trace", f"{HEADS['s15_native_trace'][128, 'F']}_s5075", "--set controller.lag_rule_shared_acceptance=true ", "", "lag_rule_shared_acceptance = '<absent>', expected True"),
    ("s15_native_trace", f"{HEADS['s15_native_trace'][128, 'P']}_s5071", "--set simulation.cycle_prompts=true ", "", "simulation.cycle_prompts = '<absent>', expected True"),
    ("s15_own", f"{HEADS['s15_own'][40, 'never']}_s5011", "--set controller.lag_rule_hold_back_mode=never ", "", "lag_rule_hold_back_mode = '<absent>', expected 'never'"),
    ("s15_own", f"{HEADS['s15_own'][16, '0.6']}_s5012", "reaction=0.6", "reaction=0.3", "reaction = 0.3, expected 0.6"),
    ("s15_mixed_own", f"{HEADS['s15_mixed_own'][64, 'P']}_s5060", "draft_speed_factors=[2.0,0.5]", "draft_speed_factors=[0.5,2.0]", "draft_speed_factors = [0.5, 2.0], expected [2.0, 0.5]"),
    ("s15_mixed_own", f"{HEADS['s15_mixed_own'][64, 'F']}_s5060", "drawn_5060.yaml", "drawn_5059.yaml", "dataset.seed = 5059, expected 5060"),
    ("s15_mixed_own", f"{HEADS['s15_mixed_own'][64, 'F']}_s5060", "questions_per_client=116", "questions_per_client=20", "questions_per_client = 20, expected 116")])
def test_preflight_refuses_a_line_with_another_setting(tmp_path, stage, tag, old, new, message):
    lists = tmp_path / "lists"
    tk.shutil.copytree(kc.LISTS_DIR, lists)
    path, = (path for path in lists.glob(f"{stage}_*.txt") if f"--tag {tag} " in path.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    at, = (k for k, line in enumerate(lines) if f"--tag {tag} " in line)
    assert lines[at].count(old) == 1
    lines[at] = lines[at].replace(old, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = tk.run_preflight("--split-rows", ROWS, "--stage", stage, "--lists-dir", str(lists))
    assert r.returncode == 1 and message in r.stdout, r.stdout


# --- seeds ------------------------------------------------------------------------------------------------------------------------------------

def test_the_seeds_are_new(kit):  # noqa: F811
    own = [seed for jobs in SEEDS.values() for job in jobs for seed in job]
    others = {int(tag.rsplit("_s", 1)[1]) for stage, tags in kc.STAGE_TAGS.items() if stage not in FULL for tag in tags if "_s" in tag}
    text = "".join(path.read_text(encoding="utf-8") for path in kc.LISTS_DIR.glob("*.txt") if not path.name.startswith("s15_"))
    assert len(set(own)) == len(own) == 25 and not set(own) & (others | {int(seed) for seed in re.findall(r"--seeds (\d+)", text)})
    script = kit()
    path = script.repo / "scripts/s8/s8_common.py"
    text = path.read_text(encoding="utf-8")
    for seed, stage in ((5015, "s15_own"), (3941, "s13_steady")):
        assert text.count("5059, 5060)") == 1
        path.write_text(text.replace("5059, 5060)", f"5059, {seed})"), encoding="utf-8")
        assert script("balanced_lists.py").returncode == 0
        r = check(script, "s15_mixed_own")
        assert r.returncode == 1 and f"seed {seed} was used before, in {stage}" in r.stdout, r.stdout


# --- clients and prompts of a seed ---------------------------------------------------------------------------------------------------------------

POPULATION = [(18.441, 18.354, 28.241), (98.917, 16.991, 42.029), (32.381, 14.606, 30.63)]   # of the first three usual clients: see below


def clients_of(seed):
    """The rule, written here again: for each client in turn the round trip, the drafting speed and the fixed delay."""
    rng, out = random.Random("clients %d" % seed), []
    for _ in range(64):
        trip = 15.0 + 85.0 * rng.random()
        speed = 20.0 + 40.0 * rng.random()
        fixed = 5.0 + 15.0 * rng.random()
        out.append((trip, fixed, speed))
    return out


def test_the_clients_of_a_seed():
    seen = set()
    for seed in (*range(5011, 5016), *range(5051, 5061)):
        drawn = [(c.rtt_ms, c.fixed_ms, c.tokens_per_second) for c in kc.drawn_clients(seed)]
        assert all(a == pytest.approx(b, abs=1e-9) for a, b in zip(drawn, clients_of(seed), strict=True))
        assert all(15 <= trip <= 100 and 5 <= fixed <= 20 and 20 <= speed <= 60 for trip, fixed, speed in drawn)
        seen |= {trip for trip, _, _ in drawn}
    assert len(seen) == 15 * 64


def test_all_arms_of_a_seed_have_the_same_clients_and_prompts():
    """At N = 40 and 64 in s15_own, and in s15_mixed_own; another seed has others. The other runs keep the usual ones."""
    of_seed, usual = {}, pf.flatten(yaml.safe_load((REPO / kc.BASE_CONFIG).read_text(encoding="utf-8")))
    for stage in FULL:
        for tag in kc.PLANNED_RUNS[stage]:
            have, m = settings(tag), kc.TAG_RE.match(tag)
            part = {key: v for key, v in have.items() if key.startswith("clients.") or key == "dataset.seed"}
            if "native" not in stage and m["n"] in ("40", "64"):
                of_seed.setdefault(int(m["seed"]), []).append(json.dumps(part, sort_keys=True))
                assert part["dataset.seed"] == int(m["seed"]) and part.pop("clients.draft_speed_factors", None) == ([2.0, 0.5] if "mixed" in stage else None)
            else:
                assert {key for key, v in part.items() if usual.get(key) != v} == set() and part["dataset.seed"] == 42, tag
    assert {seed: (len(parts), len(set(parts))) for seed, parts in of_seed.items()} == {
        **{seed: (12, 1) for seed in range(5011, 5016)}, **{seed: (2, 1) for seed in range(5051, 5061)}}
    assert len({parts[0] for parts in of_seed.values()}) == 15


def after_the_start_of_vllm(base, other_state=False, mode="prefix_fanout"):
    """The verifier of the tests, which leaves the random state of Python as vLLM does: random.seed(0), then one number of 32 bits. That
    state gave the clients of every run so far. other_state: a program that leaves another state."""
    class Target(base):
        verify_mode = mode

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            random.seed(0)
            random.getrandbits(32)
            if other_state:
                random.random()

        def verify_batch_sync(self, payload):
            """A batch takes the time of the profile measured on the GPU, so that no client uses up its questions."""
            results, positions = super().verify_batch_sync(payload), sum(len(draft.token_ids) + 1 for _, draft, _ in payload)
            batch_ms = 45.72 + 1.701 * positions if mode == "prefix_fanout" else 20.5 + 3.86 * len(payload) + 0.028 * positions
            for result in results:
                result.target_latency_ms = batch_ms / len(payload)
            return results
    return Target


def run_and_pack(sim, monkeypatch, tmp_path, tag, stage, other_state=False, change=None):
    """One shipped list line through the whole program, with made-up models and prompts, and through the packager."""
    _, mode, line = crc.line_of_tag(tag, stage)
    stages, lists, outdir = tk._fake_stage(tmp_path, stage, [tag])
    stages.write_text(stages.read_text().replace(" native ", f" {mode} "), encoding="utf-8")
    raw = outdir / "runs" / tag / "raw"
    cfg = crc.config_of_line(mode, line)
    if change:
        change(cfg)
    cfg["simulation"]["output_csv"] = str(raw / "label.csv")
    dump, window = tk.yaml.safe_dump, dict(cfg["experiment"])
    monkeypatch.setattr(tk, "_FakeTarget", after_the_start_of_vllm(tk._FakeTarget, other_state, cfg["models"]["target_verify_mode"]))

    def with_the_window_of_the_line(content, *args, **kwargs):
        content["experiment"].update(window)
        return dump(content, *args, **kwargs)
    monkeypatch.setattr(tk.yaml, "safe_dump", with_the_window_of_the_line)
    rounds = tk._simulate(sim, monkeypatch, tmp_path, cfg, "run", wall_clock=True, write=True)
    if mode == "native":    # _simulate sets another tail; the made-up verifier does not use it
        cfg["models"]["target_native_tail"] = int(kc.TAG_RE.match(tag)["tail"])
    (raw / "label.yaml").write_text(dump(tk._written_for(cfg, stage, tag)), encoding="utf-8")
    (outdir / "runs" / f"{tag}.log").write_text(f"Wrote {len(rounds)} records to label.csv\n", encoding="utf-8")
    catalog = [f"p{k}" for k in range(cfg["simulation"]["population_n_max"] * cfg["simulation"]["questions_per_client"])]
    code = pr.package_stage(stage, outdir, tmp_path / "packages", population_of(rounds, cfg, tmp_path), stages_file=stages, lists_dir=lists,
                            catalog_fn=lambda ds, count: catalog[:count])
    sanity = tk._sanity(tk._members(tmp_path / f"packages/s8_{stage}_all.tar.gz"), tag, stage)
    return rounds, sanity, code, raw.parent


def first_requests_without_a_draft(rounds, joiners):
    """Under the native verifier, for the made-up verifier of the tests: every client that joined later begins with a request without a
    draft, in batches with and without other requests, and every field of these rounds and of their batches is right."""
    first = rounds.sort_values("draft_start_ms", kind="stable").groupby("client_id").head(1)
    joined = first[first["draft_start_ms"] > 0.0]
    assert len(joined) == joiners
    # one token is the answer of the verifier to such a request, no draft was accepted, and the log names the depth 0
    assert (joined[["selected_gamma", "gamma", "lag_pre_trunc_depth", "accepted_length"]] == 0).all().all() and (joined["useful_tokens"] == 1).all()
    assert (joined["generated_for_sample"] == 1).all() and joined[["lag_shared_accepted", "lag_shared_rejected", "lag_shared_up", "lag_price_ratio"]].notna().all().all()
    # the next request of the same client drafts again and goes on after this one token
    second = rounds.sort_values("draft_start_ms", kind="stable").groupby("client_id").nth(1)
    second = second[second["client_id"].isin(joined["client_id"])]
    assert (second["selected_gamma"] > 0).all() and (second["generated_for_sample"] == 1 + second["useful_tokens"]).all()
    batches = rounds.groupby("verification_batch_id")
    positions, size = (rounds["gamma"] + 1).groupby(rounds["verification_batch_id"]).sum(), batches.size()
    assert (batches["verification_batch_token_cost"].first() == positions).all() and (batches["verification_batch_size"].first() == size).all()
    assert (batches["verification_batch_service_ms"].first() - (20.5 + 3.86 * size + 0.028 * positions)).abs().max() < 1e-6
    assert (batches["verify_finish_ms"].first() - batches["batch_start_ms"].first() - batches["verification_batch_service_ms"].first()).abs().max() < 1e-6
    drafted = batches["gamma"].sum()[joined["verification_batch_id"].unique()]
    return {"mixed": int((drafted > 0).sum()), "without any draft": int((drafted == 0).sum())}


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("clients", [2, 16])
def test_one_client_joins_alone_under_the_native_verifier(_simulator, monkeypatch, tmp_path, clients):  # noqa: F811
    """Client 0 joins at 60 s, beside one client and beside 15."""
    cfg = crc.config_of_line("native", crc.line_of_tag(f"{HEADS['s15_native_trace'][128, 'F']}_s5071")[2])
    cfg["simulation"].update(num_clients=clients, membership_event="join_0")
    monkeypatch.setattr(tk, "_FakeTarget", after_the_start_of_vllm(tk._FakeTarget, mode="v1_native"))
    dump = tk.yaml.safe_dump

    def with_a_longer_window(content, *args, **kwargs):
        content["experiment"]["measurement_seconds"] = 80.0
        return dump(content, *args, **kwargs)
    monkeypatch.setattr(tk.yaml, "safe_dump", with_a_longer_window)
    rounds = tk._simulate(_simulator, monkeypatch, tmp_path, cfg, "run", wall_clock=True)
    assert sum(first_requests_without_a_draft(rounds, joiners=1).values()) == 1


def one_run_of_each_arm():
    """Every arm of every stage once, at the smallest load and at the loads with drawn clients."""
    return [pytest.param(stage, name, f"{head}_s{SEEDS[stage][-1][-1]}", id=f"{stage}-{n}-{name}") for stage, heads in HEADS.items() for (n, name), head in heads.items()
            if (stage, n) not in (("s15_own", 16), ("s15_native_steady", 128)) or name in ("0.15", "0.6")]


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("stage, name, tag", one_run_of_each_arm())
def test_a_run_through_the_program_and_the_packager(_simulator, monkeypatch, tmp_path, stage, name, tag):  # noqa: F811
    """The program takes the settings of the shipped line and reports every part, and the package has no problem. With the word drawn every
    client has the values of its seed."""
    rounds, sanity, code, runs = run_and_pack(_simulator, monkeypatch, tmp_path, tag, stage)
    assert sanity["problems"] == "none" and code == 0
    assert cdo.main(["--stage", stage, str(runs)]) == 0
    m, mixed = kc.TAG_RE.match(tag), stage == "s15_mixed_own"
    assert sanity["clients_checked"] == m["n"] and sanity["clients_param_mismatch"] == "0"
    first = rounds.sort_values("draft_start_ms").groupby("client_id").first()
    found = [tuple(row) for row in first[["rtt_ms", "draft_fixed_latency_ms", "draft_tokens_per_second"]].itertuples(index=False)]
    if "_drawn_" in tag:
        wanted = [(trip, fixed, speed * (2.0 if k < 32 else 0.5) if mixed else speed) for k, (trip, fixed, speed) in enumerate(clients_of(int(m["seed"])))]
        assert all(a == pytest.approx(b, rel=1e-9) for a, b in zip(found, wanted[:int(m["n"])], strict=True))
        assert sanity["dataset_seed"] == m["seed"] and sanity["device_range"] == sanity["device_factor"] == "drawn by the seed"
        assert sanity.get("draft_speed_factors") == ("2,0.5" if mixed else None)
        drafted = rounds[rounds["gamma"] > 0]    # the time of a draft is that of the client, and no other factor enters it
        time = drafted["draft_fixed_latency_ms"] + 1000.0 * drafted["gamma"] / drafted["draft_tokens_per_second"]
        assert (drafted["draft_latency_ms"] - time).abs().max() < 1e-6 and len(drafted) > 0
    else:       # the usual clients: the first three of the population file
        assert "dataset_seed" not in sanity
        assert [(round(trip, 3), round(fixed, 3), round(1000.0 / speed, 3)) for trip, fixed, speed in found[:3]] == POPULATION
    if mixed:   # far from the end of the 116 questions
        assert rounds.groupby("client_id")["sample_id"].nunique().max() < 90 and rounds["client_receive_ms"].max() > 290000.0
    assert sanity.get("hold_back_mode", "deployed") == ("never" if name == "never" else "deployed")
    if name == "never":      # the test never holds a client back, and there were rounds in which it could have
        assert not rounds["lag_hold_applied"].fillna(False).astype(bool).any() and rounds["lag_hold_evaluated"].fillna(False).astype(bool).any()
    if m["mode"] == "native":
        assert set(rounds["selected_gamma"]) <= set(range(9)) and rounds["selected_gamma"].max() == 8 and "native_rounds_not_at_full_depth" in sanity
        assert sanity.get("first_requests") == sanity.get("shared_acceptance") == ("True" if name == "F" else None)
    if stage == "s15_native_trace":
        starts = first["draft_start_ms"]
        assert [int((starts < ms).sum()) for ms in (1.0, 149000.0, 269000.0, 400000.0)] == [16, 16, 64, 128]
        assert (sanity["membership_event"], sanity["cycle_prompts"]) == ("native_dyn_510s", "True")
        if name == "F":
            assert min(first_requests_without_a_draft(rounds, joiners=112).values()) >= 1    # batches of both kinds


def test_a_client_that_starts_its_questions_again_has_not_run_out():
    fields = {"exit": "0", "tree_clean": "yes", "clients_checked": 2, "clients_param_mismatch": 0, "clients_catalog_ran_out": 1, "rows_prompt_not_in_catalog": 0}
    for sim, problems in (({}, ["clients_catalog_ran_out=1"]), ({"cycle_prompts": False}, ["clients_catalog_ran_out=1"]), ({"cycle_prompts": True}, [])):
        assert pr.main_stage_problems(fields, {"simulation": {"num_clients": 2, **sim}}, Path("none")) == problems


@pytest.mark.usefixtures("legacy_path")
def test_the_program_would_not_give_new_clients_without_the_word(_simulator, monkeypatch, tmp_path):  # noqa: F811
    """The reason for the word: with two seeds and the usual config, the clients are equal."""
    frames = []
    for seed in (5011, 5012):
        cfg = crc.config_of_line("fanout", crc.line_of_tag(f"fanout_lag_n16_sync_cap20_s{seed}", "s15_own")[2])
        monkeypatch.setattr(tk, "_FakeTarget", after_the_start_of_vllm(tk._FakeTarget))
        rounds = tk._simulate(_simulator, monkeypatch, tmp_path, cfg, f"seed{seed}")
        frames.append(rounds.groupby("client_id")[["rtt_ms", "draft_tokens_per_second", "draft_fixed_latency_ms"]].first())
    assert frames[0].equals(frames[1])


def other_seed(cfg):
    cfg["clients"]["client_classes"] = kc.drawn_classes(5012)


def usual_prompts(cfg):
    cfg["dataset"]["seed"] = 42


def other_factors(cfg):
    cfg["clients"]["draft_speed_factors"] = [2.0, 1.0]


@pytest.mark.usefixtures("legacy_path")
@pytest.mark.parametrize("other_state, change, problem", [
    (True, None, r"clients_param_mismatch=(3\d|40)"),                    # the program chose other classes than expected
    (False, other_seed, r"clients_param_mismatch=40"),                   # the clients of another seed
    (False, usual_prompts, r"dataset\.seed is 42, the list line says 5011")])
def test_other_clients_or_prompts_are_a_problem_of_the_package(_simulator, monkeypatch, tmp_path, other_state, change, problem):  # noqa: F811
    tag = f"fanout_lag_n40_sync_cap20_{F}_drawn_s5011"
    _, sanity, code, _ = run_and_pack(_simulator, monkeypatch, tmp_path, tag, "s15_own", other_state, change)
    assert code == 1 and re.search(problem, sanity["problems"]), sanity["problems"]


@pytest.mark.usefixtures("legacy_path")
def test_other_factors_of_the_devices_are_a_problem_of_the_package(_simulator, monkeypatch, tmp_path):  # noqa: F811
    tag = f"{HEADS['s15_mixed_own'][64, 'P']}_s5051"
    _, sanity, code, _ = run_and_pack(_simulator, monkeypatch, tmp_path, tag, "s15_mixed_own", change=other_factors)
    assert code == 1 and "clients.draft_speed_factors is [2.0, 1.0], the list line says [2.0, 0.5]" in sanity["problems"], sanity["problems"]


def test_the_factors_of_the_devices_are_checked_beside_the_clients_of_the_seed():
    """The clients of the seed with the factors pass, and without them, or with the two halves exchanged, every client differs."""
    clients = clients_of(5051)
    for factors, mismatch in ((lambda k: 2.0 if k < 32 else 0.5, 0), (lambda k: 1.0, 64), (lambda k: 0.5 if k < 32 else 2.0, 64)):
        rounds = pd.DataFrame({"client_id": range(64), "rtt_ms": [c[0] for c in clients], "draft_fixed_latency_ms": [c[1] for c in clients],
                               "draft_tokens_per_second": [c[2] * factors(k) for k, c in enumerate(clients)]})
        found = pr.population_check(rounds, pr.drawn_population(5051), speed_factors=[2.0] * 32 + [0.5] * 32)
        assert found["clients_param_mismatch"] == mismatch


def test_every_client_has_a_class_of_its_own():
    """The numbers of the state choose client CC the class cCC, at both loads, and a small error of the borders does no harm."""
    classes = kc.drawn_classes(5011)
    assert sorted(classes) == list(classes) and sorted(name[-2:] for name in classes) == [f"{k:02d}" for k in range(64)]
    assert sum(settings["probability"] for settings in classes.values()) == pytest.approx(1.0, abs=1e-12)
    assert min(settings["probability"] for settings in classes.values()) > 1e-5
    for shift in (0.0, 1e-9, -1e-9):
        state = random.Random(0)
        state.getrandbits(32)
        weights = [settings["probability"] * (1 + shift * k) for k, settings in enumerate(classes.values())]
        total = sum(weights)
        chosen = [state.choices(list(classes), weights=[w / total for w in weights], k=1)[0][-3:] for _ in range(64)]
        assert chosen == [f"c{k:02d}" for k in range(64)]


def test_the_state_gives_the_clients_of_the_runs_so_far():
    """The first three clients of the population file of 128 clients, with three decimals: round trip, fixed delay, ms per token."""
    state = random.Random(0)
    state.getrandbits(32)
    ranges = [(20, 60), (5, 20), (15, 100), (5, 50), (10, 100), (0, 0), (8, 18), (10, 20), (1, 4), (1, 4), (500, 3000), (100, 100), (0, 6.283185307179586)]
    found = []
    for _ in range(3):
        speed, fixed, trip, *_ = [state.uniform(*pair) for pair in ranges]
        found.append((round(trip, 3), round(fixed, 3), round(1000.0 / speed, 3)))
    assert found == POPULATION


@pytest.mark.parametrize("old, new, message", [
    ("--config scripts/s8/configs/drawn_5011.yaml ", "", "clients.client_classes."),
    ("drawn_5011.yaml", "drawn_5012.yaml", "dataset.seed = 5012, the tag stands for 5011|dataset.seed = 5012, expected 5011"),
    ("--set simulation.require_full_catalog=true", "--set simulation.require_full_catalog=true --set dataset.seed=42", "dataset.seed = 42, expected 5011"),
    ("--set simulation.require_full_catalog=true", "--set simulation.require_full_catalog=true --set clients.client_classes.p00-c02.draft_slowdown=1.0",
     "clients.client_classes.p00-c02.draft_slowdown = 1.0, expected"),
    ("--set simulation.require_full_catalog=true", "--set simulation.require_full_catalog=true --set clients.client_classes.other.probability=0.5",
     "clients.client_classes.other.probability = 0.5"),
    ("_drawn_", "_", "is not a run of stage s15_own"),
])
def test_preflight_refuses_a_line_with_other_clients_or_prompts(tmp_path, old, new, message):
    name = next(f"s15_own_1{slot}.txt" for slot, tags in zip("AB", slots("s15_own", 1)) if any("_drawn_s5011" in tag for tag in tags))
    lists = tmp_path / "lists"
    tk.shutil.copytree(kc.LISTS_DIR, lists)
    lines = kc.read_list(lists / name)
    at = next(k for k, line in enumerate(lines) if "_drawn_s5011" in line)
    assert old in lines[at]
    lines[at] = lines[at].replace(old, new)
    (lists / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = tk.run_preflight("--split-rows", ROWS, "--stage", "s15_own", "--lists-dir", str(lists))
    assert r.returncode == 1 and re.search(message, r.stdout), r.stdout


def test_the_word_drawn_stands_beside_no_other_clients():
    assert kc.words_problem("lag", ["sync", "drawn", "rtt200"]) == "unknown combination drawn + rtt200: both set the clients"
    assert kc.words_problem("lag", ["sync", "drawn", "mixed"]) is None and kc.words_problem("lag", ["sync", "drawn"]) is None


def test_the_population_of_a_seed_is_checked_without_a_file():
    """v2_sanity takes the clients of the seed also if no population file is given, and never the file."""
    clients = clients_of(5011)[:40]
    rounds = pd.DataFrame({"client_id": range(40), "rtt_ms": [c[0] for c in clients], "draft_fixed_latency_ms": [c[1] for c in clients],
                           "draft_tokens_per_second": [c[2] for c in clients]})
    population = pr.drawn_population(5011)
    assert pr.population_check(rounds, population) == {"clients_checked": 40, "clients_param_mismatch": 0, "clients_not_in_population_file": 0}
    assert pr.population_check(rounds, pr.drawn_population(5012))["clients_param_mismatch"] == 40
    for column in ("rtt_ms", "draft_fixed_latency_ms", "draft_tokens_per_second"):
        wrong = copy.deepcopy(rounds)
        wrong.loc[7, column] *= 1.001
        assert pr.population_check(wrong, population)["clients_param_mismatch"] == 1, column


# --- submit -----------------------------------------------------------------------------------------------------------------------------------------

def test_submit(submit):  # noqa: F811
    """A stage is sent after the go message, from a committed state only."""
    for stage in SENT:
        r = submit(stage)
        assert r.returncode == 2 and "only after a go message" in r.stderr
        before = submit.sent()
        r = submit(stage, "go")
        assert r.returncode == 0 and f"PREFLIGHT OK ({RUNS[stage]} runs)" in r.stdout and submit.sent() == before + len(SEEDS[stage]), r.stdout + r.stderr
    before = submit.sent()
    (submit.repo / "scripts/s8/configs/drawn_5011.yaml").write_text("x: 1\n", encoding="utf-8")
    r = submit("s15_own", "go")
    assert r.returncode == 1 and "drawn_5011.yaml" in r.stderr and "the worktree is changed" in r.stderr and submit.sent() == before


@pytest.mark.parametrize("stage", ["s13_mixed", "s13_shorten_smoke", "s13_light", "s15_native_steady"])
def test_a_closed_stage_is_never_sent_and_still_packed(submit, stage):  # noqa: F811
    for words in ((stage,), (stage, "go")):
        r = submit(*words)
        assert r.returncode == 2 and f"stage {stage} is closed" in r.stderr and submit.sent() == 0
    assert {j.gate for j in kc.read_stages() if j.stage == stage} == {"closed"}
    assert pr.stage_runs(stage, kc.STAGES_FILE, kc.LISTS_DIR)[1] and tk.run_preflight("--split-rows", ROWS, "--stage", stage).returncode == 0


# --- README -----------------------------------------------------------------------------------------------------------------------------------------

README = "## Three stages from one commit"


def test_the_readme_starts_with_the_stages_of_this_branch():
    text = (KIT / "README.md").read_text(encoding="utf-8")
    opening = text[:text.index("\n## ")]
    assert set(re.findall(r"`(s\d+_\w+)`", opening)) == set(SENT) and "`s15-full`" in opening
    runs, jobs = (sum(len(table[stage]) for stage in SENT) for table in (kc.PLANNED_RUNS, kc.JOB_SEEDS))
    assert f"{runs} runs in {jobs} jobs" in opening and (runs, jobs) == (130, 12)
    assert re.search(r"^## .*$", text, re.M)[0] == README


def test_the_readme_gives_the_steps_in_order():
    env, text = "bash scripts/s8/python_env_s8.sh scripts/s8/", tk._readme_section(README)
    commands = [line.split("   #")[0].strip() for block in text.split("```")[1::2] for line in block.removeprefix("bash\n").splitlines()]
    assert [line for line in commands if line.startswith(("bash ", "git "))] == [
        "git fetch origin", "git worktree add <new worktree> <commit named in the message>", "git rev-parse --short=7 HEAD", "git status --short",
        f"{env}preflight.py --split-rows {ROWS}",
        *(f"bash scripts/s8/submit_s8.sh {stage} go" for stage in SENT),
        f'{env}check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${{st}}_overlap.txt"; echo "overlap exit=$?"',
        f'{env}package_runs.py "$st" --dest "$P" --population <population file>']
    for stage in SENT:
        found = re.search(rf"submit_s8.sh {stage} go +# PREFLIGHT OK \((\d+) runs\), then (\d+) jobs?, about ([\d.]+) h(?: and ([\d.]+) h)?", text)
        assert (int(found[1]), int(found[2])) == (len(kc.PLANNED_RUNS[stage]), len(kc.JOB_SEEDS[stage]))
        hours = [max(sum(kc.PLANNED_RUNS[stage][tag][1].minutes for tag in slot) for slot in slots(stage, job)) / 60 for job in (1, len(SEEDS[stage]))]
        assert abs(float(found[3]) - hours[0]) < 0.12 and (found[4] is None or abs(float(found[4]) - hours[1]) < 0.12), (stage, hours)


def test_the_setup_check_of_the_readme_passes():
    """The command as it is printed."""
    line, = (line for line in tk._readme_section(README).splitlines() if "preflight.py --split-rows" in line)
    command, comment = line.split("   #")
    r = tk.run_preflight(*command.split("preflight.py ")[1].split())
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == re.search(r"PREFLIGHT OK \(\d+ runs\)", comment)[0], r.stdout


def test_the_readme_names_every_stage_seed_and_word():
    text = tk._readme_section(README)
    table = [line for line in text[text.index("### 6. The runs"):text.index("### 7.")].splitlines() if line.startswith("|")]
    rows = {line.split("`")[1]: [cell.strip() for cell in line.split("|")[2:5]] for line in table if line.startswith("| `s15_")}
    assert rows == {"s15_own": ["5", "5011 to 5015", "8, 16, 40, 64"], "s15_mixed_own": ["2", "5051 to 5060", "64"],
                    "s15_native_trace": ["5", "5071 to 5075", "16, 64, 128, 32 in turn"]}
    explained = {name for line in table if not line.startswith("| `s15_") for name in re.findall(r"`([^`]+)`", line.split("|")[1])}
    assert explained == {name for stage in SENT for _, arm in kc.PLANNED_RUNS[stage].values() for name in arm.words} - {"sync", "cap20"}
