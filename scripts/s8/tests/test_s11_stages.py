"""Tests for the follow-up surplus-cap & tuned baselines stages (s11-surplus-cap)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))

import check_draft_overlap as cdo  # noqa: E402
import package_runs as pr  # noqa: E402
import s11_lists as sl  # noqa: E402
import s8_common as kc  # noqa: E402

OUTCOME_WORDS = ("rate", "goodput", "batch_size", "mean_batch", "wait", "accepted",
                 "questions_done", "questions_completed", "tokens_per", "throughput", "latency")


def _run_preflight(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(KIT / "preflight.py"), *args],
        capture_output=True, text=True, cwd=str(REPO), env=dict(os.environ), check=False,
    )


def test_s11_lists_match_generator_counts_and_layouts():
    generated = sl.all_lists()
    assert len(generated) == 38
    total = 0
    for name, expected in generated.items():
        actual = (kc.LISTS_DIR / name).read_text(encoding="utf-8")
        assert actual == expected, name
        lines = kc.read_list(kc.LISTS_DIR / name)
        total += len(lines)
        for line in lines:
            tag = kc.tag_of(kc.split_words(line))
            assert "wait" not in tag, tag
    assert total == 172  # 6 smoke + 166 eval

    expected_slot_counts = {
        "s11_smoke_1A.txt": 1,
        "s11_smoke_1B.txt": 1,
        "s11_smoke_2A.txt": 1,
        "s11_smoke_2B.txt": 1,
        "s11_core_native64_1A.txt": 8,
        "s11_core_native64_1B.txt": 7,
        "s11_core_native64_2A.txt": 5,
        "s11_core_native64_2B.txt": 5,
        "s11_core_fanout16_1A.txt": 10,
        "s11_core_fanout16_1B.txt": 10,
        "s11_dyn_fanout_1A.txt": 9,
        "s11_dyn_fanout_1B.txt": 9,
        "s11_dyn_native_1A.txt": 3,
        "s11_dyn_native_1B.txt": 3,
        "s11_dyn_native_2A.txt": 3,
        "s11_dyn_native_2B.txt": 3,
        "s11_dyn_native_3A.txt": 3,
        "s11_dyn_native_3B.txt": 3,
        "s11_gs_native128_1A.txt": 5,
        "s11_gs_native128_1B.txt": 5,
        "s11_llama_ra_1A.txt": 6,
        "s11_llama_ra_1B.txt": 6,
        "s11_dyn_native_cyc_smoke_1A.txt": 1,
        "s11_dyn_native_cyc_smoke_1B.txt": 1,
        "s11_dyn_native_cyc_1A.txt": 3,
        "s11_dyn_native_cyc_1B.txt": 3,
        "s11_dyn_native_cyc_2A.txt": 3,
        "s11_dyn_native_cyc_2B.txt": 3,
        "s11_dyn_native_cyc_3A.txt": 3,
        "s11_dyn_native_cyc_3B.txt": 3,
        "s11_g1_fanout40_1A.txt": 10,
        "s11_g1_fanout40_1B.txt": 10,
        "s11_g2_fanout64_1A.txt": 8,
        "s11_g2_fanout64_1B.txt": 7,
        "s11_g3_dynfair_1A.txt": 3,
        "s11_g3_dynfair_1B.txt": 3,
        "s11_g3_dynfair_2A.txt": 2,
        "s11_g3_dynfair_2B.txt": 2,
    }
    for fname, count in expected_slot_counts.items():
        assert len(kc.read_list(kc.LISTS_DIR / fname)) == count, fname

    # gsm8k/train LAYOUT_SMALL (116 qpc x 64) for native/64, fanout_dyn_510s, and dynsmoke
    for fname in (
        "s11_smoke_1B.txt", "s11_smoke_2A.txt", "s11_smoke_2B.txt",
        "s11_core_native64_1A.txt", "s11_core_native64_1B.txt",
        "s11_core_native64_2A.txt", "s11_core_native64_2B.txt",
        "s11_dyn_fanout_1A.txt", "s11_dyn_fanout_1B.txt",
    ):
        for line in kc.read_list(kc.LISTS_DIR / fname):
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=116" in line, line
            assert "--set simulation.population_n_max=64" in line, line

    # gsm8k/train LAYOUT_LARGE (58 qpc x 128) for native_dyn_510s
    dyn_native_tags: set[str] = set()
    for fname in (
        "s11_dyn_native_1A.txt", "s11_dyn_native_1B.txt",
        "s11_dyn_native_2A.txt", "s11_dyn_native_2B.txt",
        "s11_dyn_native_3A.txt", "s11_dyn_native_3B.txt",
    ):
        for line in kc.read_list(kc.LISTS_DIR / fname):
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=58" in line, line
            assert "--set simulation.population_n_max=128" in line, line
            dyn_native_tags.add(kc.tag_of(kc.split_words(line)))
    for seed in kc.S11_DYN_SEEDS:
        assert f"native_wisp_stop_n128_tail8_sync_natdyn510_x10.8_s{seed}" in dyn_native_tags
        assert f"native_lift_n128_tail8_sync_liftjoin_natdyn510_x7_s{seed}" in dyn_native_tags
        assert f"native_beta1_n128_tail8_sync_betatuned_joinwarm3s_natdyn510_s{seed}" in dyn_native_tags

    # gsm8k/test paper_layout_for_n(16) (80 qpc x 16) for fanout/16
    for fname in ("s11_smoke_1A.txt", "s11_core_fanout16_1A.txt", "s11_core_fanout16_1B.txt"):
        for line in kc.read_list(kc.LISTS_DIR / fname):
            assert "--set dataset.split=train" not in line, line
            assert "--set simulation.questions_per_client=80" in line, line
            assert "--set simulation.population_n_max=16" in line, line

    # Check goodspeed C_GS=600 in s11_core_native64 and wisp/lift_join in s11_dyn_fanout
    native64_tags = {
        kc.tag_of(kc.split_words(line))
        for fn in (
            "s11_core_native64_1A.txt", "s11_core_native64_1B.txt",
            "s11_core_native64_2A.txt", "s11_core_native64_2B.txt",
        )
        for line in kc.read_list(kc.LISTS_DIR / fn)
    }
    for seed in kc.S11_EVAL_SEEDS:
        assert f"native_goodspeed_n64_tail8_sync_gs600_s{seed}" in native64_tags

    dyn_fanout_tags = {
        kc.tag_of(kc.split_words(line))
        for fn in ("s11_dyn_fanout_1A.txt", "s11_dyn_fanout_1B.txt")
        for line in kc.read_list(kc.LISTS_DIR / fn)
    }
    for seed in kc.S11_DYN_SEEDS:
        assert f"fanout_wisp_stop_n64_sync_dyn510_x10.8_s{seed}" in dyn_fanout_tags
        assert f"fanout_lift_n64_sync_liftjoin_dyn510_x11_s{seed}" in dyn_fanout_tags

    # Check s11_gs_native128 (gsm8k/train 58 qpc x 128, n=5, RA_cap20 vs GoodSpeed_tuned)
    gs128_tags: set[str] = set()
    for fn in ("s11_gs_native128_1A.txt", "s11_gs_native128_1B.txt"):
        for line in kc.read_list(kc.LISTS_DIR / fn):
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=58" in line, line
            assert "--set simulation.population_n_max=128" in line, line
            gs128_tags.add(kc.tag_of(kc.split_words(line)))
    for seed in kc.S11_EVAL_SEEDS:
        assert f"native_lag_n128_tail8_sync_cap20_s{seed}" in gs128_tags
        assert f"native_goodspeed_n128_tail8_sync_gs600_s{seed}" in gs128_tags

    # Check s11_llama_ra (gsm8k/train 116 qpc x 64, Llama-3.1-8B/3.2-1B, max_batch_size=20, n=3, N in {16, 64})
    llama_tags: set[str] = set()
    for fn in ("s11_llama_ra_1A.txt", "s11_llama_ra_1B.txt"):
        for line in kc.read_list(kc.LISTS_DIR / fn):
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=116" in line, line
            assert "--set simulation.population_n_max=64" in line, line
            assert "Meta-Llama-3.1-8B-Instruct" in line, line
            assert "Llama-3.2-1B-Instruct" in line, line
            assert "--set verification_batching.max_batch_size=20" in line, line
            llama_tags.add(kc.tag_of(kc.split_words(line)))
    for n in (16, 64):
        for seed in kc.S11_DYN_SEEDS:
            assert f"native_lag_n{n}_tail8_sync_cap20_llama_s{seed}" in llama_tags
            assert f"native_lift_n{n}_tail8_sync_llama_s{seed}" in llama_tags


def test_s11_seed_scoping_enforced(tmp_path):
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    p = lists / "s11_core_native64_1A.txt"
    p.write_text(p.read_text().replace("_s3301", "_s3201").replace("--seeds 3301", "--seeds 3201"), encoding="utf-8")
    r = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_core_native64", "--lists-dir", str(lists))
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stdout

    lists2 = tmp_path / "lists2"
    shutil.copytree(kc.LISTS_DIR, lists2)
    p2 = lists2 / "s11_dyn_native_1A.txt"
    p2.write_text(p2.read_text().replace("_s3301", "_s3304").replace("--seeds 3301", "--seeds 3304"), encoding="utf-8")
    r2 = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_dyn_native", "--lists-dir", str(lists2))
    assert r2.returncode == 1 and "PREFLIGHT FAILED" in r2.stdout


def test_check_draft_overlap_supports_s11_stages(tmp_path):
    for stage, tag in (
        ("s11_smoke", "fanout_lag_n16_sync_cap20_s3300"),
        ("s11_smoke", "native_goodspeed_n64_tail8_sync_gs600_s3300"),
        ("s11_core_native64", "native_beta1_n64_tail8_sync_betatuned_s3301"),
        ("s11_dyn_fanout", "fanout_lift_n64_sync_liftjoin_dyn510_x11_s3301"),
        ("s11_dyn_native", "native_lag_n128_tail8_sync_cap20_natdyn510_s3301"),
        ("s11_dyn_native", "native_wisp_stop_n128_tail8_sync_natdyn510_x10.8_s3301"),
        ("s11_dyn_native", "native_beta1_n128_tail8_sync_betatuned_joinwarm3s_natdyn510_s3301"),
        ("s11_gs_native128", "native_goodspeed_n128_tail8_sync_gs600_s3301"),
        ("s11_llama_ra", "native_lag_n64_tail8_sync_cap20_llama_s3301"),
    ):
        run_dir = tmp_path / stage / tag
        raw = run_dir / "raw"
        art = raw / f"{tag}_artifacts"
        art.mkdir(parents=True)
        sched = "wisp" if "wisp_stop" in tag else ("fcfs" if "goodspeed" in tag else "capacity_knapsack")
        cfg = {"verification_batching": {"scheduler": sched, "wait_for_all_drafts": True}}
        (raw / f"{tag}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        (art / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        df = pd.DataFrame([{
            "verification_batch_id": 0, "verification_batch_size": 1,
            "verification_batch_measured_service_ms": 10.0, "server_arrival_ms": 5.0,
            "batch_start_ms": 5.0, "wall_clock_time_ms": 20.0,
            "verification_batch_eligible": 1, "verification_batch_clients_drafting": 0,
        }])
        df.to_csv(raw / f"{tag}.csv", index=False)
        if sched == "wisp":
            pd.DataFrame([{"batch_id": 0, "eligible": 1}]).to_csv(art / "wisp_decisions.csv", index=False)
        assert cdo.main(["--stage", stage, str(run_dir)]) == 0


def test_package_runs_s11_sanity_keys_no_outcome_words():
    for key in (
        "surplus_cap",
        "beta_fair_scale",
        "beta_fair_window_ms",
        "beta_fair_alpha_age",
        "beta_fair_join_warmup_ms",
        "lift_join_active_mean",
        "goodspeed_budget_tokens",
        "cycle_prompts",
    ):
        assert not any(w in key for w in OUTCOME_WORDS), key


def test_wisp_stop_initializes_cleanly_with_native_dyn_510s():
    sys.path.insert(0, str(REPO / "legacy" / "src"))
    from edge_specsim.lag_rule import (
        beta_fair_ra_setting,
        lag_rule_setting,
        membership_event_setting,
    )
    from edge_specsim.verification_queue import WispSettings

    vb_cfg = {
        "scheduler": "wisp",
        "dispatch_mode": "continuous",
        "wisp_service_ms": kc.WISP_FULL_BATCH_MS["native"],
        "wisp_batch_time_ms": list(kc.WISP_BATCH_TIME_MS["native"]),
        "wisp_stop": True,
        "causal_batching": True,
        "wait_for_all_drafts": True,
    }
    ctl_cfg = {"policy": "wisp"}
    sim_cfg = {"membership_event": "native_dyn_510s"}

    ws = WispSettings.from_config(vb_cfg)
    assert ws is not None and ws.stop is True
    assert lag_rule_setting(ctl_cfg, vb_cfg) is False
    assert beta_fair_ra_setting(ctl_cfg, vb_cfg) is None
    ev, join_at, leave_at = membership_event_setting(sim_cfg, vb_cfg)
    assert ev == "native_dyn_510s"
    assert len(join_at) == 112 and len(leave_at) == 96

    r = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_dyn_native")
    assert r.returncode == 0 and "PREFLIGHT OK (18 runs)" in r.stdout, r.stdout + r.stderr


def test_s11_dyn_native_cyc_stages_counts_pairing_and_preflight():
    # Smoke stage: 2 runs (1A + 1B), seed 3300, simulation.cycle_prompts=true
    smoke_lines = (
        kc.read_list(kc.LISTS_DIR / "s11_dyn_native_cyc_smoke_1A.txt")
        + kc.read_list(kc.LISTS_DIR / "s11_dyn_native_cyc_smoke_1B.txt")
    )
    assert len(smoke_lines) == 2
    smoke_tags = set()
    for line in smoke_lines:
        assert "--set simulation.cycle_prompts=true" in line, line
        assert "--set dataset.split=train" in line, line
        assert "--set simulation.questions_per_client=58" in line, line
        assert "--set simulation.population_n_max=128" in line, line
        smoke_tags.add(kc.tag_of(kc.split_words(line)))
    assert smoke_tags == {
        "native_lag_n128_tail8_sync_cap20_natdyn510_cyc_s3300",
        "native_lift_n128_tail8_sync_liftjoin_natdyn510_cyc_x7_s3300",
    }

    # Eval stage: 18 runs across 3 jobs, strict in-job per-seed pairing (1 seed x 6 arms per job)
    all_cyc_tags: set[str] = set()
    for job_idx, expected_seed in enumerate(kc.S11_DYN_SEEDS, 1):
        lines_a = kc.read_list(kc.LISTS_DIR / f"s11_dyn_native_cyc_{job_idx}A.txt")
        lines_b = kc.read_list(kc.LISTS_DIR / f"s11_dyn_native_cyc_{job_idx}B.txt")
        assert len(lines_a) == 3 and len(lines_b) == 3
        job_lines = lines_a + lines_b
        job_seeds = set()
        for line in job_lines:
            assert "--set simulation.cycle_prompts=true" in line, line
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=58" in line, line
            assert "--set simulation.population_n_max=128" in line, line
            words = kc.split_words(line)
            job_seeds.update(kc.option_values(words, "--seeds"))
            all_cyc_tags.add(kc.tag_of(words))
        assert job_seeds == {str(expected_seed)}, (job_idx, job_seeds)
    assert len(all_cyc_tags) == 18
    assert all_cyc_tags == kc.STAGE_TAGS["s11_dyn_native_cyc"]

    # Ensure prior s11_dyn_native lists do NOT have simulation.cycle_prompts=true
    for job_idx in (1, 2, 3):
        for slot in ("A", "B"):
            text = (kc.LISTS_DIR / f"s11_dyn_native_{job_idx}{slot}.txt").read_text(encoding="utf-8")
            assert "cycle_prompts" not in text

    r_smoke = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_dyn_native_cyc_smoke")
    assert r_smoke.returncode == 0 and "PREFLIGHT OK (2 runs)" in r_smoke.stdout, r_smoke.stdout + r_smoke.stderr

    r_eval = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_dyn_native_cyc")
    assert r_eval.returncode == 0 and "PREFLIGHT OK (18 runs)" in r_eval.stdout, r_eval.stdout + r_eval.stderr


def test_s11_g1_g2_fanout_stages_counts_pairing_and_preflight(tmp_path):
    # s11_g1_fanout40: 1 job, 20 runs (10A/10B), 4 arms x 5 seeds (3401..3405), gsm8k/test 20 qpc x 64
    g1_a = kc.read_list(kc.LISTS_DIR / "s11_g1_fanout40_1A.txt")
    g1_b = kc.read_list(kc.LISTS_DIR / "s11_g1_fanout40_1B.txt")
    assert len(g1_a) == 10 and len(g1_b) == 10
    g1_tags: set[str] = set()
    g1_seed_arms: dict[int, set[str]] = {}
    for line in g1_a + g1_b:
        assert "--set dataset.split=train" not in line, line
        assert "--set simulation.questions_per_client=20" in line, line
        assert "--set simulation.population_n_max=64" in line, line
        assert "--cells 6.3:40" in line, line
        words = kc.split_words(line)
        tag = kc.tag_of(words)
        g1_tags.add(tag)
        seed = int(kc.option_values(words, "--seeds")[0])
        g1_seed_arms.setdefault(seed, set()).add(tag.removesuffix(f"_s{seed}"))
    assert g1_tags == kc.STAGE_TAGS["s11_g1_fanout40"]
    assert set(g1_seed_arms) == set(kc.S11_G12_SEEDS)
    for seed, arms in g1_seed_arms.items():
        assert arms == {
            "fanout_lag_n40_sync",
            "fanout_lag_n40_sync_cap20",
            "fanout_lag_n40_sync_holdnever",
            "fanout_beta1_n40_sync_betatuned",
        }, (seed, arms)

    # s11_g2_fanout64: 1 job, 15 runs (8A/7B), 3 arms x 5 seeds (3401..3405), gsm8k/test 20 qpc x 64
    g2_a = kc.read_list(kc.LISTS_DIR / "s11_g2_fanout64_1A.txt")
    g2_b = kc.read_list(kc.LISTS_DIR / "s11_g2_fanout64_1B.txt")
    assert len(g2_a) == 8 and len(g2_b) == 7
    g2_tags: set[str] = set()
    g2_seed_arms: dict[int, set[str]] = {}
    for line in g2_a + g2_b:
        assert "--set dataset.split=train" not in line, line
        assert "--set simulation.questions_per_client=20" in line, line
        assert "--set simulation.population_n_max=64" in line, line
        assert "--cells 5.1:64" in line, line
        words = kc.split_words(line)
        tag = kc.tag_of(words)
        g2_tags.add(tag)
        seed = int(kc.option_values(words, "--seeds")[0])
        g2_seed_arms.setdefault(seed, set()).add(tag.removesuffix(f"_s{seed}"))
    assert g2_tags == kc.STAGE_TAGS["s11_g2_fanout64"]
    assert set(g2_seed_arms) == set(kc.S11_G12_SEEDS)
    for seed, arms in g2_seed_arms.items():
        assert arms == {
            "fanout_lag_n64_sync",
            "fanout_lag_n64_sync_cap20",
            "fanout_beta1_n64_sync_betatuned",
        }, (seed, arms)

    # Seed scoping: reject s3301 in s11_g1_fanout40
    lists = tmp_path / "lists"
    shutil.copytree(kc.LISTS_DIR, lists)
    p = lists / "s11_g1_fanout40_1A.txt"
    p.write_text(p.read_text().replace("_s3401", "_s3301").replace("--seeds 3401", "--seeds 3301"), encoding="utf-8")
    r_bad = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_g1_fanout40", "--lists-dir", str(lists))
    assert r_bad.returncode == 1 and "PREFLIGHT FAILED" in r_bad.stdout

    r_g1 = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_g1_fanout40")
    assert r_g1.returncode == 0 and "PREFLIGHT OK (20 runs)" in r_g1.stdout, r_g1.stdout + r_g1.stderr

    r_g2 = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_g2_fanout64")
    assert r_g2.returncode == 0 and "PREFLIGHT OK (15 runs)" in r_g2.stdout, r_g2.stdout + r_g2.stderr


def test_s11_g3_dynfair_stage_counts_pairing_and_preflight(tmp_path):
    # s11_g3_dynfair: 2 jobs, 10 runs (Job 1: 3A/3B seeds 3501..3503, 06:00:00; Job 2: 2A/2B seeds 3504..3505, 04:00:00),
    # 2 arms x 5 seeds (3501..3505), gsm8k/train 116 qpc x 64, dyn window 30/480
    expected_arms = {
        "fanout_lag_n64_sync_cap20_dyn510",
        "fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510",
    }
    job_specs = [
        ("1", (3501, 3502, 3503), 3, 3, "06:00:00"),
        ("2", (3504, 3505), 2, 2, "04:00:00"),
    ]
    g3_tags: set[str] = set()
    all_seeds: set[int] = set()
    for job_num, expected_seeds, exp_a, exp_b, _ in job_specs:
        g3_a = kc.read_list(kc.LISTS_DIR / f"s11_g3_dynfair_{job_num}A.txt")
        g3_b = kc.read_list(kc.LISTS_DIR / f"s11_g3_dynfair_{job_num}B.txt")
        assert len(g3_a) == exp_a and len(g3_b) == exp_b, (job_num, len(g3_a), len(g3_b))
        job_seed_arms: dict[int, set[str]] = {}
        for line in g3_a + g3_b:
            assert "--set dataset.split=train" in line, line
            assert "--set simulation.questions_per_client=116" in line, line
            assert "--set simulation.population_n_max=64" in line, line
            assert "--warmup-seconds 30" in line, line
            assert "--measurement-seconds 480" in line, line
            assert "--set simulation.membership_event=fanout_dyn_510s" in line, line
            assert "--set verification_batching.wait_for_all_drafts=true" in line, line
            assert "--cells 5.1:64" in line, line
            words = kc.split_words(line)
            tag = kc.tag_of(words)
            g3_tags.add(tag)
            if "_lag_" in tag:
                assert "--set controller.lag_rule_surplus_cap=20.0" in line, line
                assert "--set controller.beta_fair_join_warmup_ms=" not in line, line
            else:
                assert "--set controller.beta_fair_join_warmup_ms=3000.0" in line, line
                assert "--set controller.lag_rule_surplus_cap=" not in line, line
            seed = int(kc.option_values(words, "--seeds")[0])
            job_seed_arms.setdefault(seed, set()).add(tag.removesuffix(f"_s{seed}"))
        # Strict in-job per-seed pairing: every seed in this job runs both arms in the same job
        assert set(job_seed_arms) == set(expected_seeds), (job_num, job_seed_arms)
        for seed, arms in job_seed_arms.items():
            assert arms == expected_arms, (job_num, seed, arms)
        all_seeds.update(job_seed_arms)

    assert all_seeds == set(kc.S11_G3_SEEDS) == {3501, 3502, 3503, 3504, 3505}
    assert g3_tags == kc.STAGE_TAGS["s11_g3_dynfair"]
    assert len(g3_tags) == 10

    g3_jobs = [j for j in kc.read_stages() if j.stage == "s11_g3_dynfair"]
    assert [(j.job, j.mode, j.time, j.gate, j.list_a, j.list_b) for j in g3_jobs] == [
        ("1", "fanout", "06:00:00", "go", "s11_g3_dynfair_1A.txt", "s11_g3_dynfair_1B.txt"),
        ("2", "fanout", "04:00:00", "go", "s11_g3_dynfair_2A.txt", "s11_g3_dynfair_2B.txt"),
    ]

    # Seed scoping: reject out-of-range seeds (3301, 3401, 3506) in s11_g3_dynfair
    for bad_seed in (3301, 3401, 3506):
        lists = tmp_path / f"lists_{bad_seed}"
        shutil.copytree(kc.LISTS_DIR, lists)
        p = lists / "s11_g3_dynfair_2A.txt"
        p.write_text(
            p.read_text().replace("_s3504", f"_s{bad_seed}").replace("--seeds 3504", f"--seeds {bad_seed}"),
            encoding="utf-8",
        )
        r_bad = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_g3_dynfair", "--lists-dir", str(lists))
        assert r_bad.returncode == 1 and "PREFLIGHT FAILED" in r_bad.stdout

    r_g3 = _run_preflight("--split-rows", "train=7473,test=1319", "--stage", "s11_g3_dynfair")
    assert r_g3.returncode == 0 and "PREFLIGHT OK (10 runs)" in r_g3.stdout, r_g3.stdout + r_g3.stderr
