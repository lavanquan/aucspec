"""Unit and dry-run integration tests for the s20 (SIGMETRICS 2027 R14) Setonix kit & 4 GPU patches."""
from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (REPO_ROOT / "legacy" / "src", REPO_ROOT / "scripts" / "s19", REPO_ROOT / "scripts" / "s20"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import s19_common as s19
import s20_common as s20
import opencheck_controller_loop as ctrl
from edge_specsim.lag_rule import DepthForm, LagRuleState, PriceProfile, T_OUT_MS
from edge_specsim.models import VerificationResult
from edge_specsim.verification_batcher import VerificationBatcher
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest


def _make_req(cid: int, rid: int, cost: int, arr: float = 0.0) -> VerificationRequest:
    g = max(0, cost - 1)
    return VerificationRequest(
        client_id=cid,
        arrival_time=arr,
        gamma=g,
        candidate_token_ids=[0] * g,
        weight=1.0,
        deadline=None,
        expected_acceptance_rate=0.8,
        expected_acceptance_profile=[0.8] * g,
        context_token_ids=[],
        draft=None,  # type: ignore[arg-type]
        remaining_tokens=100,
        future=None,  # type: ignore[arg-type]
    )


def test_patch1_uniform_knapsack_fast_path_exact_and_fast():
    """Patch 1: O(|P| log |P|) uniform-cost fast path matches DP exactly and runs < 0.25 ms at N=128."""
    rng = random.Random(20261230)
    for _ in range(200):
        n = rng.randint(1, 36)
        cost = rng.choice([1, 5, 9, 13])
        bmax = rng.choice([8, 16, 32])
        budget = rng.choice([32, 64, 100])
        reqs = [_make_req(i, i, cost) for i in range(n)]
        vals = {i: round(rng.uniform(0.1, 200.0), 3) for i in range(n)}
        got = VerificationQueue._select_knapsack(reqs, bmax, budget, lambda r: vals[r.client_id])
        cap = min(bmax, budget // cost)
        expected_ids = sorted(sorted(range(n), key=lambda i: (-vals[i], i))[:cap])
        assert [r.client_id for r in got] == expected_ids

    # Speed test at N=128, cost=9, bmax=32, budget=100
    reqs_128 = [_make_req(i, i, 9) for i in range(128)]
    vals_128 = {i: rng.uniform(10.0, 500.0) for i in range(128)}
    t0 = time.perf_counter()
    for _ in range(100):
        res = VerificationQueue._select_knapsack(reqs_128, 32, 100, lambda r: vals_128[r.client_id])
        assert len(res) == 11
    per_call_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert per_call_ms < 0.25, f"uniform fast-sort took {per_call_ms:.3f} ms > 0.25 ms"


def test_patch2_and_patch3_batcher_bill_work_and_gc_isolation():
    """Patches 2 & 3: VerificationBatcher bills work_*_ms onto virtual clock when bill_controller_work=True."""

    class _DummyTarget:
        def verify_batch_sync(self, payload):
            return [
                VerificationResult(
                    accepted_length=1,
                    committed_token_ids=[1],
                    committed_text="",
                    target_greedy_token_ids=[1],
                    reached_eos=False,
                    target_latency_ms=20.0,
                )
                for _ in payload
            ]

    async def _run(bill: bool) -> float:
        vb = VerificationBatcher(
            _DummyTarget(), max_batch_size=8, batch_wait_ms=0.0, verify_token_budget=64,
            scheduler_name="fcfs", service_time_model="batch_wall",
            bill_controller_work=bill, isolate_gc=True,
        )
        # Inject synthetic 5 ms batch selection work
        vb._batch_work.elapsed_ms = 5.0
        fut = asyncio.get_running_loop().create_future()
        req = _make_req(0, 0, 5, arr=10.0)
        req.future = fut
        await vb._process([req], 64)
        meta, _ = fut.result()
        return meta.batch_start_ms

    start_off = asyncio.run(_run(False))
    start_on = asyncio.run(_run(True))
    assert start_off == pytest.approx(10.0)
    assert start_on == pytest.approx(15.0)


def test_patch4_adaptive_t_out_prevents_false_eviction():
    """Patch 4: adaptive_t_out scales as max(2000, 4*tbar + 2*max_own), preventing false live evictions."""
    lr_fixed = LagRuleState(
        client_ids=[0, 1], theta=0.13, gmax=8, budget=100, bmax=32,
        client_draft_profiles={0: (12.5, 10.0), 1: (12.5, 10.0)},
        stall_repair=True, adaptive_t_out=False,
    )
    lr_adapt = LagRuleState(
        client_ids=[0, 1], theta=0.13, gmax=8, budget=100, bmax=32,
        client_draft_profiles={0: (12.5, 10.0), 1: (12.5, 10.0)},
        stall_repair=True, adaptive_t_out=True,
    )
    lr_fixed.tbar = lr_adapt.tbar = 700.0
    lr_fixed.n_i[0] = lr_adapt.n_i[0] = 100.0
    lr_fixed.last_receipt_time[0] = lr_adapt.last_receipt_time[0] = 0.0
    assert lr_fixed.effective_t_out_ms() == T_OUT_MS
    assert lr_adapt.effective_t_out_ms() > 3000.0
    # At t=2500 ms (during a 700 ms heavy-batch regime): fixed evicts live clients [0, 1], adaptive keeps both!
    assert lr_fixed._find_stalled([], 2500.0, []) == [0, 1]
    assert lr_adapt._find_stalled([], 2500.0, []) == []


def test_server_grid_arms_and_s20_lists_and_preflight(tmp_path):
    """Verify server_grid arms (`server2`, `server12`), s20 lists, and local preflight/dry-run submit."""
    assert set(s19.arms_for("open", 16, "kind", 5201, arms_mode="server_grid")) == {"server2", "server12"}
    assert len(s20.stage_lines("s20_server_grid_7b14b")) == 40
    assert len(s20.stage_lines("s20_server_grid_32b")) == 20
    assert len(s20.stage_lines("s20_opencheck_ctrl")) == 30
    assert len(s20.stage_lines("s20_opencheck_switch")) == 5
    assert s20.lists_problems() == []

    # Verify submit_s20.sh --dry-run prints sbatch commands cleanly
    env = {**os.environ, "AUCSPEC_REPO": str(REPO_ROOT)}
    for stg in ("s20_server_grid_7b14b", "s20_server_grid_32b", "s20_opencheck_ctrl", "s20_opencheck_switch"):
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts/s20/submit_s20.sh"), "--dry-run", stg],
            env=env, capture_output=True, text=True, check=True,
        )
        assert "sbatch --parsable" in proc.stdout


def test_opencheck_controller_dry_run_steady_and_switch(tmp_path):
    """End-to-end --dry-run test of steady congested open-check controller + 510 s global switching trace."""
    steady_dir = tmp_path / "steady"
    rc = ctrl.main([
        "--target", "7b", "--clients", "32", "--seed", "5201",
        "--arms", "liftra,none,server8,fcfs8,vtc8,wf",
        "--bmax", "32", "--budget", "100", "--gmax", "8",
        "--bill-work", "--isolate-gc", "--adaptive-t-out",
        "--out-dir", str(steady_dir), "--dry-run",
    ])
    assert rc == 0
    summary = json.loads((steady_dir / "summary.json").read_text(encoding="utf-8"))
    by_arm = {r["arm"]: r for r in summary["results"]}
    assert by_arm["liftra"]["gc_billed"] == 0
    assert by_arm["liftra"]["false_evictions"] == 0
    assert by_arm["liftra"]["select_per_batch_ms"] < 1.0
    assert by_arm["liftra"]["work_per_batch_ms"] < 5.0
    assert by_arm["liftra"]["floor_tok_s"] > by_arm["none"]["floor_tok_s"]

    switch_dir = tmp_path / "switch"
    rc2 = ctrl.main([
        "--target", "7b", "--clients", "64", "--seed", "5201",
        "--trace", "switch_510s",
        "--bmax", "32", "--budget", "100", "--gmax", "8",
        "--bill-work", "--isolate-gc", "--adaptive-t-out",
        "--out-dir", str(switch_dir), "--dry-run",
    ])
    assert rc2 == 0
    sw_sum = json.loads((switch_dir / "summary.json").read_text(encoding="utf-8"))
    r_sw = sw_sum["results"][0]
    assert r_sw["gc_billed"] == 0
    assert r_sw["false_evictions"] == 0
    # Verify global switch actually switched away from clients in P3 (15 fast + 1 slow) and returned in P4!
    modes = {lbl: mode for _, lbl, mode in r_sw["switch_log"]}
    assert modes["P3_15_fast_1_slow"] in ("none", "server")
    assert modes["P4_16_fast"] == "clients"


def test_live_open_engine_adapter_path_with_mock_bench():
    """Verify LiveOpenEngine (dry_run=False code path) works end-to-end against OpenTargetAdapter/OpenDraftAdapter API."""

    class _MockTarget:
        def reset_prefix_cache(self):
            return True

        def step_all(self, new_q_specs, check_specs):
            out = {}
            for rid, prompt_ids, limit in new_q_specs:
                out[rid] = ([42], "x", False, None, 0)
            for rid, ctx, drafts, rem in check_specs:
                k = min(rem, len(drafts) + 1)
                out[rid] = ([7] * k, "y", k >= rem, "stop" if k >= rem else None, 0)
            return out

    class _MockDraft:
        def draft_round(self, items, g, timer):
            return {rid: [7] * g for rid, _ in items}, 0.5, 1.0, 2.0, g

        def close(self, rids):
            pass

    class _MockBench:
        target_adapter = _MockTarget()
        draft_adapter = _MockDraft()

        def load_raw_splits(self):
            return [("t" + str(i), f"q{i}") for i in range(s19.POOL_TEST)], [
                ("tr" + str(i), f"p{i}") for i in range(s19.POOL_TRAIN)
            ]

        def build(self, text):
            return [1, 2, 3, 4]

    live = ctrl.LiveOpenEngine("7b", 5201, 8, bench=_MockBench())
    for arm in ("none", "server8", "liftra"):
        res = ctrl.run_arm(
            arm=arm, target="7b", n_clients=8, seed=5201,
            bmax=32, budget=100, gmax=8,
            bill_work=True, isolate_gc=True, adaptive_t_out=True,
            end_ms=2000.0, warm_ms=500.0, dry_run=False, live_engine=live,
        )
        assert res["floor_tok_s"] > 0.0
        assert res["gc_billed"] == 0
        assert res["false_evictions"] == 0
