"""Closed-loop open-check controller & global-switching GPU runner for SIGMETRICS 2027 (s20).

Combines:
  1. Persistent-KV `open check` verification (scripts/s19/open_answer.py)
  2. Patched `edge_specsim` core:
     - O(|P| log |P|) uniform-cost fast-sort in VerificationQueue._select_knapsack
     - Real CPU selection work (`work_*_ms`) billed directly onto the virtual clock (--bill-work)
     - GC isolation (`gc.collect(); gc.freeze(); gc.disable()` + unbilled cleanup + gc.csv, --isolate-gc)
     - Adaptive idle/stall timeout `max(2000, 4*tbar + 2*max_own)` (--adaptive-t-out)
     - Single load-independent acceptance prior across all N
  3. All controller arms (`liftra`, `none`, `server8`, `fcfs8`, `fixed8`, `wf`, `target_lift`,
     `wisp_s`, `vtc8`) plus the 510 s changing-population global placement switching trace
     (`switch_510s`: 16 fast -> 64 fast -> 15 fast + 1 slow -> 16 fast).

Supports `--dry-run` with a pure-Python stand-in verifier (no torch/vLLM required) for local unit testing.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import heapq
import json
import math
import random
import statistics as st
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
for p in (REPO_ROOT / "legacy" / "src", KIT_DIR.parent / "s19", KIT_DIR.parent / "s18"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import s19_common as s19  # noqa: E402
import s20_common as s20  # noqa: E402
from edge_specsim.lag_rule import (  # noqa: E402
    DepthForm,
    LagRuleState,
    PriceProfile,
    T_OUT_MS,
)
from edge_specsim.verification_queue import VerificationQueue, VerificationRequest  # noqa: E402
from edge_specsim.work_timer import WorkTimer  # noqa: E402


# Measured s19 open-check 7B/14B affine profiles for global switching & stand-in dry runs (ms)
OPEN_CHECK_PROFILES_MS = {
    "7b": {"a": 20.2829, "b": 0.12220, "d": 11.694, "t0": 18.9221, "tr": 0.00536, "tf": 0.13038, "td": 10.6},
    "14b": {"a": 36.6873, "b": 0.17356, "d": 31.841, "t0": 29.5410, "tr": 0.02028, "tf": 0.26128, "td": 12.1},
}

# Fixed unscaled offline 7B open-check profile (used by LIFT-RA across all models)
OFFLINE_7B_PRICE = PriceProfile(fixed_ms=18.9221, per_request_ms=0.00536, per_position_ms=0.13038)

SWITCH_510S_PHASES = (
    # (start_ms, end_ms, label, active_fast, active_slow)
    (0.0, 150_000.0, "P1_16_fast", 16, 0),
    (150_000.0, 270_000.0, "P2_64_fast", 64, 0),
    (270_000.0, 390_000.0, "P3_15_fast_1_slow", 15, 1),
    (390_000.0, 510_000.0, "P4_16_fast", 16, 0),
)


@dataclass
class SimClient:
    client_id: int
    speed_tok_s: float
    rtt_ms: float
    fix_ms: float = 12.5
    alpha_mean: float = 0.82
    active: bool = True
    tokens_delivered: int = 0
    window_tokens: int = 0
    phase_tokens: dict[str, int] = field(default_factory=dict)
    vtc_counter: float = 0.0
    wf_recent: list[tuple[float, int]] = field(default_factory=list)
    alpha_succ: list[float] = field(default_factory=lambda: [1.0] * 16)
    alpha_fail: list[float] = field(default_factory=lambda: [1.0] * 16)

    def ucb_profile(self, gmax: int) -> list[float]:
        # Single load-independent Beta(1,1) prior + empirical-Bernstein UCB across all N
        out = []
        for k in range(gmax):
            n = self.alpha_succ[k] + self.alpha_fail[k]
            mean = self.alpha_succ[k] / n
            bonus = math.sqrt(max(0.0, 2.0 * mean * (1.0 - mean) * math.log(20.0) / n)) + 3.0 * math.log(20.0) / n
            out.append(max(1e-6, min(1.0 - 1e-6, mean + bonus)))
        return out

    def point_profile(self, gmax: int) -> list[float]:
        return [max(1e-6, min(1.0 - 1e-6, self.alpha_succ[k] / (self.alpha_succ[k] + self.alpha_fail[k]))) for k in range(gmax)]

    def record_outcome(self, drafted: int, accepted: int) -> None:
        for k in range(min(accepted, len(self.alpha_succ))):
            self.alpha_succ[k] += 1.0
        if accepted < drafted and accepted < len(self.alpha_fail):
            self.alpha_fail[accepted] += 1.0

    def draft_round_ms(self, gamma: int) -> float:
        if gamma <= 0:
            return self.rtt_ms
        return self.rtt_ms + self.fix_ms + 1000.0 * gamma / self.speed_tok_s

    def solo_ceiling(self, prof: dict[str, float], gmax: int) -> float:
        best = 0.0
        p = self.point_profile(gmax)
        for g in range(gmax + 1):
            phi = 1.0
            prod = 1.0
            for k in range(g):
                prod *= p[k]
                phi += prod
            step = prof["t0"] + prof["tr"] + prof["tf"] * (g + 1)
            rate = 1000.0 * phi / (self.draft_round_ms(g) + step)
            if rate > best:
                best = rate
        return best


def global_placement_decision(active_clients: list[SimClient], prof: dict[str, float], gmax: int) -> str:
    """Section 4.1 global placement rule: compare x_none(N), x_server(N), and min(min_i x_i^solo, x_clients(N))."""
    n = max(1, len(active_clients))
    r_max = max(c.rtt_ms for c in active_clients)
    x_none = 1000.0 / (prof["a"] + prof["b"] * n + (r_max + n * prof["d"]) / 300.0)
    # Approximate server8 floor
    phi8 = 6.9
    t_srv = 8.0 * prof["td"] + (prof["t0"] + prof["tr"] * n + prof["tf"] * n * 9.0) + (n / 44.0) * prof["d"]
    x_server = 1000.0 * 300.0 / (r_max + (1.5 + 299.0 / phi8) * t_srv)
    min_solo = min(c.solo_ceiling(prof, gmax) for c in active_clients)
    # Client batch ceiling
    b_fit = min(32, 100 // (gmax + 1))
    mu_ver = 1000.0 * b_fit * phi8 / (prof["t0"] + prof["tr"] * b_fit + prof["tf"] * b_fit * (gmax + 1))
    x_cli = min(min_solo, mu_ver / n)
    if x_cli >= max(x_none, x_server):
        return "clients"
    return "server" if x_server >= x_none else "none"


class LiveOpenEngine:
    """Live Setonix GPU adapter wrapping s19.placement_loop.LoopBench (OpenTargetAdapter + OpenDraftAdapter).

    Loads Qwen2.5-{7B,14B} target and Qwen2.5-1.5B draft via vLLM 0.9.1 OpenAnswers on Setonix,
    dispenses disjoint GSM8K natural-answer prompts (512-token limit) per seed, drafts candidate
    tokens unbilled on the draft adapter, and times real batched target verification passes.
    """

    def __init__(self, target: str, seed: int, n_clients: int, *, bench: Any | None = None) -> None:
        import placement_loop as pl

        self.target_name = target
        self.seed = seed
        self.prof = OPEN_CHECK_PROFILES_MS[target]
        self.limit = s19.LOOP_LIMIT  # 512 natural answer tokens
        if bench is None:
            bench = pl.LoopBench(target, "open", "open_answers", "same_engine")
            bench.load_target()
            bench.load_draft()
        self.bench = bench
        test_items, train_items = bench.load_raw_splits()
        part_raw = s19.pool_part(test_items, train_items, seed)
        self.part_tokens = [(sid, bench.build(text)) for sid, text in part_raw]
        self._banks: dict[int, list[tuple[str, list[int]]]] = {cid: [] for cid in range(n_clients)}
        for idx, item in enumerate(self.part_tokens):
            self._banks[idx % n_clients].append(item)
        self._next_idx: dict[int, int] = {cid: 0 for cid in range(n_clients)}
        self._req_seq = 1
        self._open_ans: dict[int, dict[str, Any]] = {}  # cid -> {req_id, prompt_ids, context, tokens, read_done}

    def _ensure_answer(self, cid: int) -> dict[str, Any]:
        ans = self._open_ans.get(cid)
        if ans is not None:
            return ans
        bank = self._banks[cid % len(self._banks)]
        pos = self._next_idx[cid % len(self._banks)]
        self._next_idx[cid % len(self._banks)] = (pos + 1) % len(bank)
        _, prompt_ids = bank[pos]
        rid = self._req_seq
        self._req_seq += 1
        ans = {"req_id": rid, "prompt_ids": list(prompt_ids), "context": list(prompt_ids), "tokens": 0, "read_done": False}
        self._open_ans[cid] = ans
        return ans

    def reset_for_arm(self) -> None:
        to_close = [a["req_id"] for a in self._open_ans.values()]
        if to_close and self.bench.draft_adapter is not None:
            self.bench.draft_adapter.close(to_close)
        self._open_ans.clear()
        if hasattr(self.bench.target_adapter, "reset_prefix_cache"):
            self.bench.target_adapter.reset_prefix_cache()

    def step_ordinary(self, m: int) -> float:
        new_q_specs, check_specs = [], []
        for cid in range(m):
            ans = self._ensure_answer(cid)
            if not ans["read_done"]:
                new_q_specs.append((ans["req_id"], ans["prompt_ids"], self.limit))
            else:
                check_specs.append((ans["req_id"], ans["context"], [], self.limit - ans["tokens"]))
        t0 = time.perf_counter()
        res = self.bench.target_adapter.step_all(new_q_specs, check_specs)
        ms = 1000.0 * (time.perf_counter() - t0)
        for cid in range(m):
            ans = self._open_ans.get(cid)
            if ans and ans["req_id"] in res:
                toks, _, finished, _, _ = res[ans["req_id"]]
                ans["read_done"] = True
                ans["context"].extend(toks)
                ans["tokens"] += len(toks)
                if finished or ans["tokens"] >= self.limit:
                    self._open_ans.pop(cid, None)
        return ms

    def step_server_draft(self, m: int, g: int) -> tuple[float, list[int]]:
        new_q_specs, draft_items, ready_cids = [], [], []
        for cid in range(m):
            ans = self._ensure_answer(cid)
            if not ans["read_done"]:
                new_q_specs.append((ans["req_id"], ans["prompt_ids"], self.limit))
            else:
                draft_items.append((ans["req_id"], ans["context"]))
                ready_cids.append(cid)
        draft_ms = 0.0
        draft_out: dict[int, list[int]] = {}
        if draft_items:
            draft_out, f_ms, d1_ms, dr_ms, _ = self.bench.draft_adapter.draft_round(draft_items, g, time.perf_counter)
            draft_ms = f_ms + d1_ms + dr_ms
        check_specs = [
            (self._open_ans[cid]["req_id"], self._open_ans[cid]["context"], draft_out.get(self._open_ans[cid]["req_id"], []),
             self.limit - self._open_ans[cid]["tokens"])
            for cid in ready_cids
        ]
        t0 = time.perf_counter()
        res = self.bench.target_adapter.step_all(new_q_specs, check_specs)
        verify_ms = 1000.0 * (time.perf_counter() - t0)
        useful, to_close = [], []
        for cid in range(m):
            ans = self._open_ans.get(cid)
            if ans and ans["req_id"] in res:
                toks, _, finished, _, _ = res[ans["req_id"]]
                ans["read_done"] = True
                ans["context"].extend(toks)
                ans["tokens"] += len(toks)
                useful.append(len(toks))
                if finished or ans["tokens"] >= self.limit:
                    to_close.append(ans["req_id"])
                    self._open_ans.pop(cid, None)
            else:
                useful.append(0)
        if to_close:
            self.bench.draft_adapter.close(to_close)
        return draft_ms + verify_ms, useful

    def verify_open_batch(self, requests: list[VerificationRequest], clients: dict[int, SimClient]) -> tuple[float, list[int]]:
        new_q_specs, check_specs = [], []
        # Draft candidate tokens unbilled per distinct requested gamma > 0
        by_g: dict[int, list[tuple[int, list[int]]]] = {}
        req_ans: list[tuple[int, dict[str, Any], int]] = []
        for req in requests:
            cid = int(req.client_id)
            ans = self._ensure_answer(cid)
            req_ans.append((cid, ans, req.gamma))
            if not ans["read_done"]:
                new_q_specs.append((ans["req_id"], ans["prompt_ids"], self.limit))
            elif req.gamma > 0:
                by_g.setdefault(req.gamma, []).append((ans["req_id"], ans["context"]))
        draft_out: dict[int, list[int]] = {}
        for g_val, items in by_g.items():
            out_g, *_ = self.bench.draft_adapter.draft_round(items, g_val, time.perf_counter)
            draft_out.update(out_g)
        for cid, ans, g_val in req_ans:
            if ans["read_done"]:
                cands = draft_out.get(ans["req_id"], []) if g_val > 0 else []
                check_specs.append((ans["req_id"], ans["context"], cands, self.limit - ans["tokens"]))
        t0 = time.perf_counter()
        res = self.bench.target_adapter.step_all(new_q_specs, check_specs)
        verify_ms = 1000.0 * (time.perf_counter() - t0)
        useful, to_close = [], []
        for cid, ans, _ in req_ans:
            if ans["req_id"] in res:
                toks, _, finished, _, _ = res[ans["req_id"]]
                ans["read_done"] = True
                ans["context"].extend(toks)
                ans["tokens"] += len(toks)
                useful.append(len(toks))
                if finished or ans["tokens"] >= self.limit:
                    to_close.append(ans["req_id"])
                    self._open_ans.pop(cid, None)
            else:
                useful.append(1)
        if to_close:
            self.bench.draft_adapter.close(to_close)
        return verify_ms, useful


class StandInOpenEngine:
    """Pure-Python deterministic stand-in for OpenAnswers (used in --dry-run and unit tests)."""

    def __init__(self, target: str, seed: int) -> None:
        self.prof = OPEN_CHECK_PROFILES_MS[target]
        self.rng = random.Random(seed * 131 + 7)

    def step_ordinary(self, m: int) -> float:
        return self.prof["a"] + self.prof["b"] * m

    def step_server_draft(self, m: int, g: int) -> tuple[float, list[int]]:
        ms = g * self.prof["td"] + self.prof["t0"] + self.prof["tr"] * m + self.prof["tf"] * m * (g + 1)
        useful = []
        for _ in range(m):
            acc = 0
            while acc < g and self.rng.random() < 0.82:
                acc += 1
            useful.append(acc + 1)
        return ms, useful

    def verify_open_batch(self, requests: list[VerificationRequest], clients: dict[int, SimClient]) -> tuple[float, list[int]]:
        b = len(requests)
        pos = sum(req.verifier_token_cost for req in requests)
        ms = self.prof["t0"] + self.prof["tr"] * b + self.prof["tf"] * pos
        useful = []
        for req in requests:
            c = clients[int(req.client_id)]
            g = req.gamma
            acc = 0
            while acc < g and self.rng.random() < c.alpha_mean:
                acc += 1
            useful.append(acc + 1)
        return ms, useful


class GcTracker:
    """Tracks GC collections and guarantees gc.billed == 0 when isolate_gc is enabled."""

    def __init__(self, isolate: bool, cleanup_every: int = 200) -> None:
        self.isolate = isolate
        self.cleanup_every = max(1, cleanup_every)
        self._steps = 0
        self.rows: list[dict[str, Any]] = []
        self._in_timed = False
        self._was_enabled = gc.isenabled()
        self._cb: Callable | None = None

    def start(self) -> None:
        if self.isolate:
            gc.collect()
            gc.freeze()
            gc.disable()

        def _hook(phase: str, info: dict) -> None:
            if phase == "stop":
                self.rows.append({
                    "generation": info.get("generation", -1),
                    "collected": info.get("collected", 0),
                    "billed": 1 if self._in_timed else 0,
                })

        self._cb = _hook
        gc.callbacks.append(_hook)

    def enter_timed(self) -> None:
        self._in_timed = True

    def exit_timed(self) -> None:
        self._in_timed = False

    def unbilled_cleanup(self) -> None:
        self._steps += 1
        if self.isolate and (self._steps % self.cleanup_every == 0):
            gc.collect()

    def stop(self) -> None:
        if self._cb is not None and self._cb in gc.callbacks:
            gc.callbacks.remove(self._cb)
        if self.isolate and self._was_enabled:
            gc.enable()

    @property
    def billed_count(self) -> int:
        return sum(r["billed"] for r in self.rows)


def _make_clients(n: int, seed: int, *, include_slow: bool = False) -> dict[int, SimClient]:
    rng = random.Random(seed * 997 + n)
    clients: dict[int, SimClient] = {}
    for cid in range(n):
        # Fast local desktop/M-series mix around kind client (120..180 tok/s, 2.5..5.5 ms RTT)
        # Positional acceptance around 0.86..0.92 yields phi(8) ~ 6.1..7.3 matching GSM8K Qwen2.5-1.5B/7B
        spd = rng.uniform(120.0, 180.0)
        rtt = rng.uniform(2.5, 5.5)
        alpha = rng.uniform(0.86, 0.92)
        if include_slow and cid == n - 1:
            spd, rtt = 25.0, 55.0
        clients[cid] = SimClient(client_id=cid, speed_tok_s=spd, rtt_ms=rtt, alpha_mean=alpha)
    return clients


def run_arm(
    arm: str,
    target: str,
    n_clients: int,
    seed: int,
    *,
    bmax: int,
    budget: int,
    gmax: int,
    bill_work: bool,
    isolate_gc: bool,
    adaptive_t_out: bool,
    end_ms: float,
    warm_ms: float,
    trace: str | None = None,
    dry_run: bool = True,
    live_engine: LiveOpenEngine | None = None,
) -> dict[str, Any]:
    """Run one controller or placement arm over [0, end_ms] on the virtual clock."""
    prof = OPEN_CHECK_PROFILES_MS[target]
    if dry_run:
        engine: Any = StandInOpenEngine(target, seed)
    else:
        engine = live_engine if live_engine is not None else LiveOpenEngine(target, seed, 65 if trace == "switch_510s" else n_clients)
        engine.reset_for_arm()

    gc_tracker = GcTracker(isolate=isolate_gc)
    gc_tracker.start()

    try:
        # Pure ordinary decoding (`none`) or co-located `server8`
        if arm in ("none", "server8"):
            clients = _make_clients(n_clients, seed)
            t = 0.0
            batches = 0
            while t < end_ms:
                gc_tracker.enter_timed()
                if arm == "none":
                    dt = engine.step_ordinary(n_clients)
                    toks = [1] * n_clients
                else:
                    dt, toks = engine.step_server_draft(n_clients, 8)
                gc_tracker.exit_timed()
                gc_tracker.unbilled_cleanup()
                t += dt
                batches += 1
                if t > warm_ms:
                    for cid, k in enumerate(toks):
                        clients[cid].window_tokens += k
            secs = (end_ms - warm_ms) / 1000.0
            rates = [c.window_tokens / secs for c in clients.values()]
            return {
                "arm": arm, "floor_tok_s": round(min(rates), 3), "goodput_tok_s": round(sum(rates), 2),
                "batches": batches, "mean_draft": 0.0 if arm == "none" else 8.0,
                "work_total_ms": 0.0, "gc_billed": gc_tracker.billed_count, "false_evictions": 0,
            }

        # Client-drafting arms + 510 s global switching trace
        is_switch = trace == "switch_510s"
        total_n = 65 if is_switch else n_clients
        clients = _make_clients(total_n, seed, include_slow=is_switch)
        if is_switch:
            # Clients 0..15 active in P1; 16..63 join in P2; client 64 (slow) joins in P3
            for cid in range(16, total_n):
                clients[cid].active = False

        draft_profiles = {cid: (c.fix_ms, 1000.0 / c.speed_tok_s) for cid, c in clients.items()}
        lag_rule: LagRuleState | None = None
        if arm in ("liftra", "target_lift"):
            join_map = ({cid: 150_000.0 for cid in range(16, 64)} | {64: 270_000.0}) if is_switch else None
            lag_rule = LagRuleState(
                client_ids=list(clients.keys()),
                theta=OFFLINE_7B_PRICE.per_position_ms,
                gmax=gmax,
                budget=budget,
                bmax=bmax,
                client_draft_profiles=draft_profiles,
                join_at=join_map,
                surplus_cap=20.0,
                stall_repair=True,
                depth_form=DepthForm(reaction=0.3, half_round=True),
                first_requests=True,
                price_profile=OFFLINE_7B_PRICE,
                aging_only=(arm == "target_lift"),
                target_rate_x=40.0 if arm == "target_lift" else None,
                adaptive_t_out=adaptive_t_out,
            )

        # Event queue of (arrival_ms, cid, draft_len, req_id)
        arrivals: list[tuple[float, int, int, int]] = []
        waiting: list[VerificationRequest] = []
        req_seq = 0

        def choose_gamma(cid: int, now: float) -> int:
            if arm in ("fcfs8", "fixed8", "vtc8"):
                return gmax
            if arm == "wisp_s":
                return gmax
            if arm == "wf":
                return gmax
            if lag_rule is not None:
                c = clients[cid]
                q_s = sum(r.verifier_token_cost for r in waiting) * OFFLINE_7B_PRICE.per_position_ms
                g, _ = lag_rule.choose_depth(cid, now, c.ucb_profile(gmax), fill=0.5, q_s=q_s)
                return g
            return gmax

        # Seed initial active clients at t = 0
        for cid, c in clients.items():
            if c.active:
                g = choose_gamma(cid, 0.0)
                heapq.heappush(arrivals, (c.draft_round_ms(g), cid, g, req_seq))
                req_seq += 1

        server_free_ms = 0.0
        batches = 0
        select_total_ms = 0.0
        work_total_ms = 0.0
        draft_sum = 0
        round_cnt = 0
        switch_log: list[tuple[float, str, str]] = []
        current_phase_idx = 0
        current_mode = "clients"

        def phase_of(t_ms: float) -> tuple[int, str]:
            for idx, (s, e, lbl, _, _) in enumerate(SWITCH_510S_PHASES):
                if s <= t_ms < e:
                    return idx, lbl
            return len(SWITCH_510S_PHASES) - 1, SWITCH_510S_PHASES[-1][2]

        while True:
            # Advance arrivals up to server_free_ms (or jump to next arrival if queue empty)
            if not waiting:
                if not arrivals or arrivals[0][0] >= end_ms:
                    break
                server_free_ms = max(server_free_ms, arrivals[0][0])
            while arrivals and arrivals[0][0] <= server_free_ms:
                arr_t, cid, g, rid = heapq.heappop(arrivals)
                if not clients[cid].active:
                    continue
                c_obj = clients[cid]
                req = VerificationRequest(
                    client_id=cid,
                    arrival_time=arr_t,
                    gamma=g,
                    candidate_token_ids=[0] * g,
                    weight=1.0,
                    deadline=None,
                    expected_acceptance_rate=c_obj.alpha_mean,
                    expected_acceptance_profile=c_obj.point_profile(g),
                    context_token_ids=[],
                    draft=None,  # type: ignore[arg-type]
                    remaining_tokens=512,
                    future=None,  # type: ignore[arg-type]
                )
                waiting.append(req)

            if server_free_ms >= end_ms or not waiting:
                break

            # Global placement switching check on phase transitions in switch_510s
            if is_switch:
                pidx, plbl = phase_of(server_free_ms)
                if pidx != current_phase_idx:
                    current_phase_idx = pidx
                    _, _, _, nf, ns = SWITCH_510S_PHASES[pidx]
                    for cid in range(total_n):
                        want = (cid < nf) or (ns > 0 and cid == total_n - 1)
                        was = clients[cid].active
                        clients[cid].active = want
                        if want and not was:
                            g0 = 0 if lag_rule is not None else gmax
                            heapq.heappush(arrivals, (server_free_ms + clients[cid].draft_round_ms(g0), cid, g0, req_seq))
                            req_seq += 1
                    act_list = [c for c in clients.values() if c.active]
                    prev_mode = current_mode
                    current_mode = global_placement_decision(act_list, prof, gmax)
                    switch_log.append((round(server_free_ms, 1), plbl, current_mode))
                    # When switching back from none/server into clients mode, reset last_receipt_time
                    # and re-seed active clients so P3's ordinary-decoding interval does not trigger stall eviction.
                    if current_mode == "clients" and prev_mode != "clients" and lag_rule is not None:
                        waiting.clear()
                        arrivals.clear()
                        for c in act_list:
                            cid = c.client_id
                            lag_rule.last_receipt_time[cid] = server_free_ms
                            lag_rule.idle_since[cid] = None
                            lag_rule.in_flight[cid] = True
                            g_re = choose_gamma(cid, server_free_ms)
                            heapq.heappush(arrivals, (server_free_ms + c.draft_round_ms(g_re), cid, g_re, req_seq))
                            req_seq += 1
                # If global rule switched away from client drafting (e.g. P3 slow client), serve via ordinary decoding step
                if current_mode != "clients":
                    act_ids = [cid for cid, c in clients.items() if c.active]
                    gc_tracker.enter_timed()
                    dt = engine.step_ordinary(len(act_ids))
                    gc_tracker.exit_timed()
                    gc_tracker.unbilled_cleanup()
                    server_free_ms += dt
                    batches += 1
                    _, plbl = phase_of(server_free_ms)
                    for cid in act_ids:
                        if server_free_ms > warm_ms:
                            clients[cid].window_tokens += 1
                            clients[cid].phase_tokens[plbl] = clients[cid].phase_tokens.get(plbl, 0) + 1
                    continue

            # Measure controller batch selection work
            sel_timer = WorkTimer()
            with sel_timer:
                if arm in ("fcfs8", "fixed8"):
                    order = sorted(range(len(waiting)), key=lambda i: (waiting[i].arrival_time, waiting[i].client_id))
                    selected, used = [], 0
                    for i in order:
                        if len(selected) >= bmax:
                            break
                        if used + waiting[i].verifier_token_cost > budget and selected:
                            continue
                        selected.append(waiting[i])
                        used += waiting[i].verifier_token_cost
                elif arm == "vtc8":
                    order = sorted(range(len(waiting)), key=lambda i: (clients[waiting[i].client_id].vtc_counter, waiting[i].arrival_time))
                    selected, used = [], 0
                    for i in order:
                        if len(selected) >= bmax:
                            break
                        if used + waiting[i].verifier_token_cost > budget and selected:
                            continue
                        selected.append(waiting[i])
                        used += waiting[i].verifier_token_cost
                elif arm == "wf":
                    def wf_val(req: VerificationRequest) -> float:
                        c = clients[int(req.client_id)]
                        c.wf_recent = [(wt, wk) for wt, wk in c.wf_recent if server_free_ms - wt <= 60_000.0]
                        rate = sum(wk for _, wk in c.wf_recent) / 60.0
                        return 1.0 / (rate + 1.0)
                    selected = VerificationQueue._select_knapsack(waiting, bmax, budget, wf_val)
                elif arm == "wisp_s":
                    order = sorted(range(len(waiting)), key=lambda i: (waiting[i].arrival_time, waiting[i].client_id))
                    selected, used = [], 0
                    for i in order:
                        if len(selected) >= bmax:
                            break
                        if used + waiting[i].verifier_token_cost > budget and selected:
                            continue
                        selected.append(waiting[i])
                        used += waiting[i].verifier_token_cost
                else:
                    # LIFT-RA / Target-LIFT using LagRuleState + patched O(|P| log |P|) _select_knapsack
                    plan = lag_rule.plan_batch(
                        waiting, server_free_ms, budget, bmax, VerificationQueue._select_knapsack
                    )
                    selected = list(plan.selected)
                    lag_rule.commit_batch(plan, waiting, selected)

            if bill_work:
                server_free_ms += sel_timer.elapsed_ms
            select_total_ms += sel_timer.elapsed_ms
            work_total_ms += sel_timer.elapsed_ms

            sel_ids = {id(r) for r in selected}
            waiting = [r for r in waiting if id(r) not in sel_ids]

            # Timed verification call (GC isolated)
            gc_tracker.enter_timed()
            verify_ms, useful_list = engine.verify_open_batch(selected, clients)
            gc_tracker.exit_timed()
            gc_tracker.unbilled_cleanup()

            finish_ms = server_free_ms + verify_ms
            batches += 1

            # Controller receipt & batch-end update (measured and billed when bill_work=True)
            upd_timer = WorkTimer()
            with upd_timer:
                if lag_rule is not None:
                    lag_rule.on_batch_end(
                        batch_id=batches,
                        k=len(selected),
                        positions=sum(r.verifier_token_cost for r in selected),
                        start_ms=server_free_ms,
                        end_ms=finish_ms,
                        new_questions=0,
                    )
                _, plbl = phase_of(finish_ms)
                for req, k_tok in zip(selected, useful_list):
                    cid = int(req.client_id)
                    c = clients[cid]
                    c.record_outcome(req.gamma, max(0, k_tok - 1))
                    c.tokens_delivered += k_tok
                    c.vtc_counter += float(k_tok)
                    c.wf_recent.append((finish_ms, k_tok))
                    draft_sum += req.gamma
                    round_cnt += 1
                    if finish_ms > warm_ms:
                        c.window_tokens += k_tok
                        c.phase_tokens[plbl] = c.phase_tokens.get(plbl, 0) + k_tok
                    if lag_rule is not None:
                        lag_rule.on_receipt(
                            client_id=cid,
                            n_tok=k_tok,
                            rec_t=finish_ms,
                            arrival_ms=req.arrival_time,
                            uplink_ms=c.rtt_ms / 2.0,
                        )
                    if c.active and finish_ms < end_ms:
                        g_next = choose_gamma(cid, finish_ms)
                        heapq.heappush(arrivals, (finish_ms + c.draft_round_ms(g_next), cid, g_next, req_seq))
                        req_seq += 1

            if bill_work:
                finish_ms += upd_timer.elapsed_ms
            work_total_ms += upd_timer.elapsed_ms
            server_free_ms = finish_ms

        secs = (end_ms - warm_ms) / 1000.0
        if is_switch:
            phase_floors = {}
            for s_ms, e_ms, plbl, nf, ns in SWITCH_510S_PHASES:
                dur = (e_ms - max(s_ms, warm_ms)) / 1000.0
                act_ids = list(range(nf)) + ([total_n - 1] if ns > 0 else [])
                phase_floors[plbl] = round(min(clients[cid].phase_tokens.get(plbl, 0) / dur for cid in act_ids), 3)
            floor_val = round(st.fmean(phase_floors.values()), 3)
            goodput_val = round(sum(c.window_tokens for c in clients.values()) / secs, 2)
        else:
            rates = [c.window_tokens / secs for c in clients.values()]
            phase_floors = {}
            floor_val = round(min(rates), 3)
            goodput_val = round(sum(rates), 2)

        return {
            "arm": arm,
            "floor_tok_s": floor_val,
            "goodput_tok_s": goodput_val,
            "batches": batches,
            "mean_draft": round(draft_sum / max(1, round_cnt), 2),
            "work_total_ms": round(work_total_ms, 3),
            "select_per_batch_ms": round(select_total_ms / max(1, batches), 4),
            "work_per_batch_ms": round(work_total_ms / max(1, batches), 4),
            "gc_billed": gc_tracker.billed_count,
            "false_evictions": (
                sum(
                    1
                    for ev in (lag_rule.expired_events + lag_rule.stall_removed_events)
                    if clients[int(ev[0])].active
                )
                if lag_rule is not None
                else 0
            ),
            "total_evictions": len(lag_rule.expired_events) + len(lag_rule.stall_removed_events) if lag_rule is not None else 0,
            "adaptive_t_out_ms": round(lag_rule.effective_t_out_ms(), 1) if lag_rule is not None else T_OUT_MS,
            "switch_log": switch_log,
            "phase_floors": phase_floors,
        }
    finally:
        gc_tracker.stop()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", required=True, choices=("7b", "14b"))
    ap.add_argument("--clients", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--arms", default="all")
    ap.add_argument("--trace", default=None, choices=(None, "switch_510s"))
    ap.add_argument("--bmax", type=int, default=32)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--gmax", type=int, default=8)
    ap.add_argument("--bill-work", action="store_true")
    ap.add_argument("--isolate-gc", action="store_true")
    ap.add_argument("--adaptive-t-out", action="store_true")
    ap.add_argument("--minutes", type=float, default=90.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.trace == "switch_510s":
        arm_list = ["liftra"]
        end_ms = 510_000.0
    elif args.arms == "all":
        shift = (args.seed - s19.PILOT_SEED) % len(s20.CTRL_ARMS)
        arm_list = list(s20.CTRL_ARMS[shift:] + s20.CTRL_ARMS[:shift])
        end_ms = 150_000.0
    else:
        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
        end_ms = 150_000.0

    live_engine = None if args.dry_run else LiveOpenEngine(
        args.target, args.seed, 65 if args.trace == "switch_510s" else args.clients
    )
    results = []
    problems = []
    for arm in arm_list:
        res = run_arm(
            arm=arm, target=args.target, n_clients=args.clients, seed=args.seed,
            bmax=args.bmax, budget=args.budget, gmax=args.gmax,
            bill_work=args.bill_work, isolate_gc=args.isolate_gc,
            adaptive_t_out=args.adaptive_t_out, end_ms=end_ms, warm_ms=30_000.0,
            trace=args.trace, dry_run=args.dry_run, live_engine=live_engine,
        )
        if args.isolate_gc and res["gc_billed"] != 0:
            problems.append(f"{arm}: gc_billed={res['gc_billed']} != 0")
        results.append(res)

    (out_dir / "summary.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2) + "\n", encoding="utf-8")
    status = ("DRY RUN " if args.dry_run else "") + ("PROBLEM" if problems else "OK")
    (out_dir / "check.txt").write_text("\n".join([status, *problems]) + "\n", encoding="utf-8")
    print(f"s20_ctrl {args.target} N={args.clients} s={args.seed}: {status}")
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
