#!/usr/bin/env python3
"""Closed-loop virtual-clock benchmark for s24 (M1 clean v2 + M2 N=128 on 7B & 32B).

  head_loop.py --target 7b|14b|32b --clients 8|16|32|64|128 --seed 5201..5205
               --arms pilot|m1|m2 --out-dir DIR [--dry-run]

Fixes both Bucket (a) faults found in s23:
  1. Uses fast_head.FastHeadWorker / FastHeadCache -> 1 single heads_round_fast call per round
     even when active client rows are non-contiguous (eliminates +6 to +13 ms/round split penalty).
  2. Runs target with enable_prefix_caching=True (matching s19/s21) and exact 16-token prefix
     hidden-state reconstruction in FastHeadWorker.
  3. Supports 2-GPU 32B (tensor_parallel_size=2) and N=128 clients (M2) with PYTHONPATH exported
     so TP child worker processes import fast_head cleanly.
"""
from __future__ import annotations

import argparse
import gc
import heapq
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
EXTRA_PATHS = [
    str(KIT_DIR),
    str(REPO_ROOT / "legacy" / "src"),
    *(str(KIT_DIR.parent / name) for name in ("s22", "s21", "s19", "s18")),
]
sys.path[:0] = EXTRA_PATHS
# Ensure MultiprocExecutor child workers (2-GPU 32B) can import fast_head, capture, and open_answer
os.environ["PYTHONPATH"] = os.pathsep.join([*EXTRA_PATHS, *filter(None, [os.environ.get("PYTHONPATH")])])

import s19_common as s19  # noqa: E402
import s22_common as s22  # noqa: E402
import s24_common as s24  # noqa: E402
import ordinary_decoding as od  # noqa: E402
import placement_loop as pl  # noqa: E402


class _MockTargetAndHead:
    """Deterministic CPU stand-in for --dry-run tests (no GPU / vLLM required)."""

    def __init__(self, target_name: str, drafts_default: int = 4) -> None:
        self.target_name = target_name
        self.drafts = drafts_default
        self._open: dict[int, int] = {}
        self.head_calls = 0

    def set_drafts(self, drafts: int) -> None:
        self.drafts = drafts

    def reset_prefix_cache(self) -> bool:
        return True

    def clear_prefix_blocks(self) -> None:
        pass

    def preempted(self) -> int:
        return 0

    def unfinished(self) -> int:
        return len(self._open)

    def close(self, req_ids: list[int]) -> None:
        for r in req_ids:
            self._open.pop(r, None)

    def step_all(self, new_q_specs, check_specs):
        out = {}
        for req_id, prompt_ids, limit in new_q_specs:
            self._open[req_id] = 1
            out[req_id] = ([100 + (req_id % 50)], " a", False, None, 0)
        for req_id, context, drafts, rem_limit in check_specs:
            acc = min(len(drafts), max(0, len(drafts) - 1))
            toks = list(drafts[:acc]) + [200 + (self._open.get(req_id, 0) % 50)]
            self._open[req_id] = self._open.get(req_id, 0) + len(toks)
            done = self._open[req_id] >= min(rem_limit + len(toks), 48)
            if done:
                self._open.pop(req_id, None)
            out[req_id] = (toks, " tok" * len(toks), done, "stop" if done else None, 0)
        return out

    def draft_round_head(self, head_name: str, drafts: int, answers):
        self.head_calls += 1
        drafted = [[100 + (i + k) % 50 for k in range(drafts)] for i in range(len(answers))]
        return {
            "rows_ms": 0.05,
            "first_ms": 0.8,
            "rest_ms": 0.7 * max(0, drafts - 1),
            "call_ms": 0.05 + 0.8 + 0.7 * max(0, drafts - 1),
            "drafted": drafted,
            "finite": True,
            "prefix_hits": sum(1 for a in answers if a[4] is not None),
        }


class _LiveHeadTarget:
    """Wraps OpenTargetAdapter + fast_head.FastHeadWorker collective_rpc for EAGLE-3 closed-loop runs."""

    def __init__(self, target_name: str, head_name: str, max_clients: int) -> None:
        from edge_specsim.target_client import _hf_token
        import open_answer

        self.target_name = target_name
        self.head_name = head_name
        self.head_dir = s22.heads_dir() / head_name
        if problem := s22.head_problem(head_name, self.head_dir):
            raise RuntimeError(f"head {head_name}: {problem}")

        target_spec = s19.sc.TARGETS[target_name]
        found = s19.sc.find_weights(target_spec.models, os.environ.get("HF_HUB_CACHE"))
        if isinstance(found, list):
            raise RuntimeError("; ".join(found))
        self.target_repo, self.target_dir = found

        gpu_util = 0.73 if target_name == "32b" else 0.65
        usual = open_answer.engine_arguments

        def with_fast_heads(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {**usual(*args, **kwargs), "worker_extension_cls": "fast_head.FastHeadWorker"}

        open_answer.engine_arguments = with_fast_heads
        try:
            engine_args = open_answer.engine_arguments(
                dict(
                    model=str(self.target_dir),
                    dtype="bfloat16",
                    tensor_parallel_size=target_spec.dies,
                    gpu_memory_utilization=gpu_util,
                    max_num_seqs=max(64, max_clients + 8),
                    max_num_batched_tokens=max(16384, max_clients * 256),
                    max_model_len=2048,
                    enforce_eager=False,
                    enable_prefix_caching=True,
                    generation_config="vllm",
                )
            )
            from vllm import LLM

            self.llm = LLM(**engine_args, hf_token=_hf_token())
        finally:
            open_answer.engine_arguments = usual

        self.tokenizer = self.llm.get_tokenizer()
        self.engine = od.VllmEngine.around(self.llm, engine_args)
        self.answers = open_answer.OpenAnswers(self.llm)
        self.adapter = pl.OpenTargetAdapter(self.answers, self.engine, self.tokenizer)
        rows = max(64, max_clients) + 8
        cache_size = 2048
        reports = self.llm.collective_rpc(
            "heads_load_fast",
            args=({head_name: str(self.head_dir)}, str(self.target_dir), rows, cache_size),
        )
        self.head_report = reports[0]

    def set_drafts(self, drafts: int) -> None:
        self.adapter.set_drafts(drafts)

    def reset_prefix_cache(self) -> bool:
        return self.adapter.reset_prefix_cache()

    def clear_prefix_blocks(self) -> None:
        self.llm.collective_rpc("heads_clear_prefix_blocks")

    def preempted(self) -> int:
        return self.adapter.preempted()

    def unfinished(self) -> int:
        return self.adapter.unfinished()

    def close(self, req_ids: list[int]) -> None:
        self.adapter.close(req_ids)

    def step_all(self, new_q_specs, check_specs):
        return self.adapter.step_all(new_q_specs, check_specs)

    def draft_round_head(self, head_name: str, drafts: int, answers):
        t0 = time.perf_counter()
        mapped = [
            (self.answers.ids[rid], row, read_pos, toks, prompt_ids)
            for rid, row, read_pos, toks, prompt_ids in answers
        ]
        res = self.llm.collective_rpc("heads_round_fast", args=(head_name, drafts, mapped))[0]
        res["call_ms"] = 1000.0 * (time.perf_counter() - t0)
        return res


def head_server_loop(
    target: Any,
    head_name: str,
    drafts: int,
    profile: s19.ClientProfile,
    prompts: list[pl.ClientPrompts],
    limit: int,
    send: Callable[[int, int, list[int], str], None],
    timer: Callable[[], float],
    watch: od.CollectionLog,
    *,
    end_ms: float = s19.LOOP_END_MS,
) -> tuple[pl.DraftLoopLog, dict[str, Any]]:
    """Closed-loop virtual-clock execution for a server drafting with an EAGLE-3 head (1 call/round)."""
    log = pl.DraftLoopLog()
    n_clients = len(prompts)
    r_trip = profile.rtt_ms

    events: list[tuple[float, int, int, str]] = []
    asked = [0] * n_clients
    active: dict[int, pl.DraftAnswer] = {}
    by_req: dict[int, pl.DraftAnswer] = {}
    reading_now: dict[int, pl.DraftAnswer] = {}
    row_of: dict[int, int] = {}
    read_of: dict[int, int] = {}
    next_req_id = 0

    for client in range(n_clients):
        heapq.heappush(events, (r_trip / 2.0, 0, client, "question"))

    clock = 0.0
    round_idx = 0
    non_finite_rounds = 0
    head_call_ms_total = 0.0
    prefix_hits_total = 0
    target.set_drafts(drafts)

    while clock < end_ms:
        if not reading_now:
            if not events:
                break
            if events[0][0] > clock:
                clock = events[0][0]
                if clock >= end_ms:
                    break

        watch.step = round_idx
        arrived_questions: list[pl.DraftAnswer] = []
        arrived_answers: list[pl.DraftAnswer] = []

        while events and events[0][0] <= clock:
            ev_time, _, client, kind = heapq.heappop(events)
            if kind == "question":
                try:
                    sample_id, prompt_ids, from_reserve = prompts[client].take()
                except pl.ReserveEmpty:
                    log.problem("a client has no prompt left", round_idx)
                    continue
                ans = pl.DraftAnswer(
                    next_req_id, client, asked[client], sample_id, from_reserve,
                    prompt_ids, 0.0, ev_time - r_trip / 2.0, ev_time,
                )
                asked[client] += 1
                next_req_id += 1
                log.answers.append(ans)
                active[client] = ans
                by_req[ans.req_id] = ans
                row_of[ans.req_id] = client
                read_of[ans.req_id] = 0
                arrived_questions.append(ans)
            elif kind == "drafts":
                ans = active.get(client)
                if ans is not None:
                    arrived_answers.append(ans)

        new_q_specs = [(ans.req_id, ans.prompt_ids, limit) for ans in arrived_questions]
        check_specs = []
        drafts_sent_by_req: dict[int, list[int]] = {}
        new_q_ids = {ans.req_id for ans in arrived_questions} | set(reading_now)
        for ans in arrived_questions:
            reading_now[ans.req_id] = ans
        for ans in arrived_answers:
            d = ans.pending_drafts if ans.pending_drafts is not None else []
            ans.pending_drafts = None
            drafts_sent_by_req[ans.req_id] = d
            check_specs.append((ans.req_id, ans.context, d, limit - ans.tokens))

        # 1. Target step (verifies drafts & reads new prompts with prefix cache, capturing hidden states)
        watch.billed = True
        t_step0 = timer()
        step_results = target.step_all(new_q_specs, check_specs)
        t_step1 = timer()

        # 2. ONE single EAGLE-3 head call for ALL unfinished requests in this round (sorted by row)
        head_items: list[tuple[int, int, int, list[int], list[int] | None, pl.DraftAnswer]] = []
        for req_id, (tokens, text, finished, reason, cached) in step_results.items():
            ans = by_req[req_id]
            send(ans.client, req_id, tokens, text)
            if not finished and (ans.tokens + len(tokens) < limit) and req_id in row_of:
                if req_id in new_q_ids:
                    head_toks = list(ans.prompt_ids[1:]) + list(tokens)
                    head_items.append((row_of[req_id], req_id, 0, head_toks, list(ans.prompt_ids), ans))
                    read_of[req_id] = len(head_toks)
                else:
                    head_items.append((row_of[req_id], req_id, read_of[req_id], list(tokens), None, ans))
                    read_of[req_id] += len(tokens)

        head_ms = 0.0
        head_rows_ms = 0.0
        head_first_ms = 0.0
        head_rest_ms = 0.0
        if head_items and drafts > 0:
            head_items.sort(key=lambda x: x[0])
            call_args = [(req_id, row, read_pos, toks, pids) for row, req_id, read_pos, toks, pids, _ in head_items]
            hres = target.draft_round_head(head_name, drafts, call_args)
            head_ms = float(hres["call_ms"])
            head_rows_ms = float(hres.get("rows_ms", 0.0))
            head_first_ms = float(hres.get("first_ms", 0.0))
            head_rest_ms = float(hres.get("rest_ms", 0.0))
            prefix_hits_total += int(hres.get("prefix_hits", 0))
            head_call_ms_total += head_ms
            if not hres.get("finite", True):
                non_finite_rounds += 1
                log.problem("head_round_fast returned non-finite states", round_idx)
            for (_, _, _, _, _, ans), d_toks in zip(head_items, hres["drafted"]):
                ans.pending_drafts = list(d_toks[:drafts])
        watch.billed = False

        step_ms = 1000.0 * (t_step1 - t_step0)
        billed_round = step_ms + head_ms
        round_start = clock
        clock += billed_round

        # 3. Commit tokens & schedule next events
        total_drafts_sent = 0
        total_accepted = 0
        total_committed = 0
        for req_id, (tokens, text, finished, reason, cached) in step_results.items():
            ans = by_req[req_id]
            is_q = req_id in new_q_ids
            if is_q:
                reading_now.pop(req_id, None)
                ans.read_done = True
                ans.read_round = round_idx
            else:
                sent_d = drafts_sent_by_req.get(req_id, [])
                total_drafts_sent += len(sent_d)
                total_accepted += pl.accepted_count(sent_d, tokens)
                ans.checks += 1
            ans.tokens += len(tokens)
            ans.committed_ids.extend(tokens)
            ans.last_round = round_idx
            total_committed += len(tokens)
            for tok in tokens:
                log.token_round.append(round_idx)
                log.token_client.append(ans.client)
                log.token_answer.append(ans.number)
                log.token_id.append(tok)
            if finished or ans.tokens >= limit:
                ans.reason = reason or "limit"
                active.pop(ans.client, None)
                by_req.pop(req_id, None)
                if req_id in row_of:
                    row_of.pop(req_id, None)
                    read_of.pop(req_id, None)
                target.close([req_id])
                heapq.heappush(events, (clock + r_trip, 0, ans.client, "question"))
            else:
                heapq.heappush(events, (clock, 1, ans.client, "drafts"))

        rpc_overhead_ms = max(0.0, head_ms - (head_rows_ms + head_first_ms + head_rest_ms))
        log.rounds.append(
            pl.RoundRow(
                round=round_idx,
                clock_start_ms=round_start,
                drafted_answers=len(head_items) if drafts > 0 else 0,
                follow_ms=head_rows_ms + rpc_overhead_ms,
                draft_first_ms=head_first_ms,
                draft_rest_ms=head_rest_ms,
                draft_steps=drafts if (head_items and drafts > 0) else 0,
                draft_billed=1 if (head_items and drafts > 0) else 0,
                checked=len(check_specs),
                new_questions=len(new_q_specs),
                step_ms=step_ms,
                stream_ms=0.0,
                unbilled_ms=0.0,
                drafts=total_drafts_sent,
                accepted=total_accepted,
                committed=total_committed,
            )
        )
        round_idx += 1

    if by_req:
        target.close(list(by_req.keys()))
    extra = {
        "rounds": round_idx,
        "non_finite_rounds": non_finite_rounds,
        "head_call_ms_total": round(head_call_ms_total, 2),
        "prefix_hits_total": prefix_hits_total,
    }
    return log, extra


def write_arm_tokens(out_dir: Path, arm: str, log: pl.DraftLoopLog, n_clients: int, end_ms: float, dry_run: bool) -> dict[str, Any]:
    import csv
    import gzip

    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    round_end = [r.end_ms for r in log.rounds]
    with gzip.open(arm_dir / "tokens.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["client", "req_id", "round", "time_ms", "token"])
        for r_idx, c, ans_id, tok in zip(log.token_round, log.token_client, log.token_answer, log.token_id):
            t_ms = round_end[r_idx] if r_idx < len(round_end) else end_ms
            w.writerow([c, ans_id, r_idx, round(t_ms, 3), tok])

    with gzip.open(arm_dir / "rounds.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(pl.RoundRow._fields))
        for row in log.rounds:
            w.writerow(row)

    win_lo = 0.0 if dry_run else s19.LOOP_WINDOW_MS[0]
    win_hi = end_ms if dry_run else s19.LOOP_WINDOW_MS[1]
    per_client = {c: 0 for c in range(n_clients)}
    for r_idx, c in zip(log.token_round, log.token_client):
        t_ms = round_end[r_idx] if r_idx < len(round_end) else end_ms
        if win_lo <= t_ms <= win_hi:
            per_client[c] += 1
    win_s = (win_hi - win_lo) / 1000.0
    floor_tps = min(per_client.values()) / win_s if win_s > 0 else 0.0
    mean_tps = sum(per_client.values()) / n_clients / win_s if win_s > 0 else 0.0
    return {"floor_tok_s": round(floor_tps, 4), "mean_tok_s": round(mean_tps, 4), "problems": len(log.problems)}


def build_prompt_banks(
    pool_raw: list[tuple[str, str]],
    part_raw: list[tuple[str, str]],
    seed: int,
    n_clients: int,
    tokenizer: Any,
) -> Callable[[], list[pl.ClientPrompts]]:
    """Tokenizes prompts once and returns a fresh per-arm ClientPrompts builder."""
    def encode(items: list[tuple[str, str]]) -> list[tuple[str, list[int]]]:
        return [
            (
                sid,
                list(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                ),
            )
            for sid, prompt in items
        ]

    if n_clients <= 64:
        part_tokens = encode(part_raw)

        def make_prompts() -> list[pl.ClientPrompts]:
            banks, _ = pl.make_client_prompts(part_tokens, n_clients)
            return banks

        return make_prompts

    # N=128 (M2): take the seed's 1,728-prompt part plus 1,000 extra disjoint prompts from shuffled_pool
    sl = s19.part_slice(seed)
    extra_needed = 1000
    tail = pool_raw[sl.stop:] + pool_raw[:sl.start]
    extended_raw = list(part_raw) + tail[:extra_needed]
    assert len(extended_raw) == 2728
    ext_tokens = encode(extended_raw)
    per_client = 16  # 128 * 16 = 2048 own + 680 shared reserve = 2728 prompts (21.3/client)

    def make_prompts_128() -> list[pl.ClientPrompts]:
        reserve = pl.SharedReserve(ext_tokens[n_clients * per_client:])
        return [pl.ClientPrompts(ext_tokens[i * per_client:(i + 1) * per_client], reserve) for i in range(n_clients)]

    return make_prompts_128


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=s24.TARGETS, required=True)
    p.add_argument("--clients", type=int, choices=s24.LOADS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", choices=("pilot", "m1", "m2"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_names = {"pilot": s24.PILOT_ARMS, "m1": s24.M1_ARMS, "m2": s24.M2_ARMS}[args.arms]
    head_name = s24.HEAD_FOR_TARGET[args.target]
    profile = s19.CLIENT_PROFILES["kind"]
    end_ms = 500.0 if args.dry_run else s19.LOOP_END_MS
    limit = 48 if args.dry_run else s19.LOOP_LIMIT
    if args.dry_run:
        _clk = [0.0]

        def loop_timer() -> float:
            _clk[0] += 0.005
            return _clk[0]
    else:
        loop_timer = time.perf_counter

    try:
        if args.dry_run:
            target = _MockTargetAndHead(args.target)

            def make_prompts() -> list[pl.ClientPrompts]:
                return [
                    pl.ClientPrompts([(f"dry-{c}-{j}", [10 + (j % 30)] * 32) for j in range(500)], pl.SharedReserve([]))
                    for c in range(args.clients)
                ]
        else:
            import yaml

            cfg = yaml.safe_load((s19.REPO_ROOT / s19.sc.CONFIG).read_text(encoding="utf-8"))
            test_items, train_items = pl.load_gsm8k_splits(cfg["dataset"])
            pool_raw = s19.shuffled_pool(test_items, train_items)
            part_raw = pool_raw[s19.part_slice(args.seed)]
            pl.verify_part_sha256(args.seed, part_raw)
            target = _LiveHeadTarget(args.target, head_name, args.clients)
            make_prompts = build_prompt_banks(pool_raw, part_raw, args.seed, args.clients, target.tokenizer)

        results = {}
        problems = []
        watch = od.CollectionLog()
        noop_send = lambda c, r, toks, txt: None

        for arm in arm_names:
            if target.unfinished() != 0:
                raise RuntimeError(f"target has {target.unfinished()} open answers before arm {arm}")
            if not target.reset_prefix_cache():
                raise RuntimeError(f"reset_prefix_cache returned False before arm {arm}")
            target.clear_prefix_blocks()
            gc.collect()
            prompts = make_prompts()

            if arm == "none":
                log, extra = head_server_loop(
                    target, head_name, 0, profile, prompts, limit, noop_send, loop_timer, watch, end_ms=end_ms
                )
            elif arm.startswith("head"):
                g = int(arm[4:])
                log, extra = head_server_loop(
                    target, head_name, g, profile, prompts, limit, noop_send, loop_timer, watch, end_ms=end_ms
                )
            elif arm.startswith("clients"):
                g = int(arm[7:])
                if args.dry_run:
                    class _MockClientDraft:
                        def preempted(self): return 0
                        def unfinished(self): return 0
                        def close(self, keys): pass
                        def draft_round(self, items, drafts, timer):
                            return {k: [100 + m for m in range(drafts)] for k, _ in items}, 0.1, 0.2, 0.2, drafts
                    mock_draft = _MockClientDraft()
                    log = pl.drafted_loop(
                        target, mock_draft, "clients", g, profile, prompts, limit,
                        noop_send, loop_timer, watch, end_ms=end_ms,
                    )
                    if log.open_ids:
                        target.close(log.open_ids)
                        mock_draft.close(log.open_ids)
                    extra = {"rounds": len(log.rounds), "placement": "clients"}
                else:
                    if not hasattr(target, "_client_draft_adapter"):
                        from edge_specsim.target_client import _hf_token
                        import open_answer
                        from vllm import LLM
                        dfound = s19.sc.find_weights((s19.sc.DRAFT_MODEL,), os.environ.get("HF_HUB_CACHE"))
                        if isinstance(dfound, list):
                            raise RuntimeError("; ".join(dfound))
                        draft_util = 0.14 if args.target == "32b" else 0.15
                        d_args = open_answer.engine_arguments(dict(
                            model=str(dfound[1]), dtype="bfloat16", tensor_parallel_size=1,
                            gpu_memory_utilization=draft_util, max_num_seqs=max(64, args.clients + 8),
                            max_num_batched_tokens=max(16384, args.clients * 256),
                            max_model_len=2048, enable_prefix_caching=False,
                            generation_config="vllm",
                        ), compare=False)
                        d_args["worker_extension_cls"] = "fast_head.FastHeadWorker"
                        target._client_draft_llm = LLM(**d_args, hf_token=_hf_token())
                        target._client_draft_adapter = pl.OpenDraftAdapter(open_answer.OpenAnswers(target._client_draft_llm))
                    log = pl.drafted_loop(
                        target, target._client_draft_adapter, "clients", g, profile, prompts, limit,
                        noop_send, time.perf_counter, watch, end_ms=end_ms,
                    )
                    if log.open_ids:
                        target.close(log.open_ids)
                        target._client_draft_adapter.close(log.open_ids)
                    extra = {"rounds": len(log.rounds), "placement": "clients"}
            else:
                raise ValueError(f"unknown arm {arm}")

            if target.unfinished() != 0:
                raise RuntimeError(f"target has {target.unfinished()} open answers left after arm {arm}")

            summary = write_arm_tokens(args.out_dir, arm, log, args.clients, end_ms, args.dry_run)
            summary.update(extra)
            summary["preempted"] = target.preempted()
            results[arm] = summary
            if log.problems:
                problems.extend(f"{arm}: {m} (x{cnt})" for m, cnt in list(log.problems.items())[:5])

        meta = {
            "target": args.target,
            "head": head_name,
            "clients": args.clients,
            "seed": args.seed,
            "arms": results,
            "dry_run": args.dry_run,
        }
        (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        status_line = "OK\n" if not problems else "PROBLEM\n" + "\n".join(problems) + "\n"
        (args.out_dir / "check.txt").write_text(status_line, encoding="utf-8")
        return 0 if not problems else 3
    except Exception:
        (args.out_dir / "check.txt").write_text("PROBLEM\n" + traceback.format_exc(), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
