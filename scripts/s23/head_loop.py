#!/usr/bin/env python3
"""Closed-loop virtual-clock benchmark with an EAGLE-3 draft head on the server (s23 / Direction B M1).

  head_loop.py --target 7b|14b --clients 8|16|32|64 --seed 5201 --arms pilot|all --out-dir DIR [--dry-run]

Runs ordinary decoding (`none`), emulated fast-client 1.5B drafting (`clients8`, `clients12`),
and real server-side EAGLE-3 head drafting (`head2`..`head6`) inside the SAME vLLM 0.9.1 target
engine (with `capture.HeadWorker` from scripts/s22) so all three placements share the exact same
target process, check timings, prompts, and 150 s virtual clock.

Writes per-arm CSVs in the exact format of scripts/s19/placement_loop.py so existing scorers
(scripts/appendix_c_tables.py, scripts/score_placements.py) read them unchanged.
"""
from __future__ import annotations

import argparse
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
sys.path[:0] = [
    str(KIT_DIR),
    str(REPO_ROOT / "legacy" / "src"),
    *(str(KIT_DIR.parent / name) for name in ("s22", "s21", "s19", "s18")),
]
import s19_common as s19  # noqa: E402
import s22_common as s22  # noqa: E402
import s23_common as s23  # noqa: E402
import ordinary_decoding as od  # noqa: E402
import placement_loop as pl  # noqa: E402


class _MockTargetAndHead:
    """Deterministic CPU stand-in for --dry-run tests (no GPU / vLLM required)."""

    def __init__(self, target_name: str, drafts_default: int = 4) -> None:
        self.target_name = target_name
        self.drafts = drafts_default
        self._open: dict[int, int] = {}
        self._rng = random.Random(12345)

    def set_drafts(self, drafts: int) -> None:
        self.drafts = drafts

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
            # Accept ~75% of drafts deterministically
            acc = min(len(drafts), max(0, len(drafts) - 1))
            toks = list(drafts[:acc]) + [200 + (self._open.get(req_id, 0) % 50)]
            self._open[req_id] = self._open.get(req_id, 0) + len(toks)
            done = self._open[req_id] >= min(rem_limit + len(toks), 48)
            if done:
                self._open.pop(req_id, None)
            out[req_id] = (toks, " tok" * len(toks), done, "stop" if done else None, 0)
        return out

    def draft_round_head(self, head_name: str, drafts: int, answers, question=None):
        rows = [row for _, row, _, _ in answers]
        if rows and rows != list(range(rows[0], rows[0] + len(rows))):
            raise ValueError(f"non-contiguous rows passed to HeadCache.first_pass: {rows}")
        drafted = [[100 + (i + k) % 50 for k in range(drafts)] for i in range(len(answers))]
        q_drafted = [100 + k for k in range(drafts)] if question is not None else None
        return {
            "rows_ms": 0.05,
            "question_ms": 0.4 if question is not None else 0.0,
            "first_ms": 0.8,
            "rest_ms": 0.7 * max(0, drafts - 1),
            "call_ms": 0.05 + (0.4 if question is not None else 0.0) + 0.8 + 0.7 * max(0, drafts - 1),
            "drafted": drafted,
            "q_drafted": q_drafted,
            "finite": True,
        }


class _LiveHeadTarget:
    """Wraps OpenTargetAdapter + capture.HeadWorker collective_rpc for EAGLE-3 closed-loop runs."""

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

        usual = open_answer.engine_arguments

        def with_heads(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {**usual(*args, **kwargs), "worker_extension_cls": "capture.HeadWorker"}

        open_answer.engine_arguments = with_heads
        try:
            engine_args = open_answer.engine_arguments(
                dict(
                    model=str(self.target_dir),
                    dtype="bfloat16",
                    tensor_parallel_size=target_spec.dies,
                    gpu_memory_utilization=0.65,
                    max_num_seqs=max(64, max_clients + 8),
                    max_num_batched_tokens=16384,
                    max_model_len=2048,
                    enforce_eager=False,
                    enable_prefix_caching=False,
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
            "heads_load",
            args=({head_name: str(self.head_dir)}, str(self.target_dir), rows, cache_size),
        )
        self.head_report = reports[0]

    def set_drafts(self, drafts: int) -> None:
        self.adapter.set_drafts(drafts)

    def preempted(self) -> int:
        return self.adapter.preempted()

    def unfinished(self) -> int:
        return self.adapter.unfinished()

    def close(self, req_ids: list[int]) -> None:
        self.adapter.close(req_ids)

    def step_all(self, new_q_specs, check_specs):
        return self.adapter.step_all(new_q_specs, check_specs)

    def draft_round_head(self, head_name: str, drafts: int, answers, question=None):
        t0 = time.perf_counter()
        # Map internal int req_id -> vLLM request_id string
        mapped_answers = [(self.answers.ids[rid], row, read, toks) for rid, row, read, toks in answers]
        mapped_q = (self.answers.ids[question[0]], question[1], question[2], question[3]) if question else None
        res = self.llm.collective_rpc("heads_round", args=(head_name, drafts, mapped_answers, mapped_q))[0]
        call_ms = 1000.0 * (time.perf_counter() - t0)
        res["call_ms"] = call_ms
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
    """Closed-loop virtual-clock execution for a server drafting with an EAGLE-3 head."""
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
                ans = pl.DraftAnswer(next_req_id, client, asked[client], sample_id, from_reserve,
                                     prompt_ids, 0.0, ev_time - r_trip / 2.0, ev_time)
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

        # 1. Target step (verifies drafts & reads new prompts, capturing hidden states)
        watch.billed = True
        t_step0 = timer()
        step_results = target.step_all(new_q_specs, check_specs)
        t_step1 = timer()

        # 2. Immediately run EAGLE-3 head on captured hidden states for every unfinished request!
        # HeadCache.first_pass requires contiguous row indices; sort by row (= client id) and
        # group into contiguous runs (1 single run whenever all clients are active).
        head_items: list[tuple[int, int, int, list[int], pl.DraftAnswer]] = []
        for req_id, (tokens, text, finished, reason, cached) in step_results.items():
            ans = by_req[req_id]
            send(ans.client, req_id, tokens, text)
            if not finished and (ans.tokens + len(tokens) < limit) and req_id in row_of:
                if req_id in new_q_ids:
                    # Head ingests prompt[1:] + [first_token] from position 0
                    head_toks = list(ans.prompt_ids[1:]) + list(tokens)
                    head_items.append((row_of[req_id], req_id, 0, head_toks, ans))
                    read_of[req_id] = len(head_toks)
                else:
                    head_items.append((row_of[req_id], req_id, read_of[req_id], list(tokens), ans))
                    read_of[req_id] += len(tokens)

        head_ms = 0.0
        head_rows_ms = 0.0
        head_first_ms = 0.0
        head_rest_ms = 0.0
        if head_items and drafts > 0:
            head_items.sort(key=lambda x: x[0])
            runs: list[list[tuple[int, int, int, list[int], pl.DraftAnswer]]] = []
            for item in head_items:
                if not runs or item[0] != runs[-1][-1][0] + 1:
                    runs.append([item])
                else:
                    runs[-1].append(item)
            for run in runs:
                run_args = [(req_id, row, read_pos, toks) for row, req_id, read_pos, toks, _ in run]
                hres = target.draft_round_head(head_name, drafts, run_args, question=None)
                head_ms += float(hres["call_ms"])
                head_rows_ms += float(hres.get("rows_ms", 0.0)) + float(hres.get("question_ms", 0.0))
                head_first_ms += float(hres.get("first_ms", 0.0))
                head_rest_ms += float(hres.get("rest_ms", 0.0))
                if not hres.get("finite", True):
                    non_finite_rounds += 1
                    log.problem("head_round returned non-finite states", round_idx)
                for (_, _, _, _, ans), d_toks in zip(run, hres["drafted"]):
                    ans.pending_drafts = list(d_toks[:drafts])
            head_call_ms_total += head_ms
        t_end = timer()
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

    # Close remaining open requests
    if by_req:
        target.close(list(by_req.keys()))
    extra = {
        "rounds": round_idx,
        "non_finite_rounds": non_finite_rounds,
        "head_call_ms_total": round(head_call_ms_total, 2),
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

    # Count per-client received tokens in steady-state measurement window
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=s23.TARGETS, required=True)
    p.add_argument("--clients", type=int, choices=s23.LOADS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", choices=("pilot", "all"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_names = s23.PILOT_ARMS if args.arms == "pilot" else s23.ALL_ARMS
    head_name = s23.HEAD_FOR_TARGET[args.target]
    profile = s19.CLIENT_PROFILES["kind"]
    end_ms = 500.0 if args.dry_run else s19.LOOP_END_MS
    limit = 48 if args.dry_run else s19.LOOP_LIMIT
    if args.dry_run:
        _clk = [0.0]

        def loop_timer() -> float:
            _clk[0] += 0.005  # 5 ms per call in deterministic dry-run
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
            part_raw = s19.pool_part(test_items, train_items, args.seed)
            pl.verify_part_sha256(args.seed, part_raw)
            target = _LiveHeadTarget(args.target, head_name, args.clients)
            part_tokens = [
                (
                    sid,
                    list(
                        target.tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=True,
                            add_generation_prompt=True,
                        )
                    ),
                )
                for sid, prompt in part_raw
            ]

            def make_prompts() -> list[pl.ClientPrompts]:
                banks, _ = pl.make_client_prompts(part_tokens, args.clients)
                return banks

        results = {}
        problems = []
        watch = od.CollectionLog()
        noop_send = lambda c, r, toks, txt: None

        for arm in arm_names:
            if target.unfinished() != 0:
                raise RuntimeError(f"target has {target.unfinished()} open answers before arm {arm}")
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
                # Run emulated fast-client 1.5B drafting on the exact same target engine
                if args.dry_run:
                    # Deterministic dry-run client adapter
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
                    # Load 1.5B client drafter once on demand (reused across clients8 & clients12)
                    if not hasattr(target, "_client_draft_adapter"):
                        from edge_specsim.target_client import _hf_token
                        import open_answer
                        from vllm import LLM
                        dfound = s19.sc.find_weights((s19.sc.DRAFT_MODEL,), os.environ.get("HF_HUB_CACHE"))
                        if isinstance(dfound, list):
                            raise RuntimeError("; ".join(dfound))
                        d_args = open_answer.engine_arguments(dict(
                            model=str(dfound[1]), dtype="bfloat16", tensor_parallel_size=1,
                            gpu_memory_utilization=0.15, max_num_seqs=max(64, args.clients + 8),
                            max_model_len=2048, enable_prefix_caching=False,
                            generation_config="vllm",
                        ), compare=False)
                        # Reuse capture.HeadWorker (a subclass of OpenWorker already registered on Worker)
                        # so vLLM 0.9.1 init_worker does not reject OpenWorker's duplicate method names.
                        d_args["worker_extension_cls"] = "capture.HeadWorker"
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
