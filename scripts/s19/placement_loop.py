"""Closed loop of the three placements of the draft model: none, server, and clients.

  placement_loop.py --target 7b|14b|32b --clients 8|16|32|64 --seed 5200..5205
                    --client kind|ordinary --check open|today|a --out-dir DIR
                    [--minutes 70] [--arms all|pair] [--accepted-check FILE] [--target-process same|own] [--dry-run]

--target-process own: the target runs in one worker process, in all arms. Scheduler and draft model stay in the main program.

All arms of a run share the same 1,728-prompt part of GSM8K (test + train, shuffled once with seed 5200) and the same
virtual clock rules. Before each arm, no answer is open in either engine, the target prefix cache is emptied through the
scheduler (whose boolean return value is checked), and garbage collection is collected and frozen.

DIR must exist and be empty. Each arm writes into DIR/<arm>/; DIR/meta.json and DIR/check.txt summarize the run.
Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if the run did not start.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from array import array
from collections import Counter
from pathlib import Path
from typing import Any, Callable, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_timing as ch  # noqa: E402
import correct_tokens as ct  # noqa: E402
import s19_common as s19  # noqa: E402

import ordinary_decoding as od  # noqa: E402
import step_timing as st  # noqa: E402

sc = s19.sc


# ---- dynamic prompt pool and shared reserve ----

class ReserveEmpty(Exception):
    """A client asked for a prompt when its own list and the shared reserve were both used up."""


class SharedReserve:
    """Common reserve of prompts shared by all clients at 64 clients (empty at smaller loads)."""

    def __init__(self, items: list[tuple[str, list[int]]]) -> None:
        self.items = list(items)
        self.cursor = 0
        self.exhausted = False

    def take(self) -> tuple[str, list[int]]:
        if self.cursor >= len(self.items):
            self.exhausted = True
            raise ReserveEmpty("a client has no prompt left")
        item = self.items[self.cursor]
        self.cursor += 1
        return item


class ClientPrompts:
    """Prompt dispenser for one client: hands out its own K prompts first, then takes from the shared reserve.

    Implements __len__ and __getitem__ so ordinary_decoding.closed_loop (which indexes bank[number % len(bank)]) never
    wraps around to repeat cached prompts.
    """

    def __init__(self, own: list[tuple[str, list[int]]], reserve: SharedReserve) -> None:
        self.own = list(own)
        self.reserve = reserve
        self.given: list[tuple[str, list[int], bool]] = []  # sample_id, token_ids, from_reserve

    def __len__(self) -> int:
        return 10**9  # prevents modulo wrap in ordinary_decoding.closed_loop

    def __getitem__(self, index: int) -> tuple[str, list[int]]:
        if index < len(self.given):
            sid, toks, _ = self.given[index]
            return sid, toks
        if index != len(self.given):
            raise IndexError(f"prompts must be asked in order: got {index}, expected {len(self.given)}")
        if index < len(self.own):
            sid, toks = self.own[index]
            self.given.append((sid, toks, False))
            return sid, toks
        sid, toks = self.reserve.take()
        self.given.append((sid, toks, True))
        return sid, toks

    def take(self) -> tuple[str, list[int], bool]:
        idx = len(self.given)
        sid, toks = self[idx]
        return sid, toks, self.given[idx][2]


def make_client_prompts(part: list[tuple[str, list[int]]], clients: int) -> tuple[list[ClientPrompts], SharedReserve]:
    """Splits a 1,728-prompt part into per-client banks and (at 64 clients) the 320-prompt shared reserve."""
    if len(part) != s19.PART_SIZE:
        raise ValueError(f"prompt part has {len(part)} prompts, {s19.PART_SIZE} expected")
    per_client = s19.PROMPTS_PER_CLIENT[clients]
    reserve_start = clients * per_client
    reserve_items = part[reserve_start:] if clients == 64 else []
    if clients == 64 and len(reserve_items) != s19.RESERVE_AT_64:
        raise ValueError(f"reserve at 64 clients has {len(reserve_items)} prompts, {s19.RESERVE_AT_64} expected")
    reserve = SharedReserve(reserve_items)
    banks = [ClientPrompts(part[i * per_client:(i + 1) * per_client], reserve) for i in range(clients)]
    return banks, reserve


def load_gsm8k_splits(dataset_cfg: dict) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Loads GSM8K test and train splits in file order (unshuffled) from the offline cache."""
    from edge_specsim.dataset import _load_hf_dataset

    def read_split(split: str) -> list[tuple[str, str]]:
        ds = _load_hf_dataset(dataset_cfg, "openai/gsm8k", "main", split=split, streaming=False)
        out = []
        for idx, row in enumerate(ds):
            question = str(row["question"]).strip()
            prompt = (
                "Solve the following grade-school mathematics problem. "
                "Show the reasoning clearly, then give the final answer.\n\n"
                f"Question: {question}\n\nAnswer:"
            )
            out.append((f"gsm8k-{split}-{idx}", prompt))
        return out

    return read_split("test"), read_split("train")


def verify_part_sha256(seed: int, part: list[tuple[str, str]]) -> str:
    """Asserts that the prompt part matches the committed sha256 in s19_common.py."""
    found = sc.kc.prompt_catalog_sha256([text for _, text in part])
    pseed = s19.part_seed(seed)
    expected = s19.POOL_PART_SHA256[pseed]
    if found != expected:
        raise ValueError(f"prompt part for seed {seed} (part {pseed}) has sha256 {found}, expected {expected}")
    return found


# ---- engine adapters ----

class OpenTargetAdapter:
    """Target check adapter backed by open_answer.OpenAnswers."""

    def __init__(self, answers: Any, engine: Any, tokenizer: Any) -> None:
        self.answers = answers
        self.engine = engine
        self.tokenizer = tokenizer
        self.scheduler = answers.scheduler
        self.end_token_ids = engine.end_token_ids

    def set_drafts(self, drafts: int) -> None:
        pass

    def reset_prefix_cache(self) -> bool:
        return bool(self.scheduler.reset_prefix_cache())  # v1/core/sched/scheduler.py:936

    def preempted(self) -> int:
        return int(self.answers.preempted)

    def unfinished(self) -> int:
        return int(self.scheduler.get_num_unfinished_requests()) + len(self.answers.open)

    def step_all(self, new_questions: list[tuple[int, list[int], int]],
                 checks: list[tuple[int, list[int], list[int], int]]) -> dict[int, tuple[list[int], str, bool, str | None, int]]:
        for req_key, prompt_ids, limit in new_questions:
            self.answers.ask(req_key, prompt_ids, limit, text=True)
        draft_map = {req_key: drafts for req_key, _, drafts, _ in checks}
        raw = self.answers.step(draft_map)
        out: dict[int, tuple[list[int], str, bool, str | None, int]] = {}
        requests = self.scheduler.requests
        ids = self.answers.ids
        for req_key, (tokens, finished, reason) in raw.items():
            req_id = ids.get(req_key)
            cached = int(requests[req_id].num_cached_tokens) if req_id and req_id in requests else 0
            out[req_key] = (list(tokens), self.answers.texts.get(req_key, ""), bool(finished), reason, max(0, cached))
        return out

    def close(self, req_keys: list[int]) -> None:
        for req_key in list(req_keys):
            if req_key in self.answers.ids:
                self.answers.close(req_key)


class TodayTargetAdapter:
    """Target check adapter backed by today's VLLMCandidateVerifier (scores off = today, scores on = repair A)."""

    def __init__(self, bench: Any, batched: bool) -> None:
        self.bench = bench
        self.verifier = bench.verifier
        self.engine = bench.engine
        self.tokenizer = bench.tokenizer
        self.scheduler = self.engine._scheduler
        self.end_token_ids = self.engine.end_token_ids
        self.batched = batched
        self._scores = bench.scores
        self._preemptions = 0
        self._sent_texts: dict[int, str] = {}
        self._histories: dict[int, list[int]] = {}
        self._install_preemption_counter()

    def _install_preemption_counter(self) -> None:
        if hasattr(self.scheduler, "preempted"):
            return
        from vllm.v1.request import RequestStatus

        orig = self.scheduler.schedule

        def counted_schedule() -> Any:
            before = list(self.scheduler.running)
            out = orig()
            for req in before:
                if req.status == RequestStatus.PREEMPTED:
                    self._preemptions += 1
            return out

        self.scheduler.schedule = counted_schedule

    def set_drafts(self, drafts: int) -> None:
        self.bench.set_tail(drafts + 1)

    def reset_prefix_cache(self) -> bool:
        return bool(self.scheduler.reset_prefix_cache())  # v1/core/sched/scheduler.py:936

    def preempted(self) -> int:
        if hasattr(self.scheduler, "preempted"):
            return int(self.scheduler.preempted)
        return self._preemptions

    def unfinished(self) -> int:
        return int(self.scheduler.get_num_unfinished_requests())

    def step_all(self, new_questions: list[tuple[int, list[int], int]],
                 checks: list[tuple[int, list[int], list[int], int]]) -> dict[int, tuple[list[int], str, bool, str | None, int]]:
        from edge_specsim.models import DraftProposal

        items: list[tuple[int, list[int], list[int], int, bool]] = []
        for req_key, prompt_ids, limit in new_questions:
            items.append((req_key, prompt_ids, [], limit, True))
        for req_key, context_ids, drafts, remaining in checks:
            items.append((req_key, context_ids, list(drafts), remaining, False))
        if not items:
            return {}

        verify_reqs = [
            (context_ids, DraftProposal(client_id=int(req_key), token_ids=drafts, draft_logprobs=[], text="",
                                        latency_ms=0.0, worker_id=0, distribution_payload="delta_proposal"), remaining)
            for req_key, context_ids, drafts, remaining, _ in items
        ]

        # Record num_cached_tokens from llm.generate outputs to detect cross-arm prefix cache leaks
        cached_seen: list[int] = []
        orig_generate = self.verifier.llm.generate

        def recording_generate(*args: Any, **kwargs: Any) -> Any:
            outputs = orig_generate(*args, **kwargs)
            cached_seen.extend(max(0, int(getattr(o, "num_cached_tokens", 0) or 0)) for o in outputs)
            return outputs

        if self.batched:
            self._scores.on()
        else:
            self._scores.off()
        self.verifier.llm.generate = recording_generate
        try:
            results = self.verifier.verify_batch_sync(verify_reqs)
        finally:
            self.verifier.llm.generate = orig_generate
            if self.batched:
                self._scores.off()

        out: dict[int, tuple[list[int], str, bool, str | None, int]] = {}
        for idx, ((req_key, _, _, remaining, _), res) in enumerate(zip(items, results, strict=True)):
            tokens = list(res.committed_token_ids)
            hit_eos = bool(res.reached_eos)
            for pos, tok in enumerate(tokens):
                if tok in self.end_token_ids:
                    tokens = tokens[:pos + 1]
                    hit_eos = True
                    break
            hist = self._histories.setdefault(req_key, [])
            hist.extend(tokens)
            prev_text = self._sent_texts.get(req_key, "")
            full_text = od.sent_text(self.tokenizer, hist)
            delta = full_text[len(prev_text):] if full_text.startswith(prev_text) else res.committed_text
            self._sent_texts[req_key] = full_text
            hit_limit = len(tokens) >= remaining
            finished = bool(hit_eos or hit_limit)
            reason = ("stop" if hit_eos else "length") if finished else None
            if finished:
                self._histories.pop(req_key, None)
                self._sent_texts.pop(req_key, None)
            cached = cached_seen[idx] if idx < len(cached_seen) else 0
            out[req_key] = (tokens, delta, finished, reason, cached)
        return out

    def close(self, req_keys: list[int]) -> None:
        for req_key in req_keys:
            self._histories.pop(req_key, None)
            self._sent_texts.pop(req_key, None)


class PlainTargetAdapter:
    """Minimal target adapter for an untouched plain vLLM engine (used by K3 own_process --only-none, including 32B)."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.scheduler = engine._scheduler
        self.end_token_ids = engine.end_token_ids
        self._preemptions = 0
        self._install_preemption_counter()

    def _install_preemption_counter(self) -> None:
        if hasattr(self.scheduler, "preempted"):
            return
        from vllm.v1.request import RequestStatus

        orig = self.scheduler.schedule

        def counted_schedule() -> Any:
            before = list(self.scheduler.running)
            out = orig()
            for req in before:
                if req.status == RequestStatus.PREEMPTED:
                    self._preemptions += 1
            return out

        self.scheduler.schedule = counted_schedule

    def reset_prefix_cache(self) -> bool:
        return bool(self.scheduler.reset_prefix_cache())  # v1/core/sched/scheduler.py:936

    def preempted(self) -> int:
        if hasattr(self.scheduler, "preempted"):
            return int(self.scheduler.preempted)
        return self._preemptions

    def unfinished(self) -> int:
        return int(self.scheduler.get_num_unfinished_requests())


def _step_draft_round(answers: Any, keys: list[int], drafts: int,
                      timer: Callable[[], float]) -> tuple[dict[int, list[int]], float, float, int]:
    """Runs prefill (possibly across chunked-prefill engine steps) + remaining decode steps for one draft round.

    All prefill-chunk steps are billed into draft_first_ms (t1 -> t2). Keys that already reached `drafts` tokens are not
    released in subsequent steps so multi-chunk prefill never overshoots `drafts`. Returns
    (drafts_by_key, draft_first_ms, draft_rest_ms, draft_steps) where draft_steps = 1 + decode_steps_after_prefill
    when every key emitted `drafts` tokens.
    """
    found: dict[int, list[int]] = {key: [] for key in keys}
    t1 = timer()
    while not all(len(found[k]) >= 1 for k in keys):
        need = {k: () for k in keys if len(found[k]) < drafts}
        if not need:
            break
        step_out = answers.step(need)
        for key, (toks, _, _) in step_out.items():
            if key in found:
                found[key].extend(toks)
    t2 = timer()

    decode_steps = 0
    while any(len(found[k]) < drafts for k in keys):
        need = {k: () for k in keys if len(found[k]) < drafts}
        step_out = answers.step(need)
        decode_steps += 1
        for key, (toks, _, _) in step_out.items():
            if key in found:
                found[key].extend(toks)
    t3 = timer()

    draft_steps = (1 + decode_steps) if all(len(found[k]) >= drafts for k in keys) else min(len(found[k]) for k in keys)
    return {k: found[k][:drafts] for k in keys}, 1000.0 * (t2 - t1), 1000.0 * (t3 - t2), draft_steps


class OpenDraftAdapter:
    """Draft model adapter that keeps open answers between rounds (K4: open_answers)."""

    def __init__(self, answers: Any, limit: int = s19.LOOP_LIMIT + 128) -> None:
        self.answers = answers
        self.scheduler = answers.scheduler
        self.limit = limit

    def preempted(self) -> int:
        return int(self.answers.preempted)

    def unfinished(self) -> int:
        return int(self.scheduler.get_num_unfinished_requests()) + len(self.answers.open)

    def draft_round(self, items: list[tuple[int, list[int]]], drafts: int,
                    timer: Callable[[], float]) -> tuple[dict[int, list[int]], float, float, float, int]:
        if not items or drafts <= 0:
            return {key: [] for key, _ in items}, 0.0, 0.0, 0.0, 0
        keys = [key for key, _ in items]

        t0 = timer()
        for key, context in items:
            if key in self.answers.ids:
                self.answers.follow(key, context)
            else:
                self.answers.ask(key, context, self.limit, ignore_eos=True, text=False)
        follow_ms = 1000.0 * (timer() - t0)

        out, first_ms, rest_ms, draft_steps = _step_draft_round(self.answers, keys, drafts, timer)
        return out, follow_ms, first_ms, rest_ms, draft_steps

    def close(self, req_keys: list[int]) -> None:
        for req_key in list(req_keys):
            if req_key in self.answers.ids:
                self.answers.close(req_key)


class NewRequestsDraftAdapter:
    """Draft model adapter that opens fresh requests in each round (K4: new_requests)."""

    def __init__(self, answers: Any) -> None:
        self.answers = answers
        self.scheduler = answers.scheduler

    def preempted(self) -> int:
        return int(self.answers.preempted)

    def unfinished(self) -> int:
        return int(self.scheduler.get_num_unfinished_requests()) + len(self.answers.open)

    def draft_round(self, items: list[tuple[int, list[int]]], drafts: int,
                    timer: Callable[[], float]) -> tuple[dict[int, list[int]], float, float, float, int]:
        if not items or drafts <= 0:
            return {key: [] for key, _ in items}, 0.0, 0.0, 0.0, 0
        keys = [key for key, _ in items]

        t0 = timer()
        for key, context in items:
            self.answers.ask(key, context, drafts + 32, ignore_eos=True, text=False)
        follow_ms = 1000.0 * (timer() - t0)

        try:
            out, first_ms, rest_ms, draft_steps = _step_draft_round(self.answers, keys, drafts, timer)
        finally:
            for key in keys:
                if key in self.answers.ids:
                    self.answers.close(key)

        return out, follow_ms, first_ms, rest_ms, draft_steps

    def close(self, req_keys: list[int]) -> None:
        for req_key in list(req_keys):
            if req_key in self.answers.ids:
                self.answers.close(req_key)


# ---- closed loop for drafted arms ----

class RoundRow(NamedTuple):
    round: int
    clock_start_ms: float
    drafted_answers: int
    follow_ms: float
    draft_first_ms: float
    draft_rest_ms: float
    draft_steps: int
    draft_billed: int
    checked: int
    new_questions: int
    step_ms: float
    stream_ms: float
    unbilled_ms: float
    drafts: int
    accepted: int
    committed: int

    @property
    def end_ms(self) -> float:
        draft_ms = (self.follow_ms + self.draft_first_ms + self.draft_rest_ms) if self.draft_billed else 0.0
        return self.clock_start_ms + draft_ms + self.step_ms + self.stream_ms


class DraftAnswer:
    __slots__ = (
        "req_id", "client", "number", "sample_id", "reserve", "prompt_ids", "prompt_tokens",
        "device_read_ms", "sent_ms", "arrival_ms", "read_round", "first_draft_fits", "last_round",
        "tokens", "checks", "reason", "pieces", "committed_ids", "last_token",
        "initial_drafts", "pending_drafts", "read_done", "cached_prompt_tokens",
    )

    def __init__(self, req_id: int, client: int, number: int, sample_id: str, reserve: bool,
                 prompt_ids: list[int], device_read_ms: float, sent_ms: float, arrival_ms: float) -> None:
        self.req_id = req_id
        self.client = client
        self.number = number
        self.sample_id = sample_id
        self.reserve = int(reserve)
        self.prompt_ids = prompt_ids
        self.prompt_tokens = len(prompt_ids)
        self.device_read_ms = device_read_ms
        self.sent_ms = sent_ms
        self.arrival_ms = arrival_ms
        self.read_round = -1
        self.first_draft_fits = -1
        self.last_round = -1
        self.tokens = 0
        self.checks = 0
        self.reason = "open"
        self.pieces: list[str] = []
        self.committed_ids: list[int] = []
        self.last_token = -1
        self.initial_drafts: list[int] | None = None
        self.pending_drafts: list[int] | None = None
        self.read_done = False
        self.cached_prompt_tokens = 0

    @property
    def context(self) -> list[int]:
        return self.prompt_ids + self.committed_ids


class DraftLoopLog:
    def __init__(self) -> None:
        self.rounds: list[RoundRow] = []
        self.token_round, self.token_client, self.token_answer, self.token_id = (array("q") for _ in range(4))
        self.answers: list[DraftAnswer] = []
        self.open_ids: list[int] = []
        self.events: Counter = Counter()
        self.problems: Counter = Counter()
        self.first_seen: dict[str, int] = {}
        self.wall_ms = 0.0
        self.check_committed = 0
        self.checks_total = 0
        self.draft_calls_per_check: list[int] = []

    def problem(self, text: str, round_idx: int) -> None:
        self.problems[text] += 1
        self.first_seen.setdefault(text, round_idx)

    @property
    def billed_ms(self) -> float:
        return sum(
            ((r.follow_ms + r.draft_first_ms + r.draft_rest_ms) if r.draft_billed else 0.0) + r.step_ms + r.stream_ms
            for r in self.rounds
        )

    @property
    def unbilled_ms_total(self) -> float:
        return sum(r.unbilled_ms for r in self.rounds)

    @property
    def unbilled_share(self) -> float:
        total = self.billed_ms + self.unbilled_ms_total
        return self.unbilled_ms_total / total if total else 0.0


def accepted_count(drafts: list[int], committed: list[int]) -> int:
    """Number of leading drafted tokens accepted in committed."""
    acc = 0
    for d, c in zip(drafts, committed):
        if d != c:
            break
        acc += 1
    return acc


def drafted_loop(
    target: Any,
    draft_adapter: Any,
    placement: str,
    drafts: int,
    profile: s19.ClientProfile,
    prompts: list[ClientPrompts],
    limit: int,
    send: Callable[[int, int, list[int], str], None],
    timer: Callable[[], float],
    watch: od.CollectionLog,
    *,
    end_ms: float = s19.LOOP_END_MS,
    today_protocol: bool = False,
    read_ms_fn: Callable[[int, float], float] = s19.device_read_ms,
) -> DraftLoopLog:
    """Runs one drafted arm (server or clients) until the virtual clock reaches end_ms.

    placement: 'server' or 'clients'.
    today_protocol: when True (stage s19_today), there is no separate reading step; the first check of an answer arrives
    at sent + read + fix + 1000 g / v + R / 2 with prompt and g drafts together.
    """
    if placement not in ("server", "clients"):
        raise ValueError(f"unknown placement {placement!r}")
    if today_protocol and placement != "clients":
        raise ValueError("today_protocol applies only to clients placement")

    log = DraftLoopLog()
    n_clients = len(prompts)
    r_trip = profile.rtt_ms
    think_ms = s19.client_draft_ms(drafts, profile.speed, profile.fix_ms)
    draft_billed = 1 if placement == "server" else 0

    # Events: (time_ms, kind_order, client_id, kind) where kind_order puts "question" before "drafts" at equal time
    events: list[tuple[float, int, int, str]] = []
    asked = [0] * n_clients
    active: dict[int, DraftAnswer] = {}         # client_id -> current open DraftAnswer
    by_req: dict[int, DraftAnswer] = {}         # req_id -> DraftAnswer
    reading_now: dict[int, DraftAnswer] = {}    # req_id -> DraftAnswer still reading prompt in target (chunked prefill)
    next_req_id = 0

    def start_today_answer(client: int, sent_ms: float, round_idx: int) -> bool:
        nonlocal next_req_id
        try:
            sample_id, prompt_ids, from_reserve = prompts[client].take()
        except ReserveEmpty:
            log.problem("a client has no prompt left", round_idx)
            return False
        read_ms = read_ms_fn(len(prompt_ids), profile.speed)
        arrival = sent_ms + read_ms + think_ms + r_trip / 2.0
        ans = DraftAnswer(next_req_id, client, asked[client], sample_id, from_reserve,
                          prompt_ids, read_ms, sent_ms, arrival)
        asked[client] += 1
        next_req_id += 1
        log.answers.append(ans)
        active[client] = ans
        by_req[ans.req_id] = ans
        heapq.heappush(events, (arrival, 1, client, "drafts"))
        return True

    if today_protocol:
        for client in range(n_clients):
            start_today_answer(client, 0.0, 0)
    else:
        for client in range(n_clients):
            heapq.heappush(events, (r_trip / 2.0, 0, client, "question"))

    clock = 0.0
    round_idx = 0
    began = timer()
    prev_end_wall: float | None = None

    while clock < end_ms:
        if not reading_now:
            if not events:
                break
            if events[0][0] > clock:
                clock = events[0][0]
                if clock >= end_ms:
                    break

        watch.step = round_idx
        book_start = timer()
        unbilled_before = 1000.0 * (book_start - prev_end_wall) if prev_end_wall is not None else 0.0

        arrived_questions: list[DraftAnswer] = []
        arrived_answers: list[DraftAnswer] = []
        while events and events[0][0] <= clock:
            ev_time, _, client, kind = heapq.heappop(events)
            if kind == "question":
                try:
                    sample_id, prompt_ids, from_reserve = prompts[client].take()
                except ReserveEmpty:
                    log.problem("a client has no prompt left", round_idx)
                    continue
                sent_ms = ev_time - r_trip / 2.0
                read_ms = read_ms_fn(len(prompt_ids), profile.speed) if placement == "clients" else 0.0
                ans = DraftAnswer(next_req_id, client, asked[client], sample_id, from_reserve,
                                  prompt_ids, read_ms, sent_ms, ev_time)
                asked[client] += 1
                next_req_id += 1
                log.answers.append(ans)
                active[client] = ans
                by_req[ans.req_id] = ans
                arrived_questions.append(ans)
            else:
                ans = active.get(client)
                if ans is not None:
                    arrived_answers.append(ans)

        if not arrived_questions and not arrived_answers and not reading_now:
            prev_end_wall = timer()
            continue

        # ---- DRAFT ----
        follow_ms = draft_first_ms = draft_rest_ms = 0.0
        draft_steps = 0
        drafted_answers = 0

        if placement == "server":
            if arrived_answers:
                draft_items = [(ans.req_id, ans.context) for ans in arrived_answers]
                drafted_answers = len(draft_items)
                watch.billed = True
                try:
                    draft_out, follow_ms, draft_first_ms, draft_rest_ms, draft_steps = draft_adapter.draft_round(
                        draft_items, drafts, timer
                    )
                finally:
                    watch.billed = False
                for ans in arrived_answers:
                    ans.pending_drafts = draft_out[ans.req_id]
        else:
            # Clients placement: draft for every answer without a draft (including those not yet arrived), UNBILLED
            need_draft: list[tuple[int, list[int], DraftAnswer, bool]] = []
            for ans in arrived_questions:
                if ans.initial_drafts is None:
                    need_draft.append((ans.req_id, ans.prompt_ids, ans, True))
            for ans in active.values():
                if today_protocol:
                    if ans.pending_drafts is None:
                        need_draft.append((ans.req_id, ans.context, ans, False))
                else:
                    if ans.read_done and ans.pending_drafts is None:
                        need_draft.append((ans.req_id, ans.context, ans, False))
            if need_draft:
                draft_items = [(req_id, ctx) for req_id, ctx, _, _ in need_draft]
                drafted_answers = len(draft_items)
                # Unbilled: watch.billed stays False
                draft_out, follow_ms, draft_first_ms, draft_rest_ms, draft_steps = draft_adapter.draft_round(
                    draft_items, drafts, timer
                )
                for req_id, _, ans, is_initial in need_draft:
                    if is_initial:
                        ans.initial_drafts = draft_out[req_id]
                    else:
                        ans.pending_drafts = draft_out[req_id]

        if drafted_answers > 0 and draft_steps != drafts:
            log.problem(f"draft steps {draft_steps}, expected {drafts}", round_idx)

        # ---- STEP + SEND (billed) ----
        new_q_specs = [(ans.req_id, ans.prompt_ids, limit) for ans in arrived_questions]
        check_specs: list[tuple[int, list[int], list[int], int]] = []
        drafts_sent_by_req: dict[int, list[int]] = {}
        new_q_ids = {ans.req_id for ans in arrived_questions} | set(reading_now)
        for ans in arrived_questions:
            reading_now[ans.req_id] = ans

        for ans in arrived_answers:
            d = ans.pending_drafts if ans.pending_drafts is not None else []
            ans.pending_drafts = None
            drafts_sent_by_req[ans.req_id] = d
            check_specs.append((ans.req_id, ans.context, d, limit - ans.tokens))

        pre_step_wall = timer()
        unbilled_mid = 0.0 if placement == "server" else 0.0  # bookkeeping already captured below
        watch.billed = True
        try:
            t_step0 = timer()
            step_results = target.step_all(new_q_specs, check_specs)
            t_step1 = timer()
            for req_id, (tokens, text, _, _, _) in step_results.items():
                ans = by_req[req_id]
                send(ans.client, req_id, tokens, text)
            t_send1 = timer()
        finally:
            watch.billed = False

        step_ms = 1000.0 * (t_step1 - t_step0)
        stream_ms = 1000.0 * (t_send1 - t_step1)
        round_start = clock
        billed_round = ((follow_ms + draft_first_ms + draft_rest_ms) if draft_billed else 0.0) + step_ms + stream_ms
        clock += billed_round

        # ---- COMMIT ----
        round_drafts = sum(len(d) for d in drafts_sent_by_req.values())
        round_accepted = 0
        round_committed = 0
        round_checked = 0
        round_new_questions = 0
        to_close_draft: list[int] = []

        for req_id, (tokens, text, finished, reason, cached) in step_results.items():
            ans = by_req[req_id]
            is_reading_step = req_id in new_q_ids
            is_check = req_id in drafts_sent_by_req

            if is_reading_step:
                reading_now.pop(req_id, None)
                ans.read_done = True
                ans.read_round = round_idx
                ans.cached_prompt_tokens = cached
                round_new_questions += 1
                if cached > s19.MAX_CACHED_NEW_PROMPT:
                    log.problem(f"new prompt had {cached} cached tokens (limit {s19.MAX_CACHED_NEW_PROMPT})", round_idx)
                if len(tokens) != 1:
                    log.problem("a reading step returned another number than 1 token", round_idx)
            elif is_check:
                sent_drafts = drafts_sent_by_req[req_id]
                if today_protocol and ans.read_round < 0:
                    ans.read_done = True
                    ans.read_round = round_idx
                    ans.cached_prompt_tokens = cached
                    round_new_questions += 1
                    if cached > s19.MAX_CACHED_NEW_PROMPT:
                        log.problem(f"new prompt had {cached} cached tokens (limit {s19.MAX_CACHED_NEW_PROMPT})", round_idx)
                round_checked += 1
                ans.checks += 1
                if not (1 <= len(tokens) <= drafts + 1) or len(tokens) > len(sent_drafts) + 1:
                    log.problem(f"tokens of a check ({len(tokens)}) outside 1 to {drafts + 1}", round_idx)
                acc = accepted_count(sent_drafts, tokens)
                round_accepted += acc
                log.check_committed += len(tokens)
                log.checks_total += 1

            ans.last_round = round_idx
            for tok in tokens:
                log.token_round.append(round_idx)
                log.token_client.append(ans.client)
                log.token_answer.append(ans.number)
                log.token_id.append(tok)
                ans.last_token = tok
            ans.committed_ids.extend(tokens)
            ans.tokens += len(tokens)
            ans.pieces.append(text)
            log.events[ans.client] += 1
            round_committed += len(tokens)

            if finished:
                ans.reason = reason or "stop"
                active.pop(ans.client, None)
                by_req.pop(req_id, None)
                to_close_draft.append(req_id)
                if today_protocol:
                    start_today_answer(ans.client, clock + r_trip / 2.0, round_idx)
                else:
                    heapq.heappush(events, (clock + r_trip, 0, ans.client, "question"))
            else:
                if placement == "server":
                    heapq.heappush(events, (clock, 1, ans.client, "drafts"))
                else:
                    if is_reading_step:
                        t1 = tokens[0]
                        first_fits = bool(ans.initial_drafts and ans.initial_drafts[0] == t1)
                        ans.first_draft_fits = int(first_fits)
                        if first_fits:
                            ans.pending_drafts = list(ans.initial_drafts[1:])
                            ready_time = max(clock, ans.sent_ms + ans.device_read_ms + think_ms + r_trip / 2.0)
                        else:
                            ans.pending_drafts = None
                            ready_time = max(clock + r_trip / 2.0, ans.sent_ms + ans.device_read_ms) + think_ms + r_trip / 2.0
                        ans.initial_drafts = None
                        heapq.heappush(events, (ready_time, 1, ans.client, "drafts"))
                    else:
                        ready_time = clock + r_trip + think_ms
                        heapq.heappush(events, (ready_time, 1, ans.client, "drafts"))

        if to_close_draft:
            draft_adapter.close(to_close_draft)

        # Unbilled bookkeeping time for this round excludes draft engine wall time and billed step/send time
        draft_wall_ms = follow_ms + draft_first_ms + draft_rest_ms
        book_mid_ms = max(0.0, 1000.0 * (pre_step_wall - book_start) - draft_wall_ms)
        post_wall = timer()
        book_post_ms = max(0.0, 1000.0 * (post_wall - t_send1))
        unbilled_round = max(0.0, unbilled_before) + book_mid_ms + book_post_ms + unbilled_mid
        prev_end_wall = post_wall

        log.rounds.append(RoundRow(
            round_idx, round_start, drafted_answers, follow_ms, draft_first_ms, draft_rest_ms, draft_steps,
            draft_billed, round_checked, round_new_questions, step_ms, stream_ms, unbilled_round,
            round_drafts, round_accepted, round_committed,
        ))
        round_idx += 1

    log.wall_ms = 1000.0 * (timer() - began)
    log.open_ids = list(by_req)
    return log


# ---- checks and writing for drafted arms ----

def drafted_arm_problems(
    log: DraftLoopLog,
    watch: od.CollectionLog,
    report: list[dict],
    profile: s19.ClientProfile,
    n_clients: int,
    limit: int,
    tokenizer: Any,
    end_token_ids: frozenset,
    target_name: str,
    drafts: int,
    *,
    target_preempted: int,
    draft_preempted: int,
    target_unfinished: int,
    draft_unfinished: int,
    window_ms: tuple[float, float] = s19.LOOP_WINDOW_MS,
) -> tuple[list[str], list[str]]:
    """Self-checks for one drafted arm. Returns (problems, notes)."""
    problems = [f"{text} ({count} times, first in round {log.first_seen[text]})" for text, count in log.problems.items()]
    notes: list[str] = []

    clients = range(n_clients)
    tokens_sent = Counter(log.token_client)
    text_sent = [hashlib.sha256() for _ in clients]
    for ans in log.answers:
        text_sent[ans.client].update("".join(ans.pieces).encode("utf-8"))
    for client in clients:
        read = report[client]
        for name, sent in (("events", log.events[client]), ("tokens", tokens_sent[client]), ("sha256", text_sent[client].hexdigest())):
            if read[name] != sent:
                problems.append(f"client {client}: {name} sent and read differ")

    wrong_text = too_long = no_end = 0
    for ans in log.answers:
        too_long += ans.tokens > limit
        if ans.reason == "open":
            continue
        wrong_text += "".join(ans.pieces) != od.sent_text(tokenizer, ans.committed_ids)
        no_end += ans.tokens < limit and ans.last_token not in end_token_ids
    if wrong_text:
        problems.append(f"{wrong_text} answers whose pieces do not join to their decoded text")
    if too_long:
        problems.append(f"{too_long} answers with more tokens than the limit")
    if no_end:
        problems.append(f"{no_end} answers that ended below the limit without the end token")

    if target_preempted > 0:
        problems.append(f"{target_preempted} preemptions in the target engine")
    if draft_preempted > 0:
        problems.append(f"{draft_preempted} preemptions in the draft engine")
    if target_unfinished > 0:
        problems.append(f"{target_unfinished} answers still open in the target engine after closing")
    if draft_unfinished > 0:
        problems.append(f"{draft_unfinished} answers still open in the draft engine after closing")

    billed_gc = sum(row[3] for row in watch.rows)
    if billed_gc:
        problems.append(f"{billed_gc} garbage collections in a billed part")

    ends = [r.end_ms for r in log.rounds]
    half_r = profile.rtt_ms / 2.0
    in_window = {
        client for r_idx, client in zip(log.token_round, log.token_client)
        if window_ms[0] < ends[r_idx] + half_r <= window_ms[1]
    }
    missing = sorted(set(clients) - in_window)
    if missing:
        problems.append(f"clients without a token in the window: {' '.join(map(str, missing))}")

    if log.unbilled_share > od.NOTE_UNBILLED_SHARE:
        notes.append(f"the unbilled share of the loop is above {od.NOTE_UNBILLED_SHARE:.0%}")

    if log.checks_total > 0:
        mean_phi = log.check_committed / log.checks_total
        low = s19.PHI_7B_8_CENTER * (1.0 - s19.PHI_7B_8_TOLERANCE)
        high = s19.PHI_7B_8_CENTER * (1.0 + s19.PHI_7B_8_TOLERANCE)
        if target_name == "7b" and drafts == 8 and not (low <= mean_phi <= high):
            problems.append(f"mean tokens of a check for 7b with 8 drafts is {mean_phi:.3f}, outside [{low:.3f}, {high:.3f}]")
        else:
            notes.append(f"mean tokens of a check: {mean_phi:.3f} over {log.checks_total} checks")
    else:
        problems.append("no check ran in the arm")

    return problems, notes


def compare_with_none(
    none_answers: dict[str, list[int]],
    arm_answers: dict[str, list[int]],
    second_share: float = 0.0,
) -> tuple[list[str], list[str]]:
    """Compares questions answered to the end in both none and an arm (phase 3 section 1, amendment 2)."""
    common = sorted(set(none_answers) & set(arm_answers))
    if not common:
        return [], ["no completed answers shared with arm none"]
    differing = 0
    compared_tokens = 0
    for sid in common:
        ref, other = none_answers[sid], arm_answers[sid]
        place = ct.first_difference(ref, other)
        if place is None:
            compared_tokens += len(other)
        else:
            differing += 1
            compared_tokens += place + 1
    share = differing / len(common)
    token_rate = differing / max(compared_tokens, 1)
    summary = (f"{differing} of {len(common)} completed answers differ from none "
               f"({share:.1%}; {differing} of {compared_tokens} compared tokens, {token_rate:.2%})")
    if share > second_share + 0.20 + 1e-9 and token_rate > ct.RARE + 1e-9:
        if len(common) >= 64:
            return [f"answers differ from none: {summary}"], []
        return [], [f"answers differ from none (fewer than 64 compared): {summary}"]
    return [], [summary]


def write_drafted_arm(
    folder: Path,
    log: DraftLoopLog,
    watch: od.CollectionLog,
    profile: s19.ClientProfile,
    n_clients: int,
) -> None:
    od.write_rows(folder / "rounds.csv.gz", s19.ROUND_COLUMNS, log.rounds)
    od.write_rows(
        folder / "tokens.csv.gz",
        ["step", "client_id", "answer", "token_id"],
        zip(log.token_round, log.token_client, log.token_answer, log.token_id),
    )
    od.write_rows(
        folder / "answers.csv.gz",
        s19.ANSWER_COLUMNS,
        (
            [a.client, a.number, a.sample_id, a.reserve, a.prompt_tokens, a.device_read_ms, a.arrival_ms,
             a.read_round, a.first_draft_fits, a.last_round, a.tokens, a.checks, a.reason]
            for a in log.answers
        ),
    )
    od.write_rows(
        folder / "clients.csv",
        s19.CLIENT_COLUMNS,
        ([cid, profile.rtt_ms, profile.speed, profile.fix_ms, profile.read_factor] for cid in range(n_clients)),
    )
    od.write_collections(folder, watch)


# ---- model loading ----

class LoopBench:
    """Loads target and draft engines for placement_loop.py."""

    target_process = "same"
    target_llm: Any = None
    draft_llm: Any = None

    def __init__(self, target_name: str, check: str, draft_mode: str, none_mode: str, target_process: str = "same") -> None:
        self.target_name = target_name
        self.check = check
        self.draft_mode = draft_mode
        self.none_mode = none_mode
        self.target_process = target_process
        self.target_spec = sc.TARGETS[target_name]
        self.target_share, self.draft_share = s19.LOOP_SHARES[target_name]
        self.config = od.read_config()

        self.target_model = ""
        self.target_folder = Path(".")
        self.target_arguments: dict[str, Any] = {}
        self.target_llm: Any = None
        self.target_engine: Any = None
        self.target_adapter: Any = None
        self.tokenizer: Any = None
        self._today_bench: Any = None

        self.draft_model = ""
        self.draft_folder = Path(".")
        self.draft_arguments: dict[str, Any] = {}
        self.draft_llm: Any = None
        self.draft_engine: Any = None
        self.draft_adapter: Any = None
        self.draft_load_error: str | None = None

    @staticmethod
    def found(models: tuple[str, ...]) -> tuple[str, Path]:
        found = sc.find_weights(models, os.environ.get("HF_HUB_CACHE"))
        if isinstance(found, list):
            raise RuntimeError("; ".join(found))
        return found

    def draft_found(self) -> tuple[str, Path]:
        return self.found((sc.DRAFT_MODEL,))

    def load_raw_splits(self) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        return load_gsm8k_splits(self.config["dataset"])

    def verify_part_sha256(self, seed: int, part: list[tuple[str, str]]) -> None:
        verify_part_sha256(seed, part)

    def build(self, prompt: str) -> list[int]:
        return list(self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=True, add_generation_prompt=True))

    def load_target(self) -> None:
        self.target_model, self.target_folder = self.found(self.target_spec.models)
        models = self.config["models"]
        if self.check == "open":
            from edge_specsim.target_client import _hf_token
            import open_answer
            from vllm import LLM

            self.target_arguments = open_answer.engine_arguments(dict(
                model=self.target_model,
                tensor_parallel_size=self.target_spec.dies,
                gpu_memory_utilization=self.target_share,
                max_model_len=st.MAX_MODEL_LEN,
                max_logprobs=5,
                dtype=str(models.get("target_dtype", "auto")),
                enforce_eager=bool(models.get("target_enforce_eager", False)),
                generation_config="vllm",
                enable_prefix_caching=True,
                **(ch.OWN_PROCESS if self.target_process == "own" else {}),
            ))
            recorded = json.loads(json.dumps(self.target_arguments))
            self.target_llm = LLM(**self.target_arguments, hf_token=_hf_token())
            self.target_arguments = recorded
            self.tokenizer = self.target_llm.get_tokenizer()
            self.target_engine = od.VllmEngine.around(self.target_llm, self.target_arguments)
            answers = open_answer.OpenAnswers(self.target_llm)
            self.target_adapter = OpenTargetAdapter(answers, self.target_engine, self.tokenizer)
        else:
            from edge_specsim.target_client import VLLMCandidateVerifier
            import batched_scores

            bench = _TodayLoopBench(self.target_name, self.target_model, self.target_folder,
                                    self.target_spec.dies, self.target_share, self.config)
            self._today_bench = bench
            self.target_arguments = bench.arguments
            self.target_llm = bench.llm
            self.tokenizer = bench.tokenizer
            self.target_engine = bench.engine
            self.target_adapter = TodayTargetAdapter(bench, batched=self.check == "a")

    def load_plain_target(self) -> None:
        """Loads a clean untouched vLLM engine (no open_answer, no verifier patches; works on 7B, 14B, and 2-GPU 32B)."""
        from edge_specsim.target_client import _hf_token
        from vllm import LLM

        self.target_model, self.target_folder = self.found(self.target_spec.models)
        models = self.config["models"]
        self.target_arguments = dict(
            model=self.target_model,
            tensor_parallel_size=self.target_spec.dies,
            gpu_memory_utilization=self.target_share,
            max_model_len=st.MAX_MODEL_LEN,
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=bool(models.get("target_enforce_eager", False)),
            generation_config="vllm",
            enable_prefix_caching=True,
        )
        self.target_llm = LLM(**self.target_arguments, hf_token=_hf_token())
        self.tokenizer = self.target_llm.get_tokenizer()
        self.target_engine = od.VllmEngine.around(self.target_llm, self.target_arguments)
        self.target_adapter = PlainTargetAdapter(self.target_engine)

    def processes(self) -> dict[str, Any]:
        """Which process holds which model. Only the workers of the engines with open answers name theirs."""
        target = self.target_llm if isinstance(self.target_adapter, OpenTargetAdapter) else None
        draft = self.draft_llm if isinstance(self.draft_adapter, (OpenDraftAdapter, NewRequestsDraftAdapter)) else None
        return ch.processes_of(ch.ASKED[self.target_process], target, draft)

    def load_draft(self) -> None:
        from edge_specsim.target_client import _hf_token
        import open_answer
        from vllm import LLM

        self.draft_model, self.draft_folder = self.draft_found()
        models = self.config["models"]
        self.draft_arguments = open_answer.engine_arguments(dict(
            model=self.draft_model,
            tensor_parallel_size=1,  # for 32B this lies on the first GPU of the slot
            gpu_memory_utilization=self.draft_share,
            max_model_len=st.MAX_MODEL_LEN,
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=bool(models.get("target_enforce_eager", False)),
            generation_config="vllm",
        ), compare=False)
        self.draft_llm = LLM(**self.draft_arguments, hf_token=_hf_token())
        self.draft_engine = od.VllmEngine.around(self.draft_llm, self.draft_arguments)
        draft_answers = open_answer.OpenAnswers(self.draft_llm)
        if self.draft_mode == "open_answers":
            self.draft_adapter = OpenDraftAdapter(draft_answers)
        else:
            self.draft_adapter = NewRequestsDraftAdapter(draft_answers)


class _TodayLoopBench(ch.TodayBench):
    """TodayBench with explicit model, folder, dies and memory share (for 32B or stand-in)."""

    def __init__(self, name: str, model: str, folder: Path, dies: int, memory_share: float, config: dict) -> None:
        self.model, self.folder, self.dies, self.config = model, folder, dies, config
        from edge_specsim.target_client import VLLMCandidateVerifier
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.engine.logprobs import LogprobsProcessor

        self._replaced = ((KVCacheManager, "get_computed_blocks", KVCacheManager.get_computed_blocks),
                          (LogprobsProcessor, "_update_prompt_logprobs", LogprobsProcessor._update_prompt_logprobs))
        models = config["models"]
        self.arguments = dict(
            model_name=model,
            gpu_memory_utilization=memory_share,
            max_model_len=st.MAX_MODEL_LEN,
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=bool(models.get("target_enforce_eager", False)),
            enable_prefix_caching=True,
            sampling_temperature=0.0,
            verify_mode="v1_native",
            native_tail=st.DRAFTS + 1,
            tensor_parallel_size=dies,
        )
        self.verifier = VLLMCandidateVerifier(**self.arguments)
        self.tokenizer = self.verifier.tokenizer
        self.engine = od.VllmEngine.around(self.verifier.llm, self.arguments)
        self._worker = None
        self.prepare()


# ---- arm execution ----

def _reset_cache_and_check_clean(target: Any, draft: Any | None) -> list[str]:
    """Before each arm: verify no open answers in either engine, then empty the target prefix cache."""
    problems = []
    if target.unfinished() != 0:
        problems.append(f"target engine has {target.unfinished()} open answers before the arm")
    if draft is not None and draft.unfinished() != 0:
        problems.append(f"draft engine has {draft.unfinished()} open answers before the arm")
    if not target.reset_prefix_cache():
        problems.append("the prefix cache of the target was not emptied")
    return problems


def run_none_arm(
    folder: Path,
    engine: Any,
    target_adapter: Any,
    draft_adapter: Any | None,
    tokenizer: Any,
    profile: s19.ClientProfile,
    part_tokens: list[tuple[str, list[int]]],
    clients: int,
    timer: Callable[[], float],
    dry_run: bool,
    meta_extra: dict,
    *,
    end_ms: float = s19.LOOP_END_MS,
    window_ms: tuple[float, float] = s19.LOOP_WINDOW_MS,
) -> tuple[list[str], list[str], dict[str, list[int]]]:
    """Runs arm `none` via ordinary_decoding.closed_loop with the dynamic reserve prompt dispenser."""
    folder.mkdir(parents=True, exist_ok=True)
    pre_problems = _reset_cache_and_check_clean(target_adapter, draft_adapter)
    if pre_problems:
        s19.write_check(folder, pre_problems, [], dry_run)
        return pre_problems, [], {}

    if engine.max_num_seqs < clients:
        prob = [f"max_num_seqs {engine.max_num_seqs} of the engine is below the {clients} clients"]
        s19.write_check(folder, prob, [], dry_run)
        return prob, [], {}

    banks, reserve = make_client_prompts(part_tokens, clients)
    round_trips = [profile.rtt_ms] * clients
    preempt_before = target_adapter.preempted()
    watch = od.CollectionLog()
    streams = od.Streams(clients)
    before = od.resident_mb()
    log: od.LoopLog | None = None
    reserve_error: str | None = None
    try:
        watch.install()
        try:
            log = od.closed_loop(engine, round_trips, banks, s19.LOOP_LIMIT, streams.send, timer, watch, end_ms=end_ms)
        except ReserveEmpty as exc:
            reserve_error = str(exc)
        finally:
            watch.remove()
        after = od.resident_mb()
        if log is not None:
            engine.abort(log.open_requests)
            report = streams.finish()
        else:
            # Close any requests still running in engine if ReserveEmpty interrupted closed_loop
            sched = engine._scheduler
            open_ids = [r.request_id for r in list(sched.running) + list(sched.waiting)]
            if open_ids:
                engine.abort(open_ids)
            report = streams.finish()
    finally:
        streams.stop()

    if log is None:
        problems = [reserve_error or "arm none stopped before completion"]
        s19.write_check(folder, problems, [], dry_run)
        return problems, [], {}

    # ordinary_decoding.loop_problems uses od.WINDOW_MS; support custom window in unit tests cleanly
    saved_window = od.WINDOW_MS
    od.WINDOW_MS = window_ms
    try:
        problems = od.loop_problems(log, watch, report, round_trips, s19.LOOP_LIMIT, tokenizer, engine.end_token_ids)
    finally:
        od.WINDOW_MS = saved_window

    if reserve.exhausted:
        problems.append("a client has no prompt left")
    preempted = target_adapter.preempted() - preempt_before
    if preempted > 0:
        problems.append(f"{preempted} preemptions in the target engine")
    if target_adapter.unfinished() > 0:
        problems.append(f"{target_adapter.unfinished()} answers still open in the target engine after closing")
    leaked = sum(1 for a in log.answers if a.cached > s19.MAX_CACHED_NEW_PROMPT)
    if leaked:
        problems.append(f"{leaked} prompts had more than {s19.MAX_CACHED_NEW_PROMPT} cached tokens (from an earlier arm)")

    notes = []
    if log.unbilled_share > od.NOTE_UNBILLED_SHARE:
        notes.append(f"the unbilled share of the loop is above {od.NOTE_UNBILLED_SHARE:.0%}")

    od.write_run(folder, log, watch, round_trips)
    meta = {
        **meta_extra,
        "arm": "none", "clients": clients, "limit": s19.LOOP_LIMIT,
        "rss_before_mb": before, "rss_after_mb": after,
        "loop_wall_ms": log.wall_ms, "billed_ms": log.billed_ms, "unbilled_share": log.unbilled_share,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    s19.write_check(folder, problems, notes, dry_run)

    # Collect completed answers keyed by sample_id for cross-arm token comparison
    tokens_of: dict[tuple[int, int], list[int]] = {}
    for client, number, tok in zip(log.token_client, log.token_answer, log.token_id):
        tokens_of.setdefault((client, number), []).append(tok)
    completed = {
        a.sample_id: tokens_of.get((a.client, a.number), [])
        for a in log.answers if a.reason != "open"
    }
    return problems, notes, completed


def run_drafted_arm(
    folder: Path,
    arm: str,
    target_adapter: Any,
    draft_adapter: Any,
    tokenizer: Any,
    profile: s19.ClientProfile,
    part_tokens: list[tuple[str, list[int]]],
    clients: int,
    target_name: str,
    timer: Callable[[], float],
    dry_run: bool,
    *,
    today_protocol: bool = False,
    end_ms: float = s19.LOOP_END_MS,
    window_ms: tuple[float, float] = s19.LOOP_WINDOW_MS,
    read_ms_fn: Callable[[int, float], float] = s19.device_read_ms,
) -> tuple[list[str], list[str], dict[str, list[int]]]:
    """Runs one drafted arm (server4, server8, clients4, clients8, clients12)."""
    folder.mkdir(parents=True, exist_ok=True)
    placement, drafts = s19.arm_spec(arm)
    target_adapter.set_drafts(drafts)
    pre_problems = _reset_cache_and_check_clean(target_adapter, draft_adapter)
    if pre_problems:
        s19.write_check(folder, pre_problems, [], dry_run)
        return pre_problems, [], {}

    banks, reserve = make_client_prompts(part_tokens, clients)
    t_preempt_before = target_adapter.preempted()
    d_preempt_before = draft_adapter.preempted()
    watch = od.CollectionLog()
    streams = od.Streams(clients)
    try:
        watch.install()
        try:
            log = drafted_loop(
                target_adapter, draft_adapter, placement, drafts, profile, banks, s19.LOOP_LIMIT,
                streams.send, timer, watch, end_ms=end_ms, today_protocol=today_protocol, read_ms_fn=read_ms_fn,
            )
        finally:
            watch.remove()
        target_adapter.close(log.open_ids)
        draft_adapter.close(log.open_ids)
        report = streams.finish()
    finally:
        streams.stop()

    t_preempted = target_adapter.preempted() - t_preempt_before
    d_preempted = draft_adapter.preempted() - d_preempt_before
    problems, notes = drafted_arm_problems(
        log, watch, report, profile, clients, s19.LOOP_LIMIT, tokenizer, target_adapter.end_token_ids,
        target_name, drafts, target_preempted=t_preempted, draft_preempted=d_preempted,
        target_unfinished=target_adapter.unfinished(), draft_unfinished=draft_adapter.unfinished(),
        window_ms=window_ms,
    )
    if reserve.exhausted and not any("no prompt left" in p for p in problems):
        problems.append("a client has no prompt left")

    write_drafted_arm(folder, log, watch, profile, clients)
    s19.write_check(folder, problems, notes, dry_run)

    completed = {a.sample_id: list(a.committed_ids) for a in log.answers if a.reason != "open"}
    return problems, notes, completed


# ---- time guard ----

def time_guard_exceeded(elapsed_s: float, longest_arm_s: float, limit_minutes: float) -> bool:
    """No arm starts if elapsed + 1.3 * longest_arm > limit."""
    return elapsed_s + 1.3 * longest_arm_s > limit_minutes * 60.0


# ---- full run orchestration ----

def resolve_accepted(args: argparse.Namespace) -> s19.AcceptedCheck:
    """Reads accepted_check.txt and validates it against CLI flags. Refuses to start if missing (non-dry-run)."""
    path = Path(args.accepted_check)
    if args.dry_run and not path.exists():
        return s19.AcceptedCheck(args.target, args.check, "same_engine", "open_answers")
    if not path.exists():
        raise SystemExit(f"accepted_check.txt is absent: {path}")
    specs = s19.accepted_specs(path)
    if args.target not in specs:
        if args.dry_run:
            return s19.AcceptedCheck(args.target, args.check, "same_engine", "open_answers")
        raise SystemExit(f"{path} has no decision for target {args.target}")
    spec = specs[args.target]
    if args.check != spec.check and not (args.check == "today" and args.arms != "all"):
        raise SystemExit(f"{path} selects check {spec.check!r} for {args.target}, not {args.check!r}")
    return spec


def _shutdown_engine(llm: Any) -> None:
    """Shuts down a vLLM engine (including MultiprocExecutor workers on 32B), distributed groups, and CUDA cache."""
    if llm is None:
        return
    try:
        core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            core.shutdown()
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _run_own_process_none(args: argparse.Namespace, folder: Path) -> tuple[list[str], list[str], dict[str, list[int]]]:
    """Runs arm `none` in a subprocess with an untouched plain engine (K3: own_process) and reads its results."""
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--target", args.target, "--clients", str(args.clients), "--seed", str(args.seed),
        "--client", args.client, "--check", args.check, "--out-dir", str(folder / "_none_proc"),
        "--only-none", "--accepted-check", str(args.accepted_check),
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    proc_dir = folder / "_none_proc"
    proc_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    none_src = proc_dir / "none"
    none_dst = folder / "none"
    if none_src.is_dir():
        none_src.rename(none_dst)
    # Clean up temporary wrapper folder
    for child in list(proc_dir.iterdir()):
        child.unlink()
    proc_dir.rmdir()
    if not (none_dst / "check.txt").exists():
        return [f"own_process none failed with exit code {res.returncode}: {res.stderr.strip()[-200:]}"], [], {}
    lines = (none_dst / "check.txt").read_text(encoding="utf-8").splitlines()
    first = lines[0].removeprefix(s19.DRY_RUN) if lines else ""
    probs = [ln for ln in lines[1:] if not ln.startswith("NOTE ")] if first != s19.OK else []
    notes = [ln.removeprefix("NOTE ") for ln in lines[1:] if ln.startswith("NOTE ")]
    completed = _read_none_completed(none_dst)
    return probs, notes, completed


def _read_none_completed(none_dir: Path) -> dict[str, list[int]]:
    import csv
    import gzip

    if not (none_dir / "answers.csv.gz").exists() or not (none_dir / "tokens.csv.gz").exists():
        return {}
    tokens_of: dict[tuple[int, int], list[int]] = {}
    with gzip.open(none_dir / "tokens.csv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tokens_of.setdefault((int(row["client_id"]), int(row["answer"])), []).append(int(row["token_id"]))
    completed: dict[str, list[int]] = {}
    with gzip.open(none_dir / "answers.csv.gz", "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["reason"] != "open":
                completed[row["sample_id"]] = tokens_of.get((int(row["client_id"]), int(row["answer"])), [])
    return completed


def run_placement_loop(
    args: argparse.Namespace,
    folder: Path,
    bench: LoopBench,
    timer: Callable[[], float],
    *,
    wall_clock: Callable[[], float] = time.monotonic,
    process_start_s: float | None = None,
    end_ms: float = s19.LOOP_END_MS,
    window_ms: tuple[float, float] = s19.LOOP_WINDOW_MS,
    read_ms_fn: Callable[[int, float], float] = s19.device_read_ms,
    second_share: float = 0.0,
) -> int:
    """Executes all arms of one placement_loop.py run. Returns exit code (0 OK, 3 PROBLEM)."""
    start_s = wall_clock() if process_start_s is None else process_start_s
    profile = s19.CLIENT_PROFILES[args.client]
    all_arms = args.arms == "all"
    arms = ["none"] if getattr(args, "only_none", False) else s19.arms_for(
        args.check, args.clients, args.client, args.seed, all_arms=all_arms
    )
    today_protocol = args.check == "today" and not all_arms

    # 1. Load and validate prompt pool BEFORE any engine starts
    try:
        test_items, train_items = bench.load_raw_splits()
        part_raw = s19.pool_part(test_items, train_items, args.seed)
        bench.verify_part_sha256(args.seed, part_raw)
    except ValueError as exc:
        s19.write_check(folder, [str(exc)], [], args.dry_run)
        return od.EXIT_PROBLEM
    part_sha = sc.kc.prompt_catalog_sha256([text for _, text in part_raw])

    # Handle K3 own_process when running only-none subprocess or orchestrating none separately
    own_process_none = bench.none_mode == "own_process" and not getattr(args, "only_none", False) and "none" in arms
    none_completed: dict[str, list[int]] = {}
    arm_problems: dict[str, list[str]] = {}
    arm_notes: dict[str, list[str]] = {}
    arm_completed: dict[str, dict[str, list[int]]] = {}
    arm_times: dict[str, dict[str, float]] = {}
    arm_durations: list[float] = []
    missing_arms: list[str] = []
    top_problems: list[str] = []
    top_notes: list[str] = []

    around = od.surroundings()
    (top_notes if args.dry_run else top_problems).extend(od.tree_problems(around["commit"], around["tree_clean"]))

    # If K3 is own_process and none is first (or to avoid holding target GPU memory during subprocess), run none first
    # when it appears before drafted arms, or after unloading when at the end.
    if own_process_none and arms[0] == "none":
        a_start = wall_clock()
        probs, notes, none_completed = _run_own_process_none(args, folder)
        a_end = wall_clock()
        arm_problems["none"], arm_notes["none"] = probs, notes
        arm_times["none"] = {"start_s": a_start - start_s, "end_s": a_end - start_s, "wall_s": a_end - a_start}
        arm_durations.append(a_end - a_start)

    # 2. Load target engine (plain untouched engine when --only-none, else checked engine)
    before_rss = od.resident_mb()
    only_none = bool(getattr(args, "only_none", False))
    try:
        if only_none:
            bench.load_plain_target()
        else:
            bench.load_target()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        s19.write_check(folder, ["did not load target", od.last_line(exc)], [], args.dry_run)
        return od.EXIT_PROBLEM

    # Tokenize the 1,728 prompts of this seed
    part_tokens = [(sid, bench.build(text)) for sid, text in part_raw]

    # 3. Load draft engine (unless --only-none)
    needs_draft = any(arm != "none" for arm in arms)
    if needs_draft:
        try:
            bench.load_draft()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            bench.draft_load_error = od.last_line(exc)

    # Snapshot engine metadata BEFORE any K3 own_process teardown can clear engine references
    engine_meta = {
        "target_model": s19.without_path(bench.target_model),
        "target_model_folder": bench.target_folder.name,
        "target_engine_arguments": s19.without_paths(bench.target_arguments),
        "target_max_num_seqs": bench.target_engine.max_num_seqs if bench.target_engine else None,
        "target_max_num_batched_tokens": bench.target_engine.max_num_batched_tokens if bench.target_engine else None,
        "target_kv_tokens": bench.target_engine.kv_tokens if bench.target_engine else None,
        "draft_model": s19.without_path(bench.draft_model) if bench.draft_model else None,
        "draft_model_folder": bench.draft_folder.name if bench.draft_model else None,
        "draft_engine_arguments": s19.without_paths(bench.draft_arguments) if bench.draft_arguments else None,
        "draft_kv_tokens": bench.draft_engine.kv_tokens if bench.draft_engine else None,
        "draft_load_error": bench.draft_load_error,
        "target_process": bench.target_process,
        "processes": bench.processes(),
    }
    for place, found in zip((top_problems, top_notes), ch.sort_process_problems(
            ch.process_problems(engine_meta["processes"], sc.TARGETS[args.target].dies), args.dry_run)):
        place.extend(found)

    meta_none_extra = {
        "target": args.target, "seed": args.seed, "part_seed": s19.part_seed(args.seed),
        "prompt_part_sha256": part_sha, "client": args.client, "check": args.check, "dry_run": args.dry_run,
        **around, "model": s19.without_path(bench.target_model),
        "engine_arguments": s19.without_paths(bench.target_arguments),
        "max_num_seqs": bench.target_engine.max_num_seqs,
        "max_num_batched_tokens": bench.target_engine.max_num_batched_tokens,
        "kv_tokens": bench.target_engine.kv_tokens,
        "end_token_ids": sorted(bench.target_engine.end_token_ids),
    }

    # 4. Run each arm in rotated order with time guard
    guard_tripped = False
    deferred_own_none = own_process_none and arms[0] != "none"
    for arm in arms:
        if arm == "none" and own_process_none:
            continue
        if arm != "none" and bench.draft_adapter is None:
            missing_arms.append(arm)
            top_problems.append(f"missing arm {arm}: draft engine did not load ({bench.draft_load_error})")
            continue
        longest = max(arm_durations, default=0.0)
        elapsed = wall_clock() - start_s
        if guard_tripped or (arm_durations and time_guard_exceeded(elapsed, longest, args.minutes)):
            guard_tripped = True
            missing_arms.append(arm)
            top_problems.append(
                f"missing arm {arm}: time guard ({elapsed / 60:.1f} + 1.3 * {longest / 60:.1f} > {args.minutes:.1f} min)"
            )
            continue

        a_start = wall_clock()
        arm_dir = folder / arm
        try:
            if arm == "none":
                probs, notes, completed = run_none_arm(
                    arm_dir, bench.target_engine, bench.target_adapter, bench.draft_adapter, bench.tokenizer,
                    profile, part_tokens, args.clients, timer, args.dry_run, meta_none_extra,
                    end_ms=end_ms, window_ms=window_ms,
                )
                none_completed = completed
            else:
                probs, notes, completed = run_drafted_arm(
                    arm_dir, arm, bench.target_adapter, bench.draft_adapter, bench.tokenizer,
                    profile, part_tokens, args.clients, args.target, timer, args.dry_run,
                    today_protocol=today_protocol, end_ms=end_ms, window_ms=window_ms, read_ms_fn=read_ms_fn,
                )
                arm_completed[arm] = completed
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            probs, notes = [f"arm {arm} stopped: {od.last_line(exc)}"], []
            arm_dir.mkdir(parents=True, exist_ok=True)
            s19.write_check(arm_dir, probs, notes, args.dry_run)
        a_end = wall_clock()
        arm_problems[arm], arm_notes[arm] = probs, notes
        arm_times[arm] = {"start_s": a_start - start_s, "end_s": a_end - start_s, "wall_s": a_end - a_start}
        arm_durations.append(a_end - a_start)

    if deferred_own_none:
        longest = max(arm_durations, default=0.0)
        elapsed = wall_clock() - start_s
        if guard_tripped or (arm_durations and time_guard_exceeded(elapsed, longest, args.minutes)):
            missing_arms.append("none")
            top_problems.append(
                f"missing arm none: time guard ({elapsed / 60:.1f} + 1.3 * {longest / 60:.1f} > {args.minutes:.1f} min)"
            )
        else:
            # Explicitly shut down both in-process engines (and any 32B worker processes) and release GPU memory
            _shutdown_engine(getattr(bench, "draft_llm", None))
            _shutdown_engine(getattr(bench, "target_llm", None))
            bench.target_llm = bench.draft_llm = bench.target_engine = bench.draft_engine = None
            bench.target_adapter = bench.draft_adapter = bench._today_bench = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            a_start = wall_clock()
            probs, notes, none_completed = _run_own_process_none(args, folder)
            a_end = wall_clock()
            arm_problems["none"], arm_notes["none"] = probs, notes
            arm_times["none"] = {"start_s": a_start - start_s, "end_s": a_end - start_s, "wall_s": a_end - a_start}
            arm_durations.append(a_end - a_start)

    # 5. Cross-arm answer comparison against arm none
    for arm, completed in arm_completed.items():
        if none_completed:
            cmp_probs, cmp_notes = compare_with_none(none_completed, completed, second_share=second_share)
        else:
            cmp_probs, cmp_notes = [], ["cannot compare answers against none"]
        arm_problems[arm].extend(cmp_probs)
        arm_notes[arm].extend(cmp_notes)
        s19.write_check(folder / arm, arm_problems[arm], arm_notes[arm], args.dry_run)

    # 6. Top-level meta.json and check.txt
    after_rss = od.resident_mb()
    meta = {
        **around,
        "dry_run": args.dry_run,
        "target": args.target,
        "clients": args.clients,
        "seed": args.seed,
        "part_seed": s19.part_seed(args.seed),
        "prompt_part_sha256": part_sha,
        "client": args.client,
        "check": args.check,
        "arms_mode": args.arms,
        "k3_none": bench.none_mode,
        "k4_draft": bench.draft_mode,
        "limit": s19.LOOP_LIMIT,
        "minutes": args.minutes,
        "second_share": second_share,
        **engine_meta,
        "rss_before_mb": before_rss,
        "rss_after_mb": after_rss,
        "arms": arms,
        "arm_times": arm_times,
        "missing_arms": missing_arms,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    joined_problems = list(top_problems)
    joined_notes = list(top_notes)
    for arm in arms:
        for p in arm_problems.get(arm, []):
            joined_problems.append(f"{arm}: {p}")
        for n in arm_notes.get(arm, []):
            joined_notes.append(f"{arm}: {n}")
    s19.write_check(folder, joined_problems, joined_notes, args.dry_run)
    return od.EXIT_PROBLEM if joined_problems else 0


# ---- CLI ----

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(sc.TARGETS))
    ap.add_argument("--clients", required=True, type=int, choices=s19.LOOP_CLIENTS)
    ap.add_argument("--seed", required=True, type=int, choices=s19.LOOP_SEEDS)
    ap.add_argument("--client", required=True, choices=sorted(s19.CLIENT_PROFILES))
    ap.add_argument("--check", required=True, choices=("open", "today", "a"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--minutes", type=float, default=s19.LOOP_DEFAULT_MINUTES)
    ap.add_argument("--arms", choices=("pair", "all"), default="pair",
                    help="only for --check today: pair runs none and clients8 (s19_today); all runs all arms")
    ap.add_argument("--accepted-check", default=str(s19.ACCEPTED_CHECK_FILE))
    ap.add_argument("--second-share", type=float, default=0.0,
                    help="K0 second-reference answer difference share for cross-arm answer comparison")
    ap.add_argument("--target-process", choices=("same", "own"), default="same",
                    help="own: the target runs in one worker process; only for --check open")
    ap.add_argument("--only-none", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="with stand-ins for the GPU, the models and the clock")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.target_process == "own" and args.check != "open":
        parser.error("--target-process own needs --check open")
    spec = resolve_accepted(args)
    if args.target_process == "own" and spec.none == "own_process":
        parser.error("--target-process own needs arm none in the engine of the other arms (same_engine)")
    args.draft_mode = spec.draft
    args.none_mode = spec.none
    if args.check != "today":
        args.arms = "all"
    folder = od.checked_folder(args.out_dir)
    od.check_environment()
    ch.prepare_paths()
    timer = time.perf_counter
    if args.dry_run:
        import stand_in

        timer = stand_in.CLOCK
        bench = stand_in.load_loop(args)
    else:
        bench = LoopBench(args.target, args.check, args.draft_mode, args.none_mode, args.target_process)
    code = run_placement_loop(args, folder, bench, timer, process_start_s=s19.STARTED, second_share=args.second_share)
    tag = (f"loop_{args.target}_n{args.clients}_s{args.seed}_{args.client}_{args.check}")
    print(f"{tag}: {'PROBLEM' if code else 'OK'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
