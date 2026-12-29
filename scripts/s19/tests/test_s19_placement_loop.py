"""Tests of placement_loop.py: virtual clock, reading on the device, prompts and shared reserve,
arm rotation, cache reset, old block hashes, preemptions, repair A, today's protocol, time guard,
missing draft engine, and expected value of a whole dry run against (S1) and (S2).

Every test row from phase-03-loop-kit.md section 3 includes its must-fail mutant via rejects().
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT_DIR))
from s19_tools import MODELS, altered, answers as open_answers_engine, engine as make_engine, open_answer, ordinary, prompts as make_prompts, rejects, stand_in, untouched_vllm  # noqa: E402

import batched_scores  # noqa: E402
import check_timing as ch  # noqa: E402
import ordinary_decoding as od  # noqa: E402
import placement_loop as pl  # noqa: E402
import s19_common as s19  # noqa: E402


# ---- deterministic clock stand-ins for exact timing unit tests ----

class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms / 1000.0


class ClockTarget:
    """Deterministic target adapter for exact clock tests.

    Reading step = 40 ms, check = 40 ms, both together = 40 ms.
    accept_override: optional callable(req_key, drafts) -> number of accepted drafts (default: all accepted).
    """

    def __init__(self, clock: FakeClock, *, step_ms: float = 40.0, accept_override: Any = None,
                 first_token: int = 100, end_token: int = 2) -> None:
        self.clock = clock
        self.step_ms = step_ms
        self.accept_override = accept_override
        self.first_token = first_token
        self.end_token = end_token
        self.end_token_ids = frozenset({end_token})
        self.limits: dict[int, int] = {}
        self.counts: dict[int, int] = {}
        self.step_calls: list[tuple[int, int]] = []  # (num_new_questions, num_checks)
        self.checks_seen: list[tuple[int, list[int]]] = []
        self.cache_ok = True
        self._preempted = 0

    def set_drafts(self, drafts: int) -> None:
        pass

    def reset_prefix_cache(self) -> bool:
        return self.cache_ok

    def preempted(self) -> int:
        return self._preempted

    def unfinished(self) -> int:
        return len(self.limits)

    def step_all(self, new_questions: list[tuple[int, list[int], int]],
                 checks: list[tuple[int, list[int], list[int], int]]) -> dict[int, tuple[list[int], str, bool, str | None, int]]:
        self.step_calls.append((len(new_questions), len(checks)))
        self.clock.advance(self.step_ms)
        out = {}
        for req_key, _, limit in new_questions:
            self.limits[req_key] = limit
            self.counts[req_key] = 1
            tok = self.first_token
            finished = 1 >= limit
            out[req_key] = ([tok], f"t{tok}", finished, "length" if finished else None, 0)
            if finished:
                self.limits.pop(req_key, None)
        for req_key, _, drafts, remaining in checks:
            self.checks_seen.append((req_key, list(drafts)))
            n_acc = len(drafts) if self.accept_override is None else self.accept_override(req_key, drafts)
            if n_acc < len(drafts):
                toks = list(drafts[:n_acc]) + [900 + n_acc]
            else:
                toks = list(drafts) + [500 + len(drafts)]
            toks = toks[:remaining]
            self.counts[req_key] = self.counts.get(req_key, 0) + len(toks)
            finished = len(toks) >= remaining
            out[req_key] = (toks, " ".join(f"t{t}" for t in toks), finished, "length" if finished else None, 0)
            if finished:
                self.limits.pop(req_key, None)
        return out

    def close(self, req_keys: list[int]) -> None:
        for k in req_keys:
            self.limits.pop(k, None)


class ClockDraft:
    """Deterministic draft adapter for exact clock tests (draft step = 10 ms)."""

    def __init__(self, clock: FakeClock, *, step_ms: float = 10.0, first_draft: int = 100) -> None:
        self.clock = clock
        self.step_ms = step_ms
        self.first_draft = first_draft
        self.calls: list[list[tuple[int, list[int]]]] = []
        self.open_keys: set[int] = set()
        self._preempted = 0

    def preempted(self) -> int:
        return self._preempted

    def unfinished(self) -> int:
        return len(self.open_keys)

    def draft_round(self, items: list[tuple[int, list[int]]], drafts: int,
                    timer: Any) -> tuple[dict[int, list[int]], float, float, float, int]:
        self.calls.append([(k, list(ctx)) for k, ctx in items])
        for k, _ in items:
            self.open_keys.add(k)
        t0 = timer()
        t1 = timer()
        self.clock.advance(self.step_ms)
        t2 = timer()
        for _ in range(drafts - 1):
            self.clock.advance(self.step_ms)
        t3 = timer()
        out = {}
        for k, ctx in items:
            # First draft of prompt (len 8) is self.first_draft; subsequent drafts depend on context length so old vs new differ
            base = self.first_draft if len(ctx) == 8 else 200 + len(ctx)
            out[k] = [base + i for i in range(drafts)]
        return out, 1000.0 * (t1 - t0), 1000.0 * (t2 - t1), 1000.0 * (t3 - t2), drafts

    def close(self, req_keys: list[int]) -> None:
        for k in req_keys:
            self.open_keys.discard(k)


def _banks(n_clients: int, n_prompts: int = 20, prompt_len: int = 8) -> list[pl.ClientPrompts]:
    reserve = pl.SharedReserve([])
    return [
        pl.ClientPrompts([(f"p-{c}-{i}", list(range(10, 10 + prompt_len))) for i in range(n_prompts)], reserve)
        for c in range(n_clients)
    ]


def _receive_times(log: pl.DraftLoopLog, rtt: float) -> list[float]:
    return [round(r.end_ms + rtt / 2.0, 6) for r in log.rounds]


# ---- 1. Server loop ----

def check_server_loop(mod: Any) -> None:
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0)
    draft = ClockDraft(clock, step_ms=10.0)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    watch = od.CollectionLog()
    log = mod.drafted_loop(target, draft, "server", 2, profile, _banks(1), 7,
                           lambda *_: None, clock, watch, end_ms=230.0, read_ms_fn=lambda p, v: 0.0)
    assert [(r.clock_start_ms, r.end_ms, r.committed) for r in log.rounds[:4]] == [
        (10.0, 50.0, 1),
        (50.0, 110.0, 3),
        (110.0, 170.0, 3),
        (190.0, 230.0, 1),
    ]
    assert _receive_times(log, 20.0)[:4] == [60.0, 120.0, 180.0, 240.0]
    assert log.rounds[0].drafted_answers == 0 and log.rounds[3].drafted_answers == 0


def test_server_loop() -> None:
    check_server_loop(pl)
    rejects(check_server_loop, altered(pl, ('draft_billed = 1 if placement == "server" else 0', "draft_billed = 0")))
    rejects(check_server_loop, altered(pl, ("if arrived_answers:\n                draft_items =",
                                            "if arrived_answers or arrived_questions:\n                draft_items =")))


# ---- 2. Client loop, first draft fits ----

def check_client_fits(mod: Any) -> None:
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    watch = od.CollectionLog()
    log = mod.drafted_loop(target, draft, "clients", 2, profile, _banks(1), 7,
                           lambda *_: None, clock, watch, end_ms=175.0, read_ms_fn=lambda p, v: 0.0)
    assert [(round(r.clock_start_ms, 6), round(r.end_ms, 6), r.drafts, r.committed) for r in log.rounds[:3]] == [
        (10.0, 50.0, 0, 1),
        (50.0, 90.0, 1, 2),
        (135.0, 175.0, 2, 3),
    ]
    assert _receive_times(log, 20.0)[:3] == [60.0, 100.0, 185.0]


def test_client_loop_first_draft_fits() -> None:
    check_client_fits(pl)
    rejects(check_client_fits, altered(pl, ('draft_billed = 1 if placement == "server" else 0', "draft_billed = 1")))
    rejects(check_client_fits, altered(
        pl,
        ("ready_time = max(clock, ans.sent_ms + ans.device_read_ms + think_ms + r_trip / 2.0)",
         "ready_time = ans.sent_ms + ans.device_read_ms + think_ms + r_trip / 2.0"),
        ("            if events[0][0] > clock:\n                clock = events[0][0]",
         "            if True:\n                clock = events[0][0]"),
    ))


# ---- 3. Client loop, first draft does not fit ----

def check_client_no_fit(mod: Any) -> None:
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=999)  # does not match 100
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    watch = od.CollectionLog()
    log = mod.drafted_loop(target, draft, "clients", 2, profile, _banks(1), 7,
                           lambda *_: None, clock, watch, end_ms=135.0, read_ms_fn=lambda p, v: 0.0)
    assert [(round(r.clock_start_ms, 6), round(r.end_ms, 6), r.drafts) for r in log.rounds[:2]] == [
        (10.0, 50.0, 0),
        (95.0, 135.0, 2),
    ]
    # Verify NEW drafts (not old [999, 1000]) were sent
    assert target.checks_seen[0][1] != [999, 1000] and len(target.checks_seen[0][1]) == 2


def test_client_loop_first_draft_does_not_fit() -> None:
    check_client_no_fit(pl)
    rejects(check_client_no_fit, altered(
        pl,
        ("ans.pending_drafts = None\n                            ready_time = max(clock + r_trip / 2.0",
         "ans.pending_drafts = list(ans.initial_drafts)\n                            ready_time = max(clock + r_trip / 2.0"),
    ))


# ---- 4. Client reads, first draft fits ----

def check_client_reads_fits(mod: Any) -> None:
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    watch = od.CollectionLog()
    log = mod.drafted_loop(target, draft, "clients", 2, profile, _banks(1), 7,
                           lambda *_: None, clock, watch, end_ms=105.0, read_ms_fn=lambda p, v: 30.0)
    assert [(round(r.clock_start_ms, 6), round(r.end_ms, 6)) for r in log.rounds[:2]] == [(10.0, 50.0), (65.0, 105.0)]


def test_client_reads_first_draft_fits() -> None:
    check_client_reads_fits(pl)
    rejects(check_client_reads_fits, altered(
        pl,
        ("ans.sent_ms + ans.device_read_ms + think_ms + r_trip / 2.0", "ans.sent_ms + think_ms + r_trip / 2.0"),
    ))


# ---- 5. Client reads, first draft does not fit ----

def check_client_reads_no_fit(mod: Any) -> None:
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    for read_val, want_start, want_end in ((100.0, 135.0, 175.0), (30.0, 95.0, 135.0)):
        clock = FakeClock()
        target = ClockTarget(clock, step_ms=40.0, first_token=100)
        draft = ClockDraft(clock, step_ms=10.0, first_draft=999)
        log = mod.drafted_loop(target, draft, "clients", 2, profile, _banks(1), 7,
                               lambda *_: None, clock, od.CollectionLog(), end_ms=250.0,
                               read_ms_fn=lambda p, v, rv=read_val: rv)
        assert (round(log.rounds[1].clock_start_ms, 6), round(log.rounds[1].end_ms, 6)) == (want_start, want_end)


def test_client_reads_first_draft_does_not_fit() -> None:
    check_client_reads_no_fit(pl)
    rejects(check_client_reads_no_fit, altered(
        pl,
        ("max(clock + r_trip / 2.0, ans.sent_ms + ans.device_read_ms) + think_ms + r_trip / 2.0",
         "max(clock + r_trip / 2.0, ans.sent_ms + ans.device_read_ms) + ans.device_read_ms + think_ms + r_trip / 2.0"),
    ))


# ---- 6. Read once ----

def check_read_once(mod: Any) -> None:
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    for read_val in (0.0, 30.0, 100.0):
        clock = FakeClock()
        target = ClockTarget(clock, step_ms=40.0, first_token=100)
        draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
        log = mod.drafted_loop(target, draft, "clients", 2, profile, _banks(1), 10,
                               lambda *_: None, clock, od.CollectionLog(), end_ms=300.0,
                               read_ms_fn=lambda p, v, rv=read_val: rv)
        # Round 1 is first check; Round 2 is second check of the same answer: always ready at round1.end_ms + 45
        assert log.rounds[2].clock_start_ms == pytest.approx(log.rounds[1].end_ms + 45.0)


def test_read_once() -> None:
    check_read_once(pl)
    rejects(check_read_once, altered(
        pl,
        ("ready_time = clock + r_trip + think_ms", "ready_time = clock + r_trip + think_ms + ans.device_read_ms"),
    ))


# ---- 7. Length of the reading ----

def check_reading_length(mod: Any) -> None:
    assert mod.device_read_ms(114, 147.0) == pytest.approx(221.6, abs=0.05)
    assert mod.device_read_ms(114, 78.9) == pytest.approx(412.8, abs=0.05)


def test_length_of_reading() -> None:
    check_reading_length(s19)
    rejects(check_reading_length, altered(s19, ("CLIENT_READ_FACTOR = 3.5", "CLIENT_READ_FACTOR = 3.0")))


# ---- 8. Together ----

def check_together(mod: Any) -> None:
    """Client 0 finishes reading at 50 and has a draft ready at 50; client 1 asks a new question at 50."""
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    # 2 clients: client 0 starts at 10 (limit 1 -> ends at 50 -> next question at 70). Instead, use limit 1 for client 1
    # so client 1 asks a new question at 70, while client 0 is ready at 70! Easier: server placement with 2 clients:
    # Client 0 limit=4: read at 10..50, check at 50..110 (ends, next question at 130).
    # Client 1 limit=10: read at 10..50, check at 50..110 (open, ready at 110), check at 110..170 (open).
    # Better: use 2 clients where client 0 finishes at 50 (limit=1), next question arrives at 50+20=70;
    # client 1 in clients placement with fix=5, v=100, read=0: first draft fits -> check 1 at 50..90 (3 tokens),
    # or limit=1 for client 0 with R=20, and custom read=35 for client 1 so client 1 check 1 arrives at 70!
    banks = _banks(2)
    # Prompt lengths: client 0 has len 1 (limit=1? no, shared limit=4):
    # Client 0: prompt len 8 -> read=0, fits -> check 1 at 50..90 (total 3), check 2 at 135..175 (total 4, ends), next Q at 195.
    # Easier: custom read_ms_fn returning 0 for len 8 (client 0) and 40 for len 9 (client 1), limit=1 on client 0? No, limit=2:
    # With limit=2, client 0 (len 8, read=0, fits): read 10..50 (1 tok), check 1 at 50..90 (2 toks -> DONE!), next Q at 90+20 = 110!
    # Client 1 (len 9, read=75, fits): read 10..50 (1 tok), check 1 ready at 0 + 75 + 25 + 10 = 110!
    # At clock=110 BOTH client 0's new question AND client 1's check arrive together -> ONE step of 40 ms!
    reserve = pl.SharedReserve([])
    banks = [
        pl.ClientPrompts([(f"c0-{i}", list(range(10, 18))) for i in range(10)], reserve),  # len 8
        pl.ClientPrompts([(f"c1-{i}", list(range(10, 19))) for i in range(10)], reserve),  # len 9
    ]
    log = mod.drafted_loop(target, draft, "clients", 2, profile, banks, 2,
                           lambda *_: None, clock, od.CollectionLog(), end_ms=150.0,
                           read_ms_fn=lambda p, v: 0.0 if p == 8 else 75.0)
    # Round 2 at clock=110 must have BOTH 1 new_question AND 1 checked in ONE step ending at 150.0
    r2 = log.rounds[2]
    assert (r2.clock_start_ms, r2.end_ms, r2.new_questions, r2.checked) == (110.0, 150.0, 1, 1)
    assert target.step_calls[2] == (1, 1)


def test_together() -> None:
    check_together(pl)
    # Mutant: split new_questions and checks into two separate target.step_all calls (two steps billed twice)
    mutant = altered(
        pl,
        ("            step_results = target.step_all(new_q_specs, check_specs)",
         "            step_results = {}\n"
         "            if new_q_specs:\n                step_results.update(target.step_all(new_q_specs, []))\n"
         "            if check_specs:\n                step_results.update(target.step_all([], check_specs))"),
    )
    rejects(check_together, mutant)


# ---- 9. Late question ----

def check_late_question(mod: Any) -> None:
    """Server: a question arriving at 70 (during round 1 which runs 50..110) enters round 2 (starting at 110)."""
    clock = FakeClock()
    # Client 0 finishes on reading step (Wait: we want client 0 to finish at 50 and send next Q at 70 while client 1 runs 50..110)
    # Use accept_override so client 0 finishes on round 1? Even simpler: 2 clients, limit=4, client 0 has EOS on reading step!
    class OneShortTarget(ClockTarget):
        def step_all(self, new_questions, checks):
            out = super().step_all(new_questions, checks)
            # Make client 0's first request (req_key == 0) end right on the reading step (clock=50), so its next Q arrives at 70!
            if 0 in out and self.counts.get(0) == 1:
                toks, txt, _, _, c = out[0]
                out[0] = (toks, txt, True, "stop", c)
                self.limits.pop(0, None)
            return out

    target = OneShortTarget(clock, step_ms=40.0)
    draft = ClockDraft(clock, step_ms=10.0)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    log = mod.drafted_loop(target, draft, "server", 2, profile, _banks(2), 7,
                           lambda *_: None, clock, od.CollectionLog(), end_ms=170.0, read_ms_fn=lambda p, v: 0.0)
    # Round 0 (10..50): both read; client 0 ends -> next Q at 70; client 1 open -> ready at 50.
    # Round 1 (50..110): client 1 checked ONLY (new_questions == 0); client 0's Q at 70 must NOT enter round 1!
    # Round 2 (110..170): client 0's Q enters round 2 alongside client 1's check!
    assert (log.rounds[1].clock_start_ms, log.rounds[1].new_questions, log.rounds[1].checked) == (50.0, 0, 1)
    assert (log.rounds[2].clock_start_ms, log.rounds[2].new_questions, log.rounds[2].checked) == (110.0, 1, 1)


def test_late_question() -> None:
    check_late_question(pl)
    mutant = altered(
        pl,
        ("        while events and events[0][0] <= clock:",
         "        while events and events[0][0] <= clock + 25.0:"),
    )
    rejects(check_late_question, mutant)


# ---- 10. Following ----

def check_following(mod: Any) -> None:
    """Check accepts 1 of 2 drafts: 2 tokens committed, draft model follows these 2 (refused draft not kept)."""
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, accept_override=lambda req, drafts: 1)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    log = mod.drafted_loop(target, draft, "server", 2, profile, _banks(1), 10,
                           lambda *_: None, clock, od.CollectionLog(), end_ms=170.0, read_ms_fn=lambda p, v: 0.0)
    # Round 0: read prompt (len 8) -> committed [100].
    # Round 1: draft from len 9 -> drafts [209, 210]; target accepts 1 (209) + correction 901 -> committed [209, 901].
    # Round 2: draft model MUST follow [..., 100, 209, 901] (len 11), NOT refused draft 210!
    ctx_round2 = draft.calls[1][0][1]
    assert len(ctx_round2) == 11 and ctx_round2[-2:] == [209, 901] and 210 not in ctx_round2[-2:]
    assert log.rounds[1].accepted == 1 and log.rounds[1].committed == 2


def test_following() -> None:
    check_following(pl)
    mutant = altered(
        pl,
        ("            ans.committed_ids.extend(tokens)",
         "            ans.committed_ids.extend(drafts_sent_by_req[req_id] if is_check else tokens)"),
    )
    rejects(check_following, mutant)


# ---- 11. Ordinary client ----

def check_ordinary_client(mod: Any) -> None:
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
    profile = s19.CLIENT_PROFILES["ordinary"]
    log = mod.drafted_loop(target, draft, "clients", 8, profile, _banks(1), 30,
                           lambda *_: None, clock, od.CollectionLog(), end_ms=500.0, read_ms_fn=lambda p, v: 0.0)
    # Round 1 is check 1; round 2 is check 2, back 34.6 + 12.5 + 1000*8/78.9 = 148.49556... (148.5 ms) after round 1 end
    gap = log.rounds[2].clock_start_ms - log.rounds[1].end_ms
    assert gap == pytest.approx(34.6 + 12.5 + 1000.0 * 8 / 78.9, abs=1e-6)
    assert gap == pytest.approx(148.5, abs=0.05)


def test_ordinary_client() -> None:
    check_ordinary_client(pl)
    rejects(check_ordinary_client, altered(pl, ("r_trip = profile.rtt_ms", "r_trip = 3.8")))


# ---- 12. Grouping ----

def check_grouping(mod: Any) -> None:
    """Clients: each answer is drafted exactly once for each check, whether or not it has arrived."""
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=999)  # first draft does not fit
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    # 2 clients with different read times (0 and 100) so their checks arrive at different times!
    reserve = pl.SharedReserve([])
    banks = [
        pl.ClientPrompts([(f"c0-{i}", list(range(10, 18))) for i in range(10)], reserve),  # len 8 -> read 0
        pl.ClientPrompts([(f"c1-{i}", list(range(10, 19))) for i in range(10)], reserve),  # len 9 -> read 100
    ]
    log = mod.drafted_loop(target, draft, "clients", 2, profile, banks, 20,
                           lambda *_: None, clock, od.CollectionLog(), end_ms=300.0,
                           read_ms_fn=lambda p, v: 0.0 if p == 8 else 100.0)
    # Round 0 (10..50): both read, both initial drafts failed -> client 0 ready at 95, client 1 ready at 135.
    # Round 1 (95..135): client 0 arrives -> BOTH client 0 AND client 1 (not yet arrived!) are drafted together!
    assert sorted(k for k, _ in draft.calls[1]) == [0, 1]
    # Count total draft calls per answer after initial prompt draft: must equal number of checks (or +1 if pending at end)
    post_init: dict[int, int] = {}
    for call in draft.calls[1:]:
        for k, _ in call:
            post_init[k] = post_init.get(k, 0) + 1
    for ans in log.answers:
        # Either drafted once per check, or drafted once extra for the pending check after end_ms
        assert ans.checks <= post_init.get(ans.req_id, 0) <= ans.checks + 1


def test_grouping() -> None:
    check_grouping(pl)
    # Mutant: draft only arrived_answers, every time (not unarrived answers)
    mutant = altered(
        pl,
        ("            for ans in active.values():\n",
         "            for ans in arrived_answers:\n"),
    )
    rejects(check_grouping, mutant)


# ---- 13. Cache not emptied ----

def check_cache_refusal(mod: Any, tmp_path: Path) -> None:
    clock = FakeClock()
    target = ClockTarget(clock)
    target.cache_ok = False
    draft = ClockDraft(clock)
    part_tokens = [(f"p-{i}", list(range(10, 20))) for i in range(s19.PART_SIZE)]
    arm_dir = tmp_path / "server4"
    probs, _, _ = mod.run_drafted_arm(
        arm_dir, "server4", target, draft, None, s19.CLIENT_PROFILES["kind"],
        part_tokens, 8, "7b", clock, True, end_ms=100.0,
    )
    assert any("prefix cache" in p for p in probs)
    assert target.step_calls == []  # arm did not start!
    assert (arm_dir / "check.txt").read_text().splitlines()[0] == "DRY RUN PROBLEM"


def test_cache_not_emptied(tmp_path: Path) -> None:
    check_cache_refusal(pl, tmp_path / "good")
    mutant = altered(pl, ("    if not target.reset_prefix_cache():", "    target.reset_prefix_cache()\n    if False:"))
    rejects(check_cache_refusal, mutant, tmp_path / "bad")


# ---- 14. Old block hashes (_forget_blocks last line) ----

def check_old_block_hashes(oa_mod: Any) -> None:
    """An open answer is cut back past a block border and goes on with other tokens; a new question then starts with the
    text of the old block: nothing is read from the old block, and its tokens equal those of a run with an empty cache."""
    found = open_answers_engine(oa_mod)
    prompt = make_prompts(1, 20, seed=41)[0]
    found.ask("a", prompt, 120, ignore_eos=True)
    toks = found.step({})["a"][0]
    # Advance past block border 32 (20 + 16 = 36 tokens total) so block [16..31] is hashed & cached
    for _ in range(15):
        toks += found.step({"a": []})["a"][0]
    old_prefix = prompt + toks[:14]  # 34 tokens -> covers full old blocks [0..15] and [16..31]!
    assert len(old_prefix) == 34

    # Cut back past block border 32 to length 24, replacing tokens [24..35] with different tokens!
    other = [stand_in.FIRST_WORD + (t + 7) % (stand_in.VOCABULARY - stand_in.FIRST_WORD) for t in toks[4:16]]
    found.follow("a", prompt + toks[:4] + other)
    # Run steps so block [16..31] is rewritten with the new tokens
    for _ in range(4):
        found.step({"a": []})

    # Now ask a NEW question starting with old_prefix (the text of the old, replaced block)
    truth = ordinary(old_prefix, 20, ignore_eos=True)
    found.ask("b", old_prefix, 20, ignore_eos=True)
    b_toks = found.step({})["b"][0]
    req_id = found.ids["b"]
    cached_b = found.scheduler.requests[req_id].num_cached_tokens
    for _ in range(19):
        b_toks += found.step({"b": []})["b"][0]

    # At most the unchanged first block (16 tokens) may be cached; NOTHING from the cut block [16..31] (would be 32)!
    assert cached_b <= 16, f"old block hash leaked: cached_b={cached_b}"
    assert b_toks == truth, "new question got wrong tokens from stale block hash"


def test_old_block_hashes() -> None:
    check_old_block_hashes(open_answer)
    mutant = altered(open_answer, ("        del cache.req_to_block_hashes[request.request_id][full:]\n", ""))
    rejects(check_old_block_hashes, mutant)


# ---- 15. Preemption ----

def check_preemption_detected(mod: Any, tmp_path: Path) -> None:
    clock = FakeClock()

    class PreemptTarget(ClockTarget):
        def step_all(self, new_questions, checks):
            self._preempted += 1
            return super().step_all(new_questions, checks)

    class SimpleTokenizer:
        def decode(self, tokens, skip_special_tokens=True):
            return " ".join(f"t{t}" for t in tokens)

    target = PreemptTarget(clock, step_ms=40.0)
    draft = ClockDraft(clock, step_ms=10.0)
    part_tokens = [(f"p-{i}", list(range(10, 20))) for i in range(s19.PART_SIZE)]
    probs, _, _ = mod.run_drafted_arm(
        tmp_path / "server4", "server4", target, draft, SimpleTokenizer(), s19.CLIENT_PROFILES["kind"],
        part_tokens, 8, "14b", clock, True, end_ms=200.0, window_ms=(0.0, 200.0),
    )
    assert any("preemption" in p for p in probs), probs


def test_preemption(tmp_path: Path) -> None:
    check_preemption_detected(pl, tmp_path / "good")
    mutant = altered(pl, ("    t_preempted = target_adapter.preempted() - t_preempt_before", "    t_preempted = 0"))
    rejects(check_preemption_detected, mutant, tmp_path / "bad")


# ---- 16. Arms rotation ----

def check_arms_rotation(mod: Any) -> None:
    # 5 arms at 16 clients: seed 5201 starts with server4, and over 5201..5205 each arm is first once
    assert mod.arms_for("open", 16, "kind", 5201)[0] == "server4"
    firsts = [mod.arms_for("open", 16, "kind", s)[0] for s in range(5201, 5206)]
    assert len(set(firsts)) == 5 and set(firsts) == {"none", "server4", "server8", "clients8", "clients12"}
    # Six arms ONLY at 8 and 64 kind clients
    assert len(mod.arms_for("open", 8, "kind", 5201)) == 6 and "clients4" in mod.arms_for("open", 8, "kind", 5201)
    assert len(mod.arms_for("open", 64, "kind", 5201)) == 6 and "clients4" in mod.arms_for("open", 64, "kind", 5201)
    assert len(mod.arms_for("open", 16, "kind", 5201)) == 5
    assert len(mod.arms_for("open", 32, "kind", 5201)) == 5
    assert len(mod.arms_for("open", 64, "ordinary", 5201)) == 5
    assert len(mod.arms_for("open", 8, "ordinary", 5201)) == 5


def test_arms_rotation() -> None:
    check_arms_rotation(s19)
    rejects(check_arms_rotation, altered(s19, ("    start = (seed - PILOT_SEED) % len(base)", "    start = 0")))


# ---- 17. Prompts pool and reserve ----

def check_prompts(mod: Any) -> None:
    test_items = [(f"t-{i}", [i]) for i in range(s19.POOL_TEST)]
    train_items = [(f"r-{i}", [i + 10000]) for i in range(s19.POOL_TRAIN)]
    pool = mod.shuffled_pool(test_items, train_items)
    parts = {s: mod.pool_part(test_items, train_items, s) for s in range(5200, 5206)}
    # Seed 5200 equals 5205
    assert parts[5200] == parts[5205]
    # 5 parts share no question
    all_ids = [sid for s in range(5201, 5206) for sid, _ in parts[s]]
    assert len(all_ids) == 5 * 1728 and len(set(all_ids)) == 5 * 1728
    # Seed 5202 client 0 starts at place 1728 of the shuffled pool
    assert parts[5202][0] == pool[1728]
    # Seed 5201, 64 clients, client 63 gets places 1386..1407, then reserve from 1408
    banks, _ = pl.make_client_prompts(parts[5201], 64)
    c63_own = [banks[63].take()[:2] for _ in range(22)]
    assert c63_own == pool[1386:1408]
    # Two clients running out at the same time get 1408 and 1409
    c0_own = [banks[0].take() for _ in range(22)]
    assert all(not r for _, _, r in c0_own)
    first_res = banks[63].take()
    second_res = banks[0].take()
    assert first_res[:2] == pool[1408] and first_res[2] is True
    assert second_res[:2] == pool[1409] and second_res[2] is True
    # 8 clients: K = 216
    banks8, res8 = pl.make_client_prompts(parts[5201], 8)
    assert len(banks8[0].own) == 216 and len(res8.items) == 0


def test_prompts_pool_and_reserve() -> None:
    check_prompts(s19)
    # Mutant: shuffle with seed of the run instead of 5200 -> parts overlap!
    mutant = altered(
        s19,
        ("def pool_part(test_items: Sequence, train_items: Sequence, seed: int) -> list:\n"
         '    """The 1,728 prompts for this seed."""\n'
         "    return shuffled_pool(test_items, train_items)[part_slice(seed)]",
         "def pool_part(test_items: Sequence, train_items: Sequence, seed: int) -> list:\n"
         "    pool = list(test_items) + list(train_items)\n"
         "    random.Random(seed).shuffle(pool)\n"
         "    return pool[part_slice(seed)]"),
    )
    rejects(check_prompts, mutant)


# ---- 18. Reserve in arm `none` ----

def check_reserve_in_none(use_dispenser: bool) -> None:
    """64 clients, client 5 asks 23 prompts in ordinary_decoding.closed_loop: last one is next of reserve, no duplicate sample_id."""
    part = [(f"q-{i}", [10, 11, 12]) for i in range(s19.PART_SIZE)]
    if use_dispenser:
        banks, _ = pl.make_client_prompts(part, 64)
    else:
        # Mutant: fixed list of s18 (wraps around at 22!)
        banks = [part[i * 22:(i + 1) * 22] for i in range(64)]

    clock = FakeClock()

    class FastEngine:
        max_num_seqs = 256
        max_num_batched_tokens = 8192
        end_token_ids = frozenset({2})

        def __init__(self) -> None:
            self.active: dict[str, int] = {}

        def add(self, req_id: str, token_ids: list[int], limit: int) -> None:
            self.active[req_id] = 0

        def step(self) -> list[tuple]:
            clock.advance(5.0)
            out = []
            for req_id in list(self.active):
                self.active.pop(req_id)
                out.append((req_id, [2], "", True, "stop", 0))
            return out

        def queue(self) -> tuple[int, int]:
            return len(self.active), 0

        def abort(self, req_ids: list[str]) -> None:
            for r in req_ids:
                self.active.pop(r, None)

    log = od.closed_loop(FastEngine(), [1.0] * 64, banks, 512, lambda *_: None, clock, od.CollectionLog(), end_ms=140.0)
    c5 = [a.sample_id for a in log.answers if a.client == 5]
    assert len(c5) >= 23
    # 23rd prompt (index 22) must be from the reserve (q-1408..), NOT a repeat of q-110!
    assert int(c5[22].split("-")[1]) >= 1408
    all_sids = [a.sample_id for a in log.answers]
    assert len(all_sids) == len(set(all_sids)), "a sample_id appeared twice in arm none"


def test_reserve_in_arm_none() -> None:
    check_reserve_in_none(True)
    rejects(check_reserve_in_none, False)


# ---- 19. One check for each target ----

def check_one_check_per_target(mod: Any, tmp_path: Path) -> None:
    acc = tmp_path / "accepted_check.txt"
    acc.write_text("target\tcheck\tnone\tdraft\n7b\topen\tsame_engine\topen_answers\n14b\ta\tsame_engine\topen_answers\n")
    lists = mod.job_lists(acc)
    pilot = {line.value("--target"): line.value("--check") for line in lists["pilot.txt"]}
    assert pilot == {"7b": "open", "14b": "a"}
    loop1 = {(line.value("--target"), line.value("--clients")): line.value("--check") for line in lists["loop_1.txt"]}
    assert all(v == "open" for (t, _), v in loop1.items() if t == "7b")
    assert all(v == "a" for (t, _), v in loop1.items() if t == "14b")
    assert lists["context_14b.txt"][0].value("--check") == "today"  # repair A runs under --check today in check_timing.py


def test_one_check_for_each_target(tmp_path: Path) -> None:
    check_one_check_per_target(s19, tmp_path)
    mutant = altered(s19, ('c14 = chosen.get("14b", "open")', "c14 = c7"))
    rejects(check_one_check_per_target, mutant, tmp_path)


# ---- 20. A pool of the wrong size ----

def check_wrong_pool_size(mod: Any, tmp_path: Path) -> None:
    loaded = []

    class BadPoolBench(pl.LoopBench):
        def __init__(self) -> None:
            self.target_name = "7b"
            self.check = "open"
            self.draft_mode = "open_answers"
            self.none_mode = "same_engine"
            self.draft_load_error = None

        def load_raw_splits(self):
            return [(f"t-{i}", f"q{i}") for i in range(1318)], [(f"r-{i}", f"p{i}") for i in range(7473)]

        def verify_part_sha256(self, seed, part):
            pass

        def load_target(self):
            loaded.append("target")
            raise AssertionError("target engine must not start when pool size is wrong")

    tmp_path.mkdir(parents=True, exist_ok=True)
    args = pl.build_parser().parse_args(["--target", "7b", "--clients", "8", "--seed", "5201",
                                         "--client", "kind", "--check", "open", "--out-dir", str(tmp_path), "--dry-run"])
    code = mod.run_placement_loop(args, tmp_path, BadPoolBench(), FakeClock())
    assert code == od.EXIT_PROBLEM and loaded == []
    assert "1318" in (tmp_path / "check.txt").read_text()


def test_pool_of_wrong_size(tmp_path: Path) -> None:
    check_wrong_pool_size(pl, tmp_path / "good")
    # Mutant: pool_part does not assert the count (bypassed in s19_common)
    s19_bad = altered(s19, ("    if len(test_items) != POOL_TEST:", "    if False:"),
                      ("    if len(pool) != POOL_TOTAL:", "    if False:"))
    pl_bad = altered(pl, ("import s19_common as s19", "import s19_common as s19"))
    pl_bad.s19 = s19_bad
    rejects(check_wrong_pool_size, pl_bad, tmp_path / "bad")


# ---- 21. Draft engine absent ----

def check_draft_absent(mod: Any, tmp_path: Path) -> None:
    clock = FakeClock()

    class NoDraftBench(pl.LoopBench):
        def __init__(self) -> None:
            self.target_name = "7b"
            self.check = "open"
            self.draft_mode = "open_answers"
            self.none_mode = "same_engine"
            self.target_model = "stand-in"
            self.target_folder = Path("stand-in")
            self.target_arguments = {}
            self.draft_model = ""
            self.draft_folder = Path(".")
            self.draft_arguments = {}
            self.draft_engine = None
            self.draft_adapter = None
            self.draft_load_error = None

        def load_raw_splits(self):
            return stand_in.loop_pool_splits()

        def verify_part_sha256(self, seed, part):
            pass

        def build(self, prompt):
            return [10, 11, 12, 13, 14]

        def load_target(self):
            class TinyEngine:
                max_num_seqs = 256
                max_num_batched_tokens = 8192
                kv_tokens = 10000
                end_token_ids = frozenset({2})
                arguments = {}

                def __init__(self):
                    self.active = {}

                def add(self, req_id, toks, limit):
                    self.active[req_id] = 0

                def step(self):
                    clock.advance(10.0)
                    out = []
                    for r in list(self.active):
                        self.active[r] += 1
                        done = self.active[r] >= 3
                        tok = 2 if done else 10
                        if done:
                            self.active.pop(r)
                        out.append((r, [tok], "" if done else "w0", done, "stop" if done else None, 0))
                    return out

                def queue(self):
                    return len(self.active), 0

                def abort(self, ids):
                    for r in ids:
                        self.active.pop(r, None)

            class TinyTok:
                def decode(self, toks, skip_special_tokens=True):
                    return "".join("w0" for t in toks if t != 2)

            self.target_engine = TinyEngine()
            self.target_adapter = types.SimpleNamespace(
                reset_prefix_cache=lambda: True, preempted=lambda: 0, unfinished=lambda: len(self.target_engine.active),
            )
            self.tokenizer = TinyTok()

        def load_draft(self):
            raise RuntimeError("HIP out of memory loading draft model")

    args = pl.build_parser().parse_args(["--target", "7b", "--clients", "16", "--seed", "5201",
                                         "--client", "kind", "--check", "open", "--out-dir", str(tmp_path), "--dry-run"])
    args.arms = "all"
    code = mod.run_placement_loop(args, tmp_path, NoDraftBench(), clock, end_ms=100.0, window_ms=(0.0, 100.0))
    assert code == 3
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert (tmp_path / "none/check.txt").read_text().splitlines()[0] == "DRY RUN OK"
    assert sorted(meta["missing_arms"]) == ["clients12", "clients8", "server4", "server8"]
    assert "draft engine did not load" in (tmp_path / "check.txt").read_text()


def test_draft_engine_absent(tmp_path: Path) -> None:
    check_draft_absent(pl, tmp_path / "good")
    mutant = altered(
        pl,
        ("        try:\n            bench.load_draft()\n        except Exception as exc:  # noqa: BLE001\n"
         "            traceback.print_exc()\n            bench.draft_load_error = od.last_line(exc)",
         "        bench.load_draft()"),
    )
    with pytest.raises(RuntimeError, match="HIP out of memory"):
        check_draft_absent(mutant, tmp_path / "bad")
    print("must fail, and failed: RuntimeError: HIP out of memory loading draft model")


# ---- 22. Time guard ----

def check_time_guard(mod: Any, tmp_path: Path) -> None:
    """Arms of 10 minutes and a limit of 40: the fourth does not start after 30 minutes, since 30 + 13 > 40."""
    wall = [0.0]

    def fake_wall() -> float:
        return wall[0]

    started: list[str] = []

    def fake_none(*args, **kwargs):
        started.append("none")
        wall[0] += 600.0  # 10 min
        (args[0]).mkdir(parents=True, exist_ok=True)
        s19.write_check(args[0], [], [], True)
        return [], [], {}

    def fake_drafted(*args, **kwargs):
        started.append(args[1])
        wall[0] += 600.0  # 10 min
        (args[0]).mkdir(parents=True, exist_ok=True)
        s19.write_check(args[0], [], [], True)
        return [], [], {}

    class StubBench(pl.LoopBench):
        def __init__(self):
            self.target_name = "7b"
            self.check = "open"
            self.draft_mode = "open_answers"
            self.none_mode = "same_engine"
            self.target_model = "m"
            self.target_folder = Path("m")
            self.target_arguments = {}
            self.draft_model = "d"
            self.draft_folder = Path("d")
            self.draft_arguments = {}
            self.target_engine = types.SimpleNamespace(max_num_seqs=256, max_num_batched_tokens=8192, kv_tokens=1000, end_token_ids={2})
            self.draft_engine = types.SimpleNamespace(kv_tokens=1000)
            self.target_adapter = object()
            self.draft_adapter = object()
            self.tokenizer = object()
            self.draft_load_error = None

        def load_raw_splits(self):
            return stand_in.loop_pool_splits()

        def verify_part_sha256(self, seed, part):
            pass

        def build(self, prompt):
            return [10, 11]

        def load_target(self):
            pass

        def load_draft(self):
            pass

    old_none, old_drafted = mod.run_none_arm, mod.run_drafted_arm
    mod.run_none_arm, mod.run_drafted_arm = fake_none, fake_drafted
    try:
        args = pl.build_parser().parse_args(["--target", "7b", "--clients", "16", "--seed", "5201",
                                             "--client", "kind", "--check", "open", "--minutes", "40",
                                             "--out-dir", str(tmp_path), "--dry-run"])
        args.arms = "all"
        code = mod.run_placement_loop(args, tmp_path, StubBench(), FakeClock(), wall_clock=fake_wall, process_start_s=0.0)
    finally:
        mod.run_none_arm, mod.run_drafted_arm = old_none, old_drafted

    assert code == 3
    assert len(started) == 3, f"expected 3 arms before guard tripped, got {started}"
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert len(meta["missing_arms"]) == 2
    assert "missing arm" in (tmp_path / "check.txt").read_text()


def test_time_guard(tmp_path: Path) -> None:
    check_time_guard(pl, tmp_path / "good")
    mutant = altered(pl, ("    return elapsed_s + 1.3 * longest_arm_s > limit_minutes * 60.0", "    return False"))
    rejects(check_time_guard, mutant, tmp_path / "bad")


# ---- 23. Repair A ----

def check_repair_a(mod: Any, monkeypatch: Any) -> None:
    """--check a gives the same tokens as --check today in the stand-in, and all scores come from one batch."""
    untouched_vllm()
    model_path = str(stand_in.model_folder(MODELS, 0, False))
    config = od.read_config()
    bench = mod._TodayLoopBench("7b", model_path, Path(model_path), 1, 0.70, config)
    try:
        today_adapter = mod.TodayTargetAdapter(bench, batched=False)
        a_adapter = mod.TodayTargetAdapter(bench, batched=True)
        today_adapter.set_drafts(4)

        prompts = make_prompts(3, 24, seed=7)
        drafts = [[stand_in.FIRST_WORD + i for i in range(4)] for _ in range(3)]
        checks = [(i, p, d, 50) for i, (p, d) in enumerate(zip(prompts, drafts))]

        # Run today
        today_adapter.reset_prefix_cache()
        out_today = today_adapter.step_all([], checks)

        # Track calls to batched_scores.prompt_scores during --check a
        score_calls = []
        orig_prompt_scores = batched_scores.prompt_scores

        def spy_prompt_scores(runner, hidden, output):
            score_calls.append(len(runner.input_batch.num_prompt_logprobs))
            return orig_prompt_scores(runner, hidden, output)

        monkeypatch.setattr(batched_scores, "prompt_scores", spy_prompt_scores)
        a_adapter.reset_prefix_cache()
        out_a = a_adapter.step_all([], checks)

        assert {k: v[0] for k, v in out_a.items()} == {k: v[0] for k, v in out_today.items()}
        # All 3 requests scored in ONE batched call!
        assert score_calls == [3], f"expected one batched call of 3 requests, got {score_calls}"
    finally:
        untouched_vllm()


def test_repair_a(monkeypatch: Any) -> None:
    check_repair_a(pl, monkeypatch)
    # Mutant: run OpenTargetAdapter / batched=False under the name a
    mutant = altered(pl, ("        if self.batched:\n            self._scores.on()", "        if False:\n            self._scores.on()"))
    rejects(check_repair_a, mutant, monkeypatch)


# ---- 24. Today's check ----

def check_today_protocol(mod: Any) -> None:
    """--check today with one client: same clock as today's protocol, first check reads prompt and drafts together."""
    clock = FakeClock()
    target = ClockTarget(clock, step_ms=40.0, first_token=100)
    draft = ClockDraft(clock, step_ms=10.0, first_draft=100)
    profile = s19.ClientProfile("test", rtt_ms=20.0, speed=100.0, fix_ms=5.0)
    # With read=30, fix=5, g=2, v=100 (think=25), R=20:
    # First check arrives at 0 + 30 + 25 + 10 = 65, reads prompt + 2 drafts together -> ends at 105 (3 tokens), NO reading step!
    # Second check arrives at 105 + 20 + 25 = 150 -> ends at 190 (3 tokens)!
    log = mod.drafted_loop(target, draft, "clients", 2, profile, _banks(1), 7,
                           lambda *_: None, clock, od.CollectionLog(), end_ms=190.0,
                           today_protocol=True, read_ms_fn=lambda p, v: 30.0)
    assert [(r.clock_start_ms, r.end_ms, r.drafts, r.checked, r.committed) for r in log.rounds[:2]] == [
        (65.0, 105.0, 2, 1, 3),
        (150.0, 190.0, 2, 1, 3),
    ]
    assert target.step_calls[0] == (0, 1)  # no separate reading step!


def test_today_check() -> None:
    check_today_protocol(pl)
    # Mutant: reading step added even when today_protocol is True
    mutant = altered(pl, ("    if today_protocol:\n        for client in range(n_clients):",
                          "    if False:\n        for client in range(n_clients):"))
    rejects(check_today_protocol, mutant)


# ---- 25. Expected value of a whole dry run vs (S1) and (S2), and read sensitivity ----

def _x_s1(n: int, g: int, t_d: float, d: float, phi: float, length: float, rtt: float) -> float:
    k = (length - 1.0) / phi
    q = n / (1.0 + k)
    c = 21.0 + (n - q) * (0.26 + 0.115 * (g + 1))
    round_ms = g * t_d + c + q * d
    return 1000.0 * length / (rtt + round_ms * (1.5 + k))


def _x_s2(n: int, g: int, v: float, rtt: float, fix: float, d: float, phi: float, length: float, prompt_len: float,
          read_factor: float | None = 3.5) -> float:
    read = 1000.0 * prompt_len / (read_factor * v) if read_factor else 0.0
    p = rtt + fix + 1000.0 * g / v + read * phi / length
    def t(b: float) -> float:
        return (21.0 + b * (0.26 + 0.115 * (g + 1))) + b * d * phi / length
    if n * t(1.0) / (p + 1.5 * t(1.0)) < 1.0:
        u = n * t(1.0) / (p + 1.5 * t(1.0))
        return 1000.0 * phi / (p + t(1.0) * (1.0 + u / 2.0))
    lo, hi = 1.0, float(n)
    for _ in range(100):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if n * t(mid) > mid * (p + 1.5 * t(mid)) else (lo, mid)
    return 1000.0 * phi / (p + 1.5 * t(lo))


def _goodput_per_client(folder: Path, arm: str, rtt: float) -> tuple[float, float, float]:
    """Returns (goodput / N, mean_answer_length, mean_prompt_tokens) from written CSV files."""
    if arm == "none":
        with gzip.open(folder / "none/steps.csv.gz", "rt", encoding="utf-8") as fh:
            ends = [float(r["clock_start_ms"]) + float(r["add_ms"]) + float(r["engine_ms"]) + float(r["stream_ms"])
                    for r in csv.DictReader(fh)]
    else:
        with gzip.open(folder / arm / "rounds.csv.gz", "rt", encoding="utf-8") as fh:
            ends = []
            for r in csv.DictReader(fh):
                draft_ms = (float(r["follow_ms"]) + float(r["draft_first_ms"]) + float(r["draft_rest_ms"])) if int(r["draft_billed"]) else 0.0
                ends.append(float(r["clock_start_ms"]) + draft_ms + float(r["step_ms"]) + float(r["stream_ms"]))
    counts: dict[int, int] = {}
    with gzip.open(folder / arm / "tokens.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            recv = ends[int(r["step"])] + rtt / 2.0
            if 30_000.0 < recv <= 150_000.0:
                cid = int(r["client_id"])
                counts[cid] = counts.get(cid, 0) + 1
    lengths, p_lens = [], []
    with gzip.open(folder / arm / "answers.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p_lens.append(int(r["prompt_tokens"]))
            if r["reason"] != "open":
                lengths.append(int(r["tokens"]))
    n = len(counts)
    goodput_per_n = sum(counts.values()) / (120.0 * n)
    return goodput_per_n, sum(lengths) / len(lengths), sum(p_lens) / len(p_lens)


def test_expected_value_whole_dry_run_and_read_sensitivity(tmp_path: Path, monkeypatch: Any) -> None:
    """Expected value of a whole dry run vs (S1) within 3% and (S2) within 10%, plus two runs differing only in read."""
    untouched_vllm()
    import numpy as np

    def desk_step_cost(batch: Any, is_draft: bool) -> float:
        if is_draft:
            return 10.0
        q_lens = np.diff(batch.starts)
        q = int(np.sum(q_lens >= 32))
        b_chk = int(np.sum((q_lens >= 2) & (q_lens < 32)))
        pos_chk = int(np.sum(q_lens[(q_lens >= 2) & (q_lens < 32)]))
        m_ord = int(np.sum(q_lens == 1))
        if b_chk > 0:
            return 21.0 + 0.26 * b_chk + 0.115 * pos_chk + 13.0 * q
        if m_ord > 0:
            return 23.0 + 0.115 * m_ord + 13.0 * q
        return 21.0 + 13.0 * q

    monkeypatch.setattr(stand_in.CLOCK, "step_cost", desk_step_cost)
    monkeypatch.setattr(stand_in.CLOCK, "layer_ms", 0.0)

    args = pl.build_parser().parse_args([
        "--target", "7b", "--clients", "8", "--seed", "5201", "--client", "kind", "--check", "open",
        "--out-dir", str(tmp_path / "run_with_read"), "--dry-run",
    ])
    args.draft_mode, args.none_mode, args.arms = "open_answers", "same_engine", "all"

    # Build stand-in bench with draft_differs=0 (100% draft acceptance -> phi = 9!)
    bench = stand_in.load_loop(args, draft_differs=0, set_clock=False)
    bench.load_target()
    bench.load_draft()
    test_items, train_items = bench.load_raw_splits()
    part_raw = s19.pool_part(test_items, train_items, args.seed)
    part_tokens = [(sid, bench.build(text)) for sid, text in part_raw]
    profile = s19.CLIENT_PROFILES["kind"]

    def run_three(out_dir: Path, read_fn: Any) -> dict[str, tuple[float, float, float]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        stand_in.CLOCK.now = 0.0
        p_n, _, _ = pl.run_none_arm(
            out_dir / "none", bench.target_engine, bench.target_adapter, bench.draft_adapter,
            bench.tokenizer, profile, part_tokens, 8, stand_in.CLOCK, True, {"dry_run": True},
        )
        assert p_n == [], p_n
        stand_in.CLOCK.now = 0.0
        p_s, _, _ = pl.run_drafted_arm(
            out_dir / "server8", "server8", bench.target_adapter, bench.draft_adapter,
            bench.tokenizer, profile, part_tokens, 8, "14b", stand_in.CLOCK, True, read_ms_fn=read_fn,
        )
        assert p_s == [], p_s
        stand_in.CLOCK.now = 0.0
        p_c, _, _ = pl.run_drafted_arm(
            out_dir / "clients8", "clients8", bench.target_adapter, bench.draft_adapter,
            bench.tokenizer, profile, part_tokens, 8, "14b", stand_in.CLOCK, True, read_ms_fn=read_fn,
        )
        assert p_c == [], p_c
        return {arm: _goodput_per_client(out_dir, arm, profile.rtt_ms) for arm in ("none", "server8", "clients8")}

    with_read = run_three(tmp_path / "with_read", s19.device_read_ms)
    no_read = run_three(tmp_path / "no_read", lambda p, v: 0.0)

    # 1. server8 within 3% of (S1) with phi=9, d=13, mean length L of stand-in answers
    rate_s, mean_len_s, _ = with_read["server8"]
    pred_s1 = _x_s1(8, 8, 10.0, 13.0, 9.0, mean_len_s, profile.rtt_ms)
    err_s1 = abs(rate_s - pred_s1) / pred_s1
    assert err_s1 <= 0.03, f"server8 {rate_s:.3f} vs (S1) {pred_s1:.3f} (err {err_s1:.2%}, L={mean_len_s:.1f})"

    # 2. clients8 within 10% of (S2)
    rate_c, mean_len_c, mean_p_c = with_read["clients8"]
    pred_s2 = _x_s2(8, 8, profile.speed, profile.rtt_ms, profile.fix_ms, 13.0, 9.0, mean_len_c, mean_p_c, 3.5)
    err_s2 = abs(rate_c - pred_s2) / pred_s2
    assert err_s2 <= 0.10, f"clients8 {rate_c:.3f} vs (S2) {pred_s2:.3f} (err {err_s2:.2%}, L={mean_len_c:.1f}, P={mean_p_c:.1f})"

    # 3. Two dry runs differing only in read: clients rate differs, none and server8 rates are equal!
    print(f"dry run expected value: server8={rate_s:.3f} vs S1={pred_s1:.3f} ({err_s1:.2%}); "
          f"clients8={rate_c:.3f} vs S2={pred_s2:.3f} ({err_s2:.2%}); "
          f"no_read: none={no_read['none'][0]:.3f} server8={no_read['server8'][0]:.3f} clients8={no_read['clients8'][0]:.3f}")
    assert with_read["none"][0] == no_read["none"][0]
    assert with_read["server8"][0] == no_read["server8"][0]
    assert with_read["clients8"][0] < no_read["clients8"][0]


# ---- 26. B2: K3 own_process plain engine (including 32B TP=2), engine shutdown, and non-null meta.json ----

def test_k3_own_process_plain_engine_shutdown_and_meta(tmp_path: Path, monkeypatch: Any) -> None:
    """--only-none uses a plain untouched LLM (works on 32B TP=2 without batched_scores.runner_of),
    deferred_own_none calls _shutdown_engine on both draft and target before spawning subprocess,
    and meta.json preserves non-null engine fields."""
    # Part 1: --only-none calls load_plain_target (not load_target) and works with tensor_parallel_size=2 (32B)
    llm_calls = []

    class FakePlainLLM:
        def __init__(self, **kwargs):
            llm_calls.append(kwargs)
            self.llm_engine = types.SimpleNamespace(
                vllm_config=types.SimpleNamespace(
                    scheduler_config=types.SimpleNamespace(max_num_seqs=256, max_num_batched_tokens=8192),
                    cache_config=types.SimpleNamespace(num_gpu_blocks=1000, block_size=16),
                ),
                processor=types.SimpleNamespace(generation_config_fields={"eos_token_id": [2, 3]}),
                engine_core=types.SimpleNamespace(
                    engine_core=types.SimpleNamespace(
                        scheduler=types.SimpleNamespace(
                            running=[], waiting=[],
                            reset_prefix_cache=lambda: True,
                            get_num_unfinished_requests=lambda: 0,
                            schedule=lambda: None,
                        )
                    )
                ),
            )

        def get_tokenizer(self):
            return types.SimpleNamespace(eos_token_id=2)

    import vllm

    monkeypatch.setattr(vllm, "LLM", FakePlainLLM)
    bench32 = pl.LoopBench("32b", "open", "open_answers", "own_process")
    bench32.target_spec = s19.sc.Target(("fake/32b",), 2, 0.80)
    monkeypatch.setattr(bench32, "found", lambda models: ("fake/32b", Path("fake-32b")))
    bench32.load_plain_target()
    assert len(llm_calls) == 1
    assert llm_calls[0]["tensor_parallel_size"] == 2
    assert "scheduler_cls" not in llm_calls[0] and "speculative_config" not in llm_calls[0]
    assert isinstance(bench32.target_adapter, pl.PlainTargetAdapter)
    assert bench32.target_adapter.end_token_ids == frozenset({2, 3})

    # Part 2: deferred_own_none shuts down draft + target BEFORE spawning _run_own_process_none and preserves engine_meta
    events: list[str] = []
    shutdown_targets: list[str] = []

    def spy_shutdown(llm):
        if llm is not None:
            shutdown_targets.append(llm)
            events.append(f"shutdown:{llm}")

    def fake_own_proc(args, folder):
        events.append("spawn_none")
        (folder / "none").mkdir(parents=True, exist_ok=True)
        s19.write_check(folder / "none", [], [], True)
        return [], [], {}

    def fake_drafted(arm_dir, arm, *a, **kw):
        events.append(f"arm:{arm}")
        arm_dir.mkdir(parents=True, exist_ok=True)
        s19.write_check(arm_dir, [], [], True)
        return [], [], {}

    class OwnProcBench(pl.LoopBench):
        def __init__(self):
            self.target_name = "32b"
            self.check = "open"
            self.draft_mode = "open_answers"
            self.none_mode = "own_process"
            self.target_model = "32b-model"
            self.target_folder = Path("32b-folder")
            self.target_arguments = {"tensor_parallel_size": 2}
            self.draft_model = "1.5b-model"
            self.draft_folder = Path("1.5b-folder")
            self.draft_arguments = {"tensor_parallel_size": 1}
            self.target_llm = "TARGET_LLM"
            self.draft_llm = "DRAFT_LLM"
            self._today_bench = None
            self.target_engine = types.SimpleNamespace(max_num_seqs=256, max_num_batched_tokens=8192, kv_tokens=64000, end_token_ids={2})
            self.draft_engine = types.SimpleNamespace(kv_tokens=32000)
            self.target_adapter = object()
            self.draft_adapter = object()
            self.tokenizer = object()
            self.draft_load_error = None

        def load_raw_splits(self):
            return stand_in.loop_pool_splits()

        def verify_part_sha256(self, seed, part):
            pass

        def build(self, prompt):
            return [10, 11]

        def load_target(self):
            pass

        def load_draft(self):
            pass

    monkeypatch.setattr(pl, "_shutdown_engine", spy_shutdown)
    monkeypatch.setattr(pl, "_run_own_process_none", fake_own_proc)
    monkeypatch.setattr(pl, "run_drafted_arm", fake_drafted)

    out_dir = tmp_path / "own_proc_run"
    out_dir.mkdir()
    # Seed 5201 -> arms[0] == "server4" != "none", so deferred_own_none triggers!
    args = pl.build_parser().parse_args([
        "--target", "32b", "--clients", "16", "--seed", "5201", "--client", "kind", "--check", "open",
        "--out-dir", str(out_dir), "--dry-run",
    ])
    args.arms = "all"
    code = pl.run_placement_loop(args, out_dir, OwnProcBench(), FakeClock())
    assert code == 0
    assert shutdown_targets == ["DRAFT_LLM", "TARGET_LLM"]
    assert events.index("shutdown:DRAFT_LLM") < events.index("spawn_none")
    assert events.index("shutdown:TARGET_LLM") < events.index("spawn_none")
    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["target_max_num_seqs"] == 256
    assert meta["target_max_num_batched_tokens"] == 8192
    assert meta["target_kv_tokens"] == 64000
    assert meta["draft_kv_tokens"] == 32000


# ---- 27. B3: Chunked prefill in OpenDraftAdapter and NewRequestsDraftAdapter ----

def test_chunked_prefill_in_draft_adapters() -> None:
    """Chunked prefill across multiple engine steps must NOT trigger draft_steps != drafts or overshoot limit."""
    # Part 1: Deterministic 3-chunk prefill mock (first 2 steps emit tokens for subset only; step 3 finishes last chunk)
    clock = FakeClock()

    class ChunkedAnswers:
        def __init__(self) -> None:
            self.ids: dict[int, str] = {}
            self.limits: dict[int, int] = {}
            self.emitted: dict[int, int] = {}
            self.prefill_done: dict[int, int] = {}  # key -> step number at which prefill finishes
            self.step_num = 0
            self.preempted = 0
            self.scheduler = types.SimpleNamespace(get_num_unfinished_requests=lambda: len(self.ids))

        @property
        def open(self) -> list[int]:
            return list(self.ids)

        def ask(self, key: int, context: list[int], limit: int, **kwargs: Any) -> None:
            self.ids[key] = f"r-{key}"
            self.limits[key] = limit
            self.emitted[key] = 0
            # Keys 0..1 finish prefill at step 1, keys 2..3 at step 2, keys 4..5 at step 3 (3 prefill chunks!)
            self.prefill_done[key] = 1 + (key // 2)

        def follow(self, key: int, context: list[int]) -> None:
            self.emitted[key] = 0
            self.prefill_done[key] = 1 + (key // 2)

        def step(self, released: dict[int, Any]) -> dict[int, tuple[list[int], bool, str | None]]:
            self.step_num += 1
            clock.advance(10.0)
            out = {}
            for key in list(released):
                if self.step_num >= self.prefill_done[key]:
                    self.emitted[key] += 1
                    assert self.emitted[key] <= self.limits[key], f"key {key} exceeded limit {self.limits[key]}"
                    out[key] = ([100 + key * 10 + self.emitted[key]], False, None)
            return out

        def close(self, key: int) -> None:
            self.ids.pop(key, None)

    for adapter_cls in (pl.OpenDraftAdapter, pl.NewRequestsDraftAdapter):
        clock.now = 0.0
        ans = ChunkedAnswers()
        adapter = adapter_cls(ans)
        items = [(k, list(range(10, 150))) for k in range(6)]
        drafts_out, follow_ms, first_ms, rest_ms, draft_steps = adapter.draft_round(items, 4, clock)
        assert draft_steps == 4, f"{adapter_cls.__name__}: got draft_steps={draft_steps}, expected 4"
        assert all(len(drafts_out[k]) == 4 for k in range(6))
        # All 3 prefill steps (30 ms) billed in draft_first_ms, remaining 3 decode steps (30 ms) in draft_rest_ms!
        assert first_ms == pytest.approx(30.0)
        assert rest_ms == pytest.approx(30.0)

    # Part 2: Live vLLM 0.9.1 reproduction: 64 contexts of 140 tokens = 8,960 > max_num_batched_tokens (8,192)
    untouched_vllm()
    draft_ans = open_answers_engine(open_answer, compare=False, enable_prefix_caching=False, max_model_len=4096)
    items64 = [(k, [stand_in.FIRST_WORD + (k + j) % 500 for j in range(140)]) for k in range(64)]
    for adapter_cls in (pl.OpenDraftAdapter, pl.NewRequestsDraftAdapter):
        adapter = adapter_cls(draft_ans)
        drafts_out, _, first_ms, rest_ms, draft_steps = adapter.draft_round(items64, 8, stand_in.CLOCK)
        assert draft_steps == 8, f"{adapter_cls.__name__} real vLLM chunked prefill: draft_steps={draft_steps}"
        assert all(len(drafts_out[k]) == 8 for k in range(64))
        adapter.close(list(range(64)))
        assert adapter.unfinished() == 0


# ---- 28. Non-blocking: TodayTargetAdapter honors all end_token_ids (including generation_config.eos_token_id) ----

def test_today_target_adapter_stops_on_all_end_token_ids() -> None:
    """TodayTargetAdapter truncates and marks finished when any token in engine.end_token_ids appears."""
    from edge_specsim.models import VerificationResult

    class StubTok:
        def decode(self, toks, skip_special_tokens=True):
            return " ".join(f"t{t}" for t in toks if t not in (151645, 151643))

    stub_llm = types.SimpleNamespace(generate=lambda *a, **kw: [])
    stub_verifier = types.SimpleNamespace(
        llm=stub_llm,
        verify_batch_sync=lambda reqs: [
            VerificationResult(
                accepted_length=2, committed_token_ids=[10, 151643, 20], committed_text="t10 t20",
                target_latency_ms=1.0, target_logprobs=[], acceptance_probabilities=[],
                target_greedy_token_ids=[], reached_eos=False, finish_reason=None,
                correction_token_id=None, bonus_token_id=None,
            )
        ],
    )
    stub_sched = types.SimpleNamespace(running=[], waiting=[], reset_prefix_cache=lambda: True,
                                       get_num_unfinished_requests=lambda: 0, schedule=lambda: None)
    stub_bench = types.SimpleNamespace(
        verifier=stub_verifier,
        engine=types.SimpleNamespace(_scheduler=stub_sched, end_token_ids=frozenset({151645, 151643})),
        tokenizer=StubTok(),
        scores=types.SimpleNamespace(on=lambda: None, off=lambda: None),
        set_tail=lambda t: None,
    )
    adapter = pl.TodayTargetAdapter(stub_bench, batched=False)
    out = adapter.step_all([], [(0, [1, 2], [10, 151643], 50)])
    tokens, _, finished, reason, _ = out[0]
    assert tokens == [10, 151643] and finished is True and reason == "stop"

