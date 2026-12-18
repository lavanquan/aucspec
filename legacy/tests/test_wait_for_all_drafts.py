"""verification_batching.wait_for_all_drafts: with false, a batch starts as soon as max_batch_size requests can be served;
with true, it waits at every queue length until no client commits or drafts."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
import types

import pytest

if importlib.util.find_spec("torch") is None and "edge_specsim.target_client" not in sys.modules:
    _stub = types.ModuleType("edge_specsim.target_client")
    _stub.VLLMCandidateVerifier = object
    sys.modules["edge_specsim.target_client"] = _stub

from edge_specsim.models import DraftResult, VerificationResult  # noqa: E402
from edge_specsim.verification_batcher import VerificationBatcher, wait_for_all_drafts_setting  # noqa: E402
from edge_specsim.verification_queue import VerificationRequest  # noqa: E402

LIMIT = 32
WAITING = {"causal_batching": True, "causal_release_bound": True, "dispatch_mode": "continuous"}


class _Target:
    def verify_batch_sync(self, payload):
        return [VerificationResult(accepted_length=0, committed_token_ids=[1], committed_text="",
                                   target_latency_ms=100.0 / len(payload)) for _ in payload]


def _draft(cid):
    return DraftResult(client_id=cid, token_ids=[5, 6, 7, 8], draft_logprobs=[], text="", latency_ms=0.0, worker_id=0)


def _batcher(wait: bool, **kwargs) -> VerificationBatcher:
    batcher = VerificationBatcher(_Target(), max_batch_size=LIMIT, batch_wait_ms=150.0, verify_token_budget=100,
                                  service_time_model="batch_wall", **kwargs)
    batcher.dispatch_mode, batcher.causal_release_bound, batcher.wait_for_all_drafts = "continuous", True, wait
    return batcher


# --- the setting ---------------------------------------------------------------

def test_setting_is_off_by_default_and_read_as_given():
    assert wait_for_all_drafts_setting({}) is False
    assert VerificationBatcher(None).wait_for_all_drafts is False
    assert wait_for_all_drafts_setting({"wait_for_all_drafts": False}) is False
    assert wait_for_all_drafts_setting({**WAITING, "wait_for_all_drafts": True}) is True


@pytest.mark.parametrize("value", ["true", "false", "yes", 1, 0, 1.0, None, [True]])
def test_a_value_that_is_not_true_or_false_stops_the_run(value):
    with pytest.raises(ValueError, match="wait_for_all_drafts must be true or false"):
        wait_for_all_drafts_setting({**WAITING, "wait_for_all_drafts": value})


@pytest.mark.parametrize("key, value", [("causal_batching", False), ("causal_release_bound", False), ("dispatch_mode", "window")])
def test_true_needs_the_settings_that_make_the_batcher_wait(key, value):
    for batching in ({**WAITING, key: value}, {k: v for k, v in WAITING.items() if k != key}):
        with pytest.raises(ValueError, match=f"requires {key}"):
            wait_for_all_drafts_setting({**batching, "wait_for_all_drafts": True})
        assert wait_for_all_drafts_setting({**batching, "wait_for_all_drafts": False}) is False


# --- the gate ------------------------------------------------------------------

def _waiting(batcher, count, arrival=0.0):
    batcher.server_queue.extend([VerificationRequest(
        client_id=i, arrival_time=arrival + i, gamma=4, candidate_token_ids=[7] * 4, weight=1.0, deadline=None,
        expected_acceptance_rate=0.5, expected_acceptance_profile=[], context_token_ids=[1], draft=None,
        remaining_tokens=96, future=None) for i in range(count)])


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("count", [1, 31, 32, 33, 63])
def test_gate_by_queue_length(wait, count):
    """One client of the last batch has not sent its next request. With the default the gate opens at 32 waiting requests."""
    batcher = _batcher(wait)
    batcher.arrival_lower_bound = lambda: float("inf")
    batcher.server_available_at_ms = 1000.0
    _waiting(batcher, count)
    batcher._released_bound[99] = 1000.0
    assert batcher._causally_blocked() is (wait or count < LIMIT)
    batcher._released_bound.clear()
    assert batcher._causally_blocked() is False   # nobody is missing: the gate is open in both cases
    batcher.arrival_lower_bound = lambda: 500.0   # a client that was never served still drafts
    assert batcher._causally_blocked() is (wait or count < LIMIT)
    batcher.arrival_lower_bound = lambda: 1000.5  # its request cannot arrive before the verifier is free
    assert batcher._causally_blocked() is False


@pytest.mark.parametrize("wait", [False, True])
def test_gate_is_not_opened_by_rounding(wait):
    """In floating point, arrival + (free - arrival) can be below free, the bound of the clients of the last batch. The guard
    against it belongs to the setting: with false the gate opens here, as it did before the setting existed."""
    arrival, free = 612.3582673871225, 2045.9179513327915
    assert arrival + (free - arrival) < free
    batcher = _batcher(wait)
    batcher.arrival_lower_bound = lambda: float("inf")
    batcher.server_available_at_ms = free
    _waiting(batcher, 1, arrival)
    batcher._released_bound[99] = free
    assert batcher._causally_blocked() is wait


# --- whole batches: no deadlock, no change of the virtual time ---------------------

def _second_batch(wait: bool, outcome: str, delay_s: float = 0.03, clients: int = 60):
    """All clients send one request, and the clients of the first batch are released. 40 requests stay in the queue. Half of the
    released clients send the next request at once. The others first draft for delay_s of wall time and then end as outcome
    says: 'submit', 'exit' (the client ends its run), or 'close' (the batcher is closed while they draft). Returns the
    metadata of every request by (client, round)."""
    async def go():
        batcher = _batcher(wait)
        waiting, done, out = set(), set(), {}
        batcher.arrival_lower_bound = lambda: 0.0 if len(waiting | done) < clients and not out else float("inf")
        batcher.clients_at_work = lambda: [i for i in range(clients) if i not in waiting and i not in done]
        await batcher.start()

        async def client(i):
            arrival = 10.0 + i / 100
            for round_id in range(2):
                waiting.add(i)
                meta, _ = await batcher.submit(i, [1, 2], _draft(i), 10, server_arrival_ms=arrival)
                waiting.discard(i)
                out[i, round_id] = meta
                if meta.batch_id > 1:
                    break
                arrival = meta.verify_finish_ms + 1.0 + i / 100
                if i % 2 and meta.batch_id == 1:
                    await asyncio.sleep(delay_s)
                    if outcome == "exit":
                        break
                    if outcome == "close":
                        await batcher.queue.put(None)
                        break
            done.add(i)
            if outcome != "close" or not i % 2:
                batcher.client_exited(i)

        await asyncio.gather(*(client(i) for i in range(clients)))
        await batcher.close()
        return out

    return asyncio.run(asyncio.wait_for(go(), timeout=20.0))


def _batches(out):
    return {meta.batch_id: meta for meta in out.values()}


def test_default_starts_beside_the_drafts_and_true_waits_for_them():
    off, on = (_batches(_second_batch(wait, "submit")) for wait in (False, True))
    assert off[0].batch_size == 1 and off[1].batch_size == 20      # the first request alone, then 100 positions
    assert off[2].eligible_requests >= LIMIT and off[2].clients_drafting >= 10
    assert all(meta.clients_drafting == 0 for meta in on.values())


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("outcome", ["submit", "exit", "close"])
def test_every_request_is_served(wait, outcome):
    """No deadlock when the missing clients send a request, end their run, or the batcher is closed."""
    out = _second_batch(wait, outcome)
    assert {i for i, _ in out} == set(range(60))


def test_waiting_takes_no_virtual_time():
    """The length of the drafts in wall time changes no batch, and every batch starts when the verifier is free and its
    requests have arrived."""
    quick, slow = (_second_batch(True, "submit", delay_s) for delay_s in (0.0, 0.08))
    keys = ("batch_id", "batch_size", "batch_ready_ms", "batch_start_ms", "verify_finish_ms", "eligible_requests", "clients_drafting")
    assert {k: [getattr(m, key) for key in keys] for k, m in quick.items()} == {
        k: [getattr(m, key) for key in keys] for k, m in slow.items()}
    free = 0.0
    for _, meta in sorted(_batches(slow).items()):
        assert meta.batch_start_ms == max(free, meta.batch_ready_ms)
        free = meta.verify_finish_ms


def test_the_log_is_not_part_of_the_timed_call():
    async def go():
        batcher = _batcher(False)

        def slow_count():
            time.sleep(0.1)
            return [3, 4]

        batcher.clients_at_work = slow_count
        await batcher.start()
        meta, _ = await batcher.submit(0, [1, 2], _draft(0), 10, server_arrival_ms=5.0)
        await batcher.close()
        return meta

    meta = asyncio.run(go())
    assert (meta.eligible_requests, meta.clients_drafting) == (1, 2)
    assert meta.measured_batch_service_ms < 80.0


def test_drafting_counts_released_clients_before_they_run_again():
    """A client of the last batch counts from the end of the batch on, also while its coroutine has not resumed, and once."""
    batcher = _batcher(False)
    batcher.clients_at_work = lambda: [4, 5]
    batcher._released_bound.update({3: 100.0, 4: 100.0})
    assert batcher._clients_drafting() == 3
    batcher.causal_release_bound = False    # released clients are not tracked: no number instead of a wrong one
    assert batcher._clients_drafting() is None


def test_eligible_counts_the_queue_before_the_batch_is_taken():
    """Requests that arrive after the start of the batch do not count, and the served ones do."""
    async def go():
        batcher = _batcher(False)
        batcher.server_available_at_ms = 100.0
        futures = [asyncio.ensure_future(batcher.submit(i, [1, 2], _draft(i), 10, server_arrival_ms=t))
                   for i, t in enumerate([10.0 + i for i in range(25)] + [100.0, 100.5, 300.0])]
        await asyncio.sleep(0)
        await batcher.start()
        metas = [meta for meta, _ in await asyncio.gather(*futures)]
        await batcher.close()
        return metas

    first = next(meta for meta in asyncio.run(go()) if meta.batch_id == 0)
    assert (first.batch_size, first.batch_start_ms, first.eligible_requests) == (20, 100.0, 26)
