"""Answers that end at the end token of the model, under the fan-out verifier.

The whole program runs with the real verifier. vLLM and the drafting device are stand-ins that know the answer to every
question. The end token comes as an accepted drafted token, as the correction and as the extra token. Behind it the
stand-ins go on and agree with each other, so that a verifier that reads on would count tokens there.
"""

from __future__ import annotations

import itertools
import random
import types
from collections import Counter

import pytest
import test_stall_event as program  # the whole program with fixed models
from test_verifier_fanout import tc  # the real target_client, with stand-ins for missing packages

import edge_specsim.verification_batcher as batcher_mod
from edge_specsim.models import DraftResult, PromptSample

END, BEHIND, WRONG, LIMIT, QUESTIONS = 2, 40, 45, 96, 320
BASE = 1000     # the prompt of question k is the single token BASE + k


def answer(question):
    """The tokens of an answer with the end token, as the model gives them without a limit: 1 to 130 tokens."""
    return [10 + (question + k) % 20 for k in range(question * 37 % 130)] + [END]


def model(ids):
    """The next token of the target after a prompt."""
    tokens, place = answer(ids[0] - BASE), len(ids) - 1
    return tokens[place] if place < len(tokens) else BEHIND


class _LLM:
    @staticmethod
    def generate(prompts, sampling, use_tqdm=False):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[token], logprobs=[{token: 0.0}])])
                for token in (model(prompt["prompt_token_ids"]) for prompt in prompts)]


class Target(tc.VLLMCandidateVerifier):
    """The real verifier without its loading of a model. A batch takes 40 ms and 2 ms per position."""

    def __init__(self, **_):
        self.verify_mode, self.enable_prefix_caching = "prefix_fanout", True
        self.llm, self.greedy_only, self.eos_token_id = _LLM(), True, END
        self._last_context, self._confirmed_prefix_hashes = {}, {}
        self.sampling = self.prefill_sampling = types.SimpleNamespace()
        self.vocab_size, self.rng = 2000, random.Random(0)
        self.tokenizer = types.SimpleNamespace(
            decode=lambda ids, skip_special_tokens=True: "",
            apply_chat_template=lambda messages, **_: [BASE + int(messages[0]["content"])])

    def verify_batch_sync(self, requests):
        results = super().verify_batch_sync(requests)
        batch_ms = 40.0 + 2.0 * sum(len(draft.token_ids) + 1 for _, draft, _ in requests)
        for result in results:
            result.target_latency_ms = batch_ms / len(requests)
        return results


class Worker(program._Worker):
    """Drafts (client + tokens so far) mod (depth + 1) tokens of the target, and then wrong ones."""

    async def generate(self, request):
        ids, tokens = list(request.context_token_ids), []
        good = (request.client_id + len(ids)) % (request.gamma + 1)
        for place in range(request.gamma):
            tokens.append(model([*ids, *tokens]) if place < good else WRONG)
        return DraftResult(request.client_id, tokens, [], "", 0.0, self.worker_id, "delta_proposal")

    @staticmethod
    def cache_stats():
        return {"cached_clients": 0, "cached_tokens": 0}


def _fcfs(cfg):
    cfg["controller"].update(policy="fixed_gamma", fixed_gamma=4)
    cfg["verification_batching"]["scheduler"] = "fcfs"


def _goodspeed(cfg):
    cfg["controller"].update(policy="goodspeed_orig", goodspeed_orig={"budget_tokens": 24})
    cfg["verification_batching"]["scheduler"] = "fcfs"


ALL = {**dict.fromkeys(program.METHODS), "fcfs": _fcfs, "goodspeed": _goodspeed}


def run(monkeypatch, folder, name, target=Target):
    program._simulator(monkeypatch, folder, name if ALL[name] is None else "deficit", worker=Worker, change=ALL[name])
    monkeypatch.setattr(program.sim_mod, "VLLMCandidateVerifier", target)
    monkeypatch.setattr(program.sim_mod, "load_samples", lambda cfg: [
        PromptSample(f"gsm8k-test-{k}", "gsm8k", str(k), LIMIT) for k in range(int(cfg["num_questions"]))])
    sim = program.sim_mod.EdgeSpecSimulator(str(folder / "run.yaml"))
    sim.detailed_log = True
    return program._run(sim, seconds=900.0)


def check(sim):
    """Every rule of an answer that ends by itself, round by round. Returns how often each way of ending came."""
    ends, answers = Counter(), Counter()
    for client in range(program.CLIENTS):
        rows = [r for r in sim.records if r["client_id"] == client]
        groups = [list(rounds) for _, rounds in itertools.groupby(rows, key=lambda r: r["sample_id"])]
        assert len({r["sample_id"] for r in rows}) == len(groups) > 3    # every question once
        for rounds in groups:
            question = int(rounds[0]["prompt"])
            assert rounds[0]["sample_id"] == f"gsm8k-test-{question}"
            wanted, have = answer(question)[:LIMIT], []
            assert [r["round_id"] for r in rounds] == list(range(len(rounds)))
            for r in rounds:
                assert r["context_token_ids"] == [BASE + question, *have]     # the prompt and this answer so far, nothing else
                drafted, new = r["proposed_token_ids"], r["committed_token_ids"]
                right = 0
                while right < len(drafted) and drafted[right] == model([BASE + question, *have, *drafted[:right]]) and END not in drafted[:right]:
                    right += 1
                assert r["accepted_length"] == right                          # nothing behind the end token is accepted
                stops = END in drafted[:right]
                # positions that were judged: the accepted ones and the wrong one, and none behind the end token
                assert r["acceptance_observed_tokens"] == (right if stops else min(len(drafted), right + 1))
                assert r["useful_tokens"] == len(new) == (right if stops else right + 1)
                have += new
                assert r["generated_for_sample"] == len(have) and r["reached_eos"] == (END in new)
                if END in new:
                    ends["accepted" if stops else "extra" if right == len(drafted) else "correction"] += 1
            over = len(have) >= LIMIT or END in have
            assert have == wanted[:len(have)] and (rounds is groups[-1] or over)
            answers["at the limit" if over and END not in have else "at the end token" if over else "unfinished"] += 1
    assert answers["unfinished"] <= program.CLIENTS
    return ends, answers


@pytest.mark.parametrize("name", ALL)
def test_an_answer_ends_at_its_end_token(monkeypatch, tmp_path, name):
    ends, answers = check(run(monkeypatch, tmp_path, name))
    assert set(ends) == {"accepted", "correction", "extra"} and min(ends.values()) >= 3, ends
    assert answers["at the end token"] == sum(ends.values()) and answers["at the limit"] >= 3, answers


class ReadsOn(Target):
    """A program that does not know the end token: it accepts what stands behind it."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.eos_token_id = None


class CountsBehind(Target):
    """A program that ends the answer in time and still judges the tokens behind the end."""

    def verify_batch_sync(self, requests):
        results = super().verify_batch_sync(requests)
        for (_, draft, _), result in zip(requests, results):
            if result.reached_eos:
                result.accepted_length = len(draft.token_ids)
                result.acceptance_probabilities = [1.0] * len(draft.token_ids)
        return results


class LosesTheEnd(Target):
    """A program that commits the end token and goes on with the same question."""

    def verify_batch_sync(self, requests):
        results = super().verify_batch_sync(requests)
        for result in results:
            result.reached_eos = False
        return results


@pytest.mark.parametrize("target", [ReadsOn, CountsBehind, LosesTheEnd])
def test_a_wrong_verifier_does_not_pass(monkeypatch, tmp_path, target):
    sim = run(monkeypatch, tmp_path, "lag_rule", target)
    with pytest.raises(AssertionError):
        check(sim)


# --- the time of the server's own computations ----------------------------------------------------------------------------

PARTS = ("depth", "request", "receipt", "batch", "batch_update")
WORK = [f"work_{part}_{kind}" for part in PARTS for kind in ("ms", "cpu_ms")]


def _timer(value):
    """A clock that gives value() for every `with` block."""
    class Timer:
        def __init__(self):
            self.elapsed_ms = self.cpu_ms = 0.0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.elapsed_ms += value()
            self.cpu_ms += value()
    return Timer


def _run_with(monkeypatch, folder, name, timer=None):
    if timer is not None:
        monkeypatch.setattr(program.sim_mod, "WorkTimer", timer)
        monkeypatch.setattr(batcher_mod, "WorkTimer", timer)
    return run(monkeypatch, folder, name)


@pytest.mark.parametrize("name", ALL)
def test_no_choice_and_no_simulated_time_reads_the_timers(monkeypatch, tmp_path, name):
    """The rounds are the same with the real clocks, without any (0 everywhere) and with wild ones."""
    real = _run_with(monkeypatch, tmp_path / "real", name)
    for row in real.records:
        assert set(WORK) <= set(row) and all(row[column] >= 0.0 for column in WORK)
    assert all(sum(row[f"work_{part}_ms"] for row in real.records) > 0.0 for part in ("depth", "request", "receipt", "batch"))
    updates = sum(row["work_batch_update_ms"] for row in real.records)
    assert (updates > 0.0) == (name in ("lag_rule", "windowed_fairness"))      # the two controllers with an update after a batch
    wanted = program._content(real)
    for label, timer in (("off", _timer(lambda: 0.0)), ("wild", _timer(lambda draws=random.Random(1): draws.uniform(-1e9, 1e9)))):
        other = _run_with(monkeypatch, tmp_path / label, name, timer)
        assert program._content(other) == wanted
        assert (sum(abs(row["work_batch_ms"]) for row in other.records) > 0.0) == (label == "wild")


def test_a_batch_that_is_formed_twice_has_the_time_of_both(monkeypatch, tmp_path):
    """With 1 ms for every call, the time of a batch is the number of times that it was formed."""
    calls, pop = [0], batcher_mod.VerificationQueue.pop_batch

    def counted(self, **kwargs):
        calls[0] += 1
        return pop(self, **kwargs)
    monkeypatch.setattr(batcher_mod.VerificationQueue, "pop_batch", counted)
    sim = _run_with(monkeypatch, tmp_path, "lag_rule", _timer(lambda: 1.0))
    formed = {row["verification_batch_id"]: row["work_batch_ms"] for row in sim.records}
    assert all(formed[row["verification_batch_id"]] == row["work_batch_ms"] for row in sim.records)
    assert set(formed.values()) == {1.0, 2.0} and sum(formed.values()) == calls[0]
