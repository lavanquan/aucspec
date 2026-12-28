"""The scores of all requests in one batch against the original function of vLLM, and the timers of the parts."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from s19_tools import altered, rejects, answers, engine, prompts, stand_in  # noqa: F401
import batched_scores
from vllm.v1.sample.sampler import Sampler
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

WORDS, WIDTH = 500, 16
LAYER = torch.randint(-64, 65, (WIDTH, WORDS), generator=torch.Generator().manual_seed(1)).float() / 8
LENGTHS = {1: [40], 3: [40, 17, 90], 11: [40, 17, 90, 2, 33, 34, 35, 64, 65, 5, 21]}


class Layer:
    """Sums of small multiples of 1/64 are exact in float32, so the size of a batch cannot change the last bit."""

    def __init__(self, limit: int | None = None) -> None:
        self.calls = 0
        self.batches: list[int] = []
        self.limit = limit

    def compute_logits(self, hidden, _):
        self.calls += 1
        self.batches.append(int(hidden.shape[0]))
        if self.limit is not None and hidden.shape[0] > self.limit:
            raise RuntimeError(f"out of memory: batch of {hidden.shape[0]} positions exceeds limit {self.limit}")
        return hidden @ LAYER


def runner_with(lengths: list[int], first: list[int], limit: int | None = None) -> types.SimpleNamespace:
    """A worker that has computed first[i] tokens of each prompt already."""
    rng = np.random.default_rng(5)
    names = [f"r{i}" for i in range(len(lengths))]
    return types.SimpleNamespace(
        input_batch=types.SimpleNamespace(num_prompt_logprobs=dict.fromkeys(names, 2), in_progress_prompt_logprobs_cpu={},
                                          req_id_to_index={name: i for i, name in enumerate(names)}),
        requests={name: types.SimpleNamespace(prompt_token_ids=rng.integers(0, WORDS, n).tolist(), num_computed_tokens=c)
                  for name, n, c in zip(names, lengths, first)},
        device="cpu", model=Layer(limit=limit), sampler=Sampler(), _sync_device=lambda: None)


def scores(function, lengths, steps, limit: int | None = None):
    """Calls the function as the engine does: steps holds, for each step, the number of tokens of each request."""
    runner, results = runner_with(lengths, [0] * len(lengths), limit=limit), {}
    generator = torch.Generator().manual_seed(2)
    for step in steps:
        runner.query_start_loc_np = np.cumsum([0, *step])
        hidden = torch.randint(-8, 9, (sum(step), WIDTH), generator=generator).float() / 8
        results |= function(runner, hidden, types.SimpleNamespace(num_scheduled_tokens=dict(zip(runner.requests, step))))
        for request, count in zip(runner.requests.values(), step):
            request.num_computed_tokens += count
    assert not runner.input_batch.num_prompt_logprobs and not runner.input_batch.in_progress_prompt_logprobs_cpu
    return results, runner.model.calls, runner.model.batches


def check_equal(module, count):
    lengths = LENGTHS[count]
    parts = [n // 2 for n in lengths], [n - n // 2 for n in lengths]
    for steps in ([lengths], parts):  # the whole prompt at once, and in two steps
        (one, _, _), (two, calls, _) = scores(GPUModelRunner._get_prompt_logprobs_dict, lengths, steps), scores(module.prompt_scores, lengths, steps)
        assert list(one) == list(two) and len(one) == count
        for name in one:
            for a, b in zip(one[name], two[name]):
                assert a.dtype == b.dtype and torch.equal(a, b)
        assert calls == len(steps)


@pytest.mark.parametrize("count", [1, 3, 11])
def test_scores_and_ranks_are_those_of_the_original_function_to_the_last_bit(count):
    check_equal(batched_scores, count)


def test_another_order_of_the_requests_is_seen():
    turned = altered(batched_scores, ("        for kept, start, positions, _, _ in parts:\n", "        for kept, start, positions, _, _ in parts[::-1]:\n"))
    check_equal(turned, 1)
    with pytest.raises((AssertionError, RuntimeError)):
        check_equal(turned, 3)


def check_large_call_chunks_under_limit(module):
    """First untimed call of 64 prompts: 50 requests x 165 tokens = 8,200 positions, split across chunks <= 4,096."""
    lengths = [165] * 50
    one, _, _ = scores(GPUModelRunner._get_prompt_logprobs_dict, lengths, [lengths])
    two, calls, batches = scores(module.prompt_scores, lengths, [lengths], limit=4096)
    assert calls == 3 and batches == [4096, 4096, 8]
    assert list(one) == list(two)
    for name in one:
        for a, b in zip(one[name], two[name]):
            assert a.dtype == b.dtype and torch.equal(a, b)


def test_large_prompt_batch_is_chunked_and_matches_original_to_the_last_bit():
    check_large_call_chunks_under_limit(batched_scores)
    with pytest.raises(RuntimeError, match="out of memory"):
        check_large_call_chunks_under_limit(altered(batched_scores, ("if len(rows) <= MAX_POSITIONS:", "if True:")))


@pytest.mark.parametrize("lengths,steps,expected_batches", [
    ([18] * 128, [[18] * 128], [2176]),
    ([129] * 32, [[129] * 32], [4096]),
    ([129] * 31 + [130], [[129] * 31 + [130]], [4096, 1]),
    ([165] * 40, [[120] * 40, [45] * 40], [4096, 704, 1760]),
])
def test_chunk_threshold_and_boundary_equivalence(lengths, steps, expected_batches):
    """Timed calls (<= 4,096 positions) stay one batch; calls above 4,096 chunk cleanly across request boundaries."""
    one, _, _ = scores(GPUModelRunner._get_prompt_logprobs_dict, lengths, steps)
    two, calls, batches = scores(batched_scores.prompt_scores, lengths, steps, limit=4096)
    assert calls == len(expected_batches) and batches == expected_batches
    assert list(one) == list(two)
    for name in one:
        for a, b in zip(one[name], two[name]):
            assert a.dtype == b.dtype and torch.equal(a, b)


def test_scores_can_be_turned_on_and_off_in_an_engine():
    from vllm import SamplingParams

    llm = engine(None)
    batched = batched_scores.BatchedScores(llm)
    seen = []
    for on in (False, True, False):
        (batched.on if on else batched.off)()
        assert ("_get_prompt_logprobs_dict" in batched.runner.__dict__) == on
        llm.reset_prefix_cache()
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts(5)], SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=2),
                               use_tqdm=False)
        seen.append([out.prompt_logprobs for out in outputs])
    assert seen[0] == seen[1] == seen[2]


def test_workers_in_other_processes_are_refused():
    executor = types.SimpleNamespace()
    llm = types.SimpleNamespace(llm_engine=types.SimpleNamespace(engine_core=types.SimpleNamespace(engine_core=types.SimpleNamespace(
        model_executor=executor))))
    with pytest.raises(RuntimeError, match="processes of their own"):
        batched_scores.runner_of(llm)


def test_part_timer_of_todays_check_and_of_an_ordinary_step():
    """The clock of the stand-in: 23 ms and 0.115 ms for each position in the model, 0.9 ms in the output layer."""
    from vllm import SamplingParams

    llm = engine(None)
    asked = [{"prompt_token_ids": p} for p in prompts(3, 100)]
    timer = batched_scores.PartTimer(llm, stand_in.CLOCK)
    before = batched_scores.runner_of(llm).model
    timer.start()
    llm.generate(asked, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=2), use_tqdm=False)
    timer.stop()
    times = timer.take()
    assert times == pytest.approx({"state": 0.0, "forward": 23 + 0.115 * 300, "loop": 3 * 0.9})
    assert batched_scores.runner_of(llm).model is before and "_update_states" not in batched_scores.runner_of(llm).__dict__
    timer = batched_scores.PartTimer(llm, stand_in.CLOCK, scores=False)
    llm.reset_prefix_cache()
    timer.start()
    llm.generate(asked, SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
    timer.stop()
    assert timer.take() == pytest.approx({"forward": 23 + 0.115 * 300 + 0.9})


def check_waits(module, monkeypatch):
    """The clock is read behind a wait for the GPU, before and after each part."""
    llm, calls = engine(None), []
    runner = module.runner_of(llm)

    def noted(word, function):
        return lambda *args, **kwargs: (calls.append(word), function(*args, **kwargs))[1]
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_sync_device", noted("wait", runner._sync_device))
        patch.setattr(type(runner.model), "__call__", noted("model", type(runner.model).__call__))
        patch.setattr(runner.model, "compute_logits", noted("layer", runner.model.compute_logits), raising=False)
        timer = module.PartTimer(llm, noted("clock", stand_in.CLOCK), scores=False)
        timer.start()
        llm.generate([{"prompt_token_ids": p} for p in prompts(2, 100)], sampling(), use_tqdm=False)
        timer.stop()
    assert calls == ["wait", "clock", "model", "wait", "clock", "wait", "clock", "layer", "wait", "clock"]


def sampling():
    from vllm import SamplingParams
    return SamplingParams(temperature=0.0, max_tokens=1)


def test_each_part_stands_between_two_waits_for_the_gpu(monkeypatch):
    check_waits(batched_scores, monkeypatch)
    before = "            self.runner._sync_device()  # gpu_model_runner.py:326\n"
    after = "            result = function(*args, **kwargs)\n            self.runner._sync_device()\n"
    rejects(check_waits, altered(batched_scores, (before, "")), monkeypatch)
    rejects(check_waits, altered(batched_scores, (after, "            result = function(*args, **kwargs)\n")), monkeypatch)
