"""Changes of today's check in vLLM 0.9.1: the scores of all requests in one batch, and timers for its parts.

Today's check asks for the log probabilities of a prompt, i.e., of the context and the drafted tokens. For these the
engine runs the output layer once for each request, one after the other, and copies three times to the memory of the CPU
for each (v1/worker/gpu_model_runner.py:1638-1731). BatchedScores replaces this function: one run of the output layer
and one search of the best tokens over the positions of all requests, and one copy. Calls above MAX_POSITIONS positions
(only the untimed first call of a large batch, where the prefix cache is empty) are split into chunks of at most
MAX_POSITIONS so the logprob tensors fit in GPU memory. The result is the same.

  scores = BatchedScores(llm)
  scores.on(); ...; scores.off()

The changes are set on the worker object of the engine, so other engines keep the functions of vLLM. They work where the
engine and its worker are one process, i.e., for a target on one GPU.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import torch


def runner_of(llm: Any) -> Any:
    """The GPUModelRunner of an engine whose worker lives in this process (executor/uniproc_executor.py:27)."""
    executor = llm.llm_engine.engine_core.engine_core.model_executor  # v1/engine/core.py:76
    if not hasattr(executor, "driver_worker"):
        raise RuntimeError("the workers of this engine are processes of their own")
    return executor.driver_worker.worker.model_runner


MAX_POSITIONS = 4096


def _score_chunk(runner: Any, hidden_states: torch.Tensor, rows: torch.Tensor, tokens: torch.Tensor,
                 count: int) -> list[torch.Tensor]:
    logits = runner.model.compute_logits(hidden_states[rows.to(hidden_states.device, non_blocking=True)], None)
    logprobs = runner.sampler.compute_logprobs(logits)
    del logits
    found = runner.sampler.gather_logprobs(logprobs, count, tokens.to(hidden_states.device, non_blocking=True))
    return [tensor.cpu() for tensor in found]  # waits for the GPU


def prompt_scores(runner: Any, hidden_states: torch.Tensor, scheduler_output: Any) -> dict[str, Any]:
    """In place of GPUModelRunner._get_prompt_logprobs_dict, with the same result."""
    from vllm.v1.outputs import LogprobsTensors  # v1/outputs.py:27

    wanted = runner.input_batch.num_prompt_logprobs
    if not wanted:
        return {}
    in_progress = runner.input_batch.in_progress_prompt_logprobs_cpu
    results: dict[str, Any] = {}
    groups: dict[int, list[tuple[Any, int, int, int, list[int]]]] = {}  # number of best tokens -> parts of requests
    for name, count in wanted.items():
        request = runner.requests[name]
        prompt = request.prompt_token_ids
        kept = in_progress.get(name)
        if not kept:
            kept = in_progress[name] = LogprobsTensors.empty_cpu(len(prompt) - 1, count + 1)
        start, positions = request.num_computed_tokens, scheduler_output.num_scheduled_tokens[name]
        left = len(prompt) - start - 1
        if positions > left:  # the last part of the prompt
            positions = left
            results[name] = kept
        if positions > 0:
            offset = int(runner.query_start_loc_np[runner.input_batch.req_id_to_index[name]])
            groups.setdefault(count, []).append((kept, start, positions, offset, prompt[start + 1:start + 1 + positions]))

    for count, parts in groups.items():
        rows = torch.cat([torch.arange(offset, offset + positions) for _, _, positions, offset, _ in parts])
        tokens = torch.tensor([token for part in parts for token in part[4]])
        if len(rows) <= MAX_POSITIONS:
            found = _score_chunk(runner, hidden_states, rows, tokens, count)
        else:
            chunks = [_score_chunk(runner, hidden_states, rows[i:i + MAX_POSITIONS], tokens[i:i + MAX_POSITIONS], count)
                      for i in range(0, len(rows), MAX_POSITIONS)]
            found = [torch.cat(tensors, dim=0) for tensors in zip(*chunks)]
        first = 0
        for kept, start, positions, _, _ in parts:
            for whole, part in zip(kept, found):
                whole[start:start + positions] = part[first:first + positions]
            first += positions

    for name in results:
        del wanted[name], in_progress[name]
    return results


class BatchedScores:
    def __init__(self, llm: Any) -> None:
        self.runner = runner_of(llm)

    def on(self) -> None:
        self.runner._get_prompt_logprobs_dict = lambda hidden, output: prompt_scores(self.runner, hidden, output)

    def off(self) -> None:
        self.runner.__dict__.pop("_get_prompt_logprobs_dict", None)


class ModelTimer:
    """Stands in the place of the model while a part of its work is timed."""

    def __init__(self, model: Any, around_call: Callable, around_layer: Callable) -> None:
        self._model, self._around_call, self._around_layer = model, around_call, around_layer

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._around_call(self._model, *args, **kwargs)

    def compute_logits(self, *args: Any, **kwargs: Any) -> Any:
        return self._around_layer(self._model.compute_logits, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


class PartTimer:
    """Times of parts of an engine step in ms, each between two synchronisations with the GPU. Only between start() and
    stop(); the synchronisations cost time, so the whole step is not to be timed with them.

    scores=True, for today's check: state (_update_states), forward (the call of the model), loop (the scores of the
    prompts). scores=False, for an ordinary step: forward is the call of the model and the output layer together."""

    def __init__(self, llm: Any, timer: Callable[[], float] = time.perf_counter, scores: bool = True) -> None:
        self.runner, self.timer, self.scores = runner_of(llm), timer, scores
        self.times: dict[str, float] = {}
        self.model: Any = None

    def _around(self, part: str) -> Callable:
        def run(function: Callable, *args: Any, **kwargs: Any) -> Any:
            self.runner._sync_device()  # gpu_model_runner.py:326
            start = self.timer()
            result = function(*args, **kwargs)
            self.runner._sync_device()
            self.times[part] = self.times.get(part, 0.0) + 1000.0 * (self.timer() - start)
            return result
        return run

    def start(self) -> None:
        runner = self.runner
        self.model = runner.model
        plain = lambda function, *args, **kwargs: function(*args, **kwargs)  # noqa: E731
        runner.model = ModelTimer(self.model, self._around("forward"), plain if self.scores else self._around("forward"))
        if self.scores:
            state, scores = runner._update_states, runner._get_prompt_logprobs_dict
            runner._update_states = lambda *args: self._around("state")(state, *args)
            runner._get_prompt_logprobs_dict = lambda *args: self._around("loop")(scores, *args)

    def stop(self) -> None:
        self.runner.model = self.model
        if self.scores:
            del self.runner._update_states, self.runner._get_prompt_logprobs_dict

    def take(self) -> dict[str, float]:
        """The times since the last call, summed over the steps in between."""
        times, self.times = self.times, {}
        return times
