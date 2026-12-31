"""What a worker of vLLM 0.9.1 does beside its own work: it keeps three hidden states of each forward pass, and runs draft heads on them.

vLLM 0.9.1 returns such states for Llama only (model_executor/models/llama.py:387-404). Here the same is done for Qwen2: the states leave
the compiled part of the model as an output, since vLLM refuses a compiled part that keeps them itself (compilation/wrapper.py:116-121).

HeadWorker becomes a base of the worker class in each worker process (worker/worker_base.py:572-588). The module is imported there before
the model is built, so the model is compiled with the changed forward pass. Its functions are called through collective_rpc. With a target
on two GPUs the first one runs the heads, and the second one answers None.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import open_answer
import torch
from head_model import Head, HeadCache, is_right, layers_read, read_head
from vllm.distributed import get_pp_group
from vllm.model_executor.models import qwen2

now = time.perf_counter     # a dry run puts its own clock here


# ---- the target ----

def model_forward(self: Any, input_ids: torch.Tensor, positions: torch.Tensor, intermediate_tensors: Any = None,
                  inputs_embeds: Any = None) -> Any:
    """Qwen2Model.forward (qwen2.py:337), for a target that is not split into stages. Also returns the input of three layers."""
    hidden_states = inputs_embeds if inputs_embeds is not None else self.get_input_embeddings(input_ids)
    residual = None
    read = layers_read(len(self.layers))
    kept = []
    for number, layer in enumerate(self.layers):
        if number in read:
            kept.append(hidden_states + residual)
        hidden_states, residual = layer(positions, hidden_states, residual)
    hidden_states, _ = self.norm(hidden_states, residual)
    return hidden_states, kept


def causal_forward(self: Any, input_ids: torch.Tensor, positions: torch.Tensor, intermediate_tensors: Any = None,
                   inputs_embeds: Any = None) -> torch.Tensor:
    """Qwen2ForCausalLM.forward (qwen2.py:456). Keeps the states and returns what it always returns."""
    hidden_states, self.kept_states = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
    return hidden_states


def install() -> None:
    qwen2.Qwen2Model.forward = model_forward
    qwen2.Qwen2ForCausalLM.forward = causal_forward


install()


# ---- the worker ----

class HeadWorker(open_answer.OpenWorker):
    """States of the last forward pass are there until the next one: a compiled graph writes them into the same memory again."""

    def heads_load(self, folders: Mapping[str, str], embedding_folder: str, rows: int, size: int) -> dict[str, Any] | None:
        """The heads with a cache for `rows` answers of `size` places each. Returns what was found."""
        if get_pp_group().world_size != 1:
            raise RuntimeError("a target that is split into stages has no states of all layers in one place")
        runner = self.model_runner
        self.heads_first = self.rank == 0
        self._watch_batches()
        if not self.heads_first:
            return None
        from target_states import embedding_of

        embedding = embedding_of(Path(embedding_folder)).to(runner.device)
        self.heads: dict[str, tuple[Head, HeadCache]] = {}
        reports = {}
        for name, folder in folders.items():
            tensors, shape, report = read_head(Path(folder))
            reports[name] = report
            if not is_right(report):
                raise RuntimeError(f"head {name}: its tensors are not those of a head with one layer: {report}")
            head = Head(shape, tensors, embedding, torch.bfloat16, runner.device)
            cache = HeadCache(head, rows, size)
            # numbers of an ordinary size in every place, since the time of the attention is wanted and not its result
            cache.k.normal_()
            cache.v.normal_()
            self.heads[name] = head, cache
        return reports

    def _watch_batches(self) -> None:
        """Notes for each forward pass which answers stand in it, in which order and with how many places."""
        runner = self.model_runner
        prepare = runner._prepare_inputs                       # v1/worker/gpu_model_runner.py:552

        def noted(output: Any) -> Any:
            prepared = prepare(output)
            self.heads_batch = [(name, output.num_scheduled_tokens[name]) for name in runner.input_batch.req_ids]
            return prepared
        runner._prepare_inputs = noted

    def _places(self) -> dict[str, tuple[int, int]]:
        """answer -> its first row in the states, and its number of rows"""
        found, start = {}, 0
        for name, count in self.heads_batch:
            found[name] = start, count
            start += count
        return found

    def _finish(self) -> float:
        """Waits for the GPU and reads the clock."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return now()

    def heads_round(self, name: str, drafts: int, answers: Sequence[tuple[str, int, int, list[int]]],
                    question: tuple[str, int, int, list[int]] | None = None) -> dict[str, Any] | None:
        """One round of a head on the states of the last forward pass.

        answers: for each answer its request, its row in the cache, the places that the head has read, and the token behind each new
        place. question: the same for a new question. The head reads it in a pass of its own.
        Times in ms. rows: choice of the states of the new places. question, first, rest: the question, the first pass over the answers
        with their first draft, and the further steps up to the drafts as Python lists."""
        if not self.heads_first:
            return None
        _, cache = self.heads[name]
        states, places = self.model_runner.model.kept_states, self._places()
        for request, row, read, tokens in (*answers, *([question] if question else [])):
            if places[request][1] < len(tokens):
                raise RuntimeError(f"{len(tokens)} places are asked of an answer with {places[request][1]} in the forward pass")
            cache.read[row] = read
        collecting = gc.isenabled()
        gc.disable()                                           # no garbage collection of Python inside a time
        try:
            return self._timed_round(cache, drafts, states, places, answers, question)
        finally:
            if collecting:
                gc.enable()

    def _timed_round(self, cache: HeadCache, drafts: int, states: Sequence[torch.Tensor], places: Mapping[str, tuple[int, int]],
                     answers: Sequence[tuple], question: tuple | None) -> dict[str, Any]:
        with torch.inference_mode():
            t0 = self._finish()
            chosen = self._chosen(states, places, answers)
            asked = self._chosen(states, places, [question]) if question else None
            t1 = self._finish()
            if question:
                cache.first_pass([question[1]], asked, [question[3]])
            t2 = self._finish()
            cache.first_pass([row for _, row, _, _ in answers], chosen, [tokens for _, _, _, tokens in answers])
            t3 = self._finish()
            drafted = cache.further_steps(drafts)
            t4 = self._finish()
            finite = bool(torch.isfinite(chosen).all()) and (asked is None or bool(torch.isfinite(asked).all()))
        return {"rows_ms": 1000 * (t1 - t0), "question_ms": 1000 * (t2 - t1), "first_ms": 1000 * (t3 - t2), "rest_ms": 1000 * (t4 - t3),
                "drafted": drafted, "finite": finite}

    @staticmethod
    def _chosen(states: Sequence[torch.Tensor], places: Mapping[str, tuple[int, int]], answers: Sequence[tuple]) -> torch.Tensor:
        """places x 3 widths, for the new places of all answers"""
        index = [places[request][0] + i for request, _, _, tokens in answers for i in range(len(tokens))]
        rows = torch.tensor(index, device=states[0].device)
        return torch.cat([one[rows] for one in states], dim=-1)

    def heads_states(self, request: str, path: str) -> int | None:
        """Writes the three states of an answer in the last forward pass into a file. Returns the number of places."""
        if not self.heads_first:
            return None
        from safetensors.torch import save_file

        start, count = self._places()[request]
        save_file({f"captured_{i}": one[start:start + count].cpu().contiguous() for i, one in enumerate(self.model_runner.model.kept_states)}, path)
        return count
