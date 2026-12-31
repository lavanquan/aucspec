"""A check of drafted tokens in vLLM 0.9.1 that keeps the answer open in the engine.

An answer stays one request from its question to its end. Between two checks it waits in the engine with its cache
blocks. A check is one engine step: the pending token and the g drafted tokens are read, and the engine compares each
drafted token with the best token at its place, as it does for its own drafting methods. So a check computes g + 1
positions for each answer and gives 1 to g + 1 tokens.

vLLM has all of this for drafts that it makes itself, and for answers that take part in every step. Two things are
missing in its worker when an answer has skipped steps and several of its tokens were accepted. Without them the
tokens are wrong and nothing reports it:

  repair 1  of several accepted tokens only the last one enters the state of the worker
            (v1/worker/gpu_model_runner.py:453-461, with v1/core/sched/scheduler.py:596-599)
  repair 2  the drafts of an answer that was not in the batch of the step before do not enter the input
            (v1/worker/gpu_model_runner.py:475-481 leaves before :495-504)

Three parts: OpenScheduler holds the waiting answers back and sends all unseen tokens to the worker; OpenWorker adds
the two repairs in each worker process; OpenAnswers is what a program calls:

  llm = LLM(**engine_arguments(arguments))
  answers = OpenAnswers(llm)
  answers.ask("a", prompt, 512)
  answers.step({})                      {"a": ([first token], False, None)}
  answers.step({"a": [11, 12, 13]})     {"a": (1 to 4 tokens, finished, reason)}

A draft model runs with the same three parts, without comparison and without prefix cache (compare=False).

File and line are those of the tag v0.9.1, below the folder vllm/.
"""

from __future__ import annotations

import os
from typing import Any, Hashable, Iterable, Mapping, Sequence

from vllm import SamplingParams
from vllm.inputs import TokensPrompt  # inputs/data.py:39
from vllm.sampling_params import RequestOutputKind  # sampling_params.py:109
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

MAX_DRAFTS = 32        # v1/sample/rejection_sampler.py:20
NEAR_THE_END = 40      # places behind which .follow looks for the first difference before it searches the whole text


# ---- the scheduler ----

class OpenScheduler(Scheduler):
    """The scheduler of vLLM, which sees an open answer only in the steps for which it is released."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # request id -> number of its first tokens, prompt included, that the worker holds as they are now
        self.open_answers: dict[str, int] = {}
        self.released: set[str] = set()
        # open answers whose known tokens are not all read yet: a long prompt, or an answer that was taken out of the
        # memory. They take part in each step until the last known token is read.
        self.reading: set[str] = set()
        self.preempted = 0
        self.take_out: str | None = None  # an answer that the next step takes out, as if the memory were full

    def schedule(self) -> Any:
        if not self.open_answers:
            return super().schedule()  # v1/core/sched/scheduler.py:158
        visible, hidden = [], []
        for request in self.running:
            name = request.request_id
            if name == self.take_out:
                continue
            waits = name in self.open_answers and name not in self.released and name not in self.reading
            (hidden if waits else visible).append(request)
        if self.take_out is not None:
            visible.append(self.requests[self.take_out])  # the engine takes out the last one
        if hidden and not visible and not self.waiting:
            raise RuntimeError("a step without a released answer and without a new question")

        places = self.max_num_running_reqs
        self.running, self.max_num_running_reqs = list(visible), places - len(hidden)
        try:
            output = super().schedule() if self.take_out is None else self._schedule_with_full_memory()
        finally:
            self.running, self.max_num_running_reqs = self.running + hidden, places

        for request in visible:
            if request.status == RequestStatus.PREEMPTED:  # scheduler.py:246-263
                request.spec_token_ids = []
                self.preempted += 1
        for name in output.num_scheduled_tokens:
            if name in self.open_answers:
                request = self.requests[name]
                (self.reading.add if request.num_computed_tokens < request.num_tokens else self.reading.discard)(name)
        self.released.clear()
        if hidden:  # it was counted over the visible answers only (scheduler.py:501-509)
            output.num_common_prefix_blocks = [0] * len(output.num_common_prefix_blocks)
        return output

    def _schedule_with_full_memory(self) -> Any:
        """For tests: a step in which the cache manager has no room when it is asked first. All else is the engine's own
        way with an answer that it takes out (scheduler.py:246-263)."""
        manager, self.take_out = self.kv_cache_manager, None
        allocate, asked = manager.allocate_slots, []

        def full_once(*args: Any, **kwargs: Any) -> Any:
            asked.append(True)
            return allocate(*args, **kwargs) if len(asked) > 1 else None

        manager.allocate_slots = full_once
        try:
            return super().schedule()
        finally:
            del manager.allocate_slots

    def _make_cached_request_data(self, request: Request, *args: Any, **kwargs: Any) -> Any:
        """scheduler.py:586. Adds what the worker needs for repair 1. It travels in the record, because a worker in another
        process sees nothing else of the scheduler."""
        record = super()._make_cached_request_data(request, *args, **kwargs)
        known = self.open_answers.get(request.request_id)
        if known is not None:
            record.known = known
            record.unseen = request._all_token_ids[known:]
            self.open_answers[request.request_id] = request.num_tokens
        return record

    def _free_request(self, request: Request) -> Any:
        """scheduler.py:906, called when an answer ends and when it is closed"""
        self.open_answers.pop(request.request_id, None)
        self.released.discard(request.request_id)
        self.reading.discard(request.request_id)
        return super()._free_request(request)


# ---- the worker ----

def add_unseen_tokens(runner: Any, output: Any) -> None:
    """Repair 1, before _update_states: the output tokens of each open answer become those of the scheduler."""
    for record in output.scheduled_cached_reqs:
        unseen = getattr(record, "unseen", None)
        if unseen is not None:
            state = runner.requests[record.req_id]  # v1/worker/gpu_input_batch.py:24
            tokens = state.output_token_ids         # the batch holds the same list, so it is changed in place
            del tokens[record.known - len(state.prompt_token_ids):]
            tokens += unseen


def absent_answers(runner: Any, output: Any) -> list[str]:
    """Before _update_states: the answers with drafts that were not in the batch of the step before."""
    return [name for name in output.scheduled_spec_decode_tokens if name not in runner.input_batch.req_id_to_index]


def place_drafts(runner: Any, output: Any, absent: Iterable[str]) -> None:
    """Repair 2, after _update_states: writes what gpu_model_runner.py:495-507 writes for the other answers."""
    batch = runner.input_batch
    for name in absent:
        row, drafts = batch.req_id_to_index[name], output.scheduled_spec_decode_tokens[name]
        start = int(batch.num_tokens_no_spec[row])
        batch.token_ids_cpu[row, start:start + len(drafts)] = drafts
        batch.num_tokens[row] = start + len(drafts)


class InputRecorder:
    """Keeps what a GPUModelRunner puts into the forward pass, for each request of each step, while it is on."""

    def __init__(self, runner: Any) -> None:
        self.runner, self.on = runner, False
        self.steps: list[dict[str, tuple[int, list[int], bool]]] = []
        self.prepare_inputs = runner._prepare_inputs
        runner._prepare_inputs = self._prepare_inputs                     # gpu_model_runner.py:552

    def _prepare_inputs(self, output: Any) -> Any:
        prepared = self.prepare_inputs(output)
        if self.on:
            tokens = self.runner.input_ids[:output.total_num_scheduled_tokens].tolist()
            places = self.runner.positions[:output.total_num_scheduled_tokens].tolist()
            fresh = {record.req_id for record in output.scheduled_new_reqs}
            fresh |= {record.req_id for record in output.scheduled_cached_reqs if record.resumed_from_preemption}
            step, start = {}, 0
            for name in self.runner.input_batch.req_ids:
                end = start + output.num_scheduled_tokens[name]
                if places[start:end] != list(range(places[start], places[start] + end - start)):
                    raise RuntimeError("the places of the input are not in a row")
                step[name] = (places[start], tokens[start:end], name in fresh)
                start = end
            self.steps.append(step)
        return prepared

    def take(self) -> list[dict[str, tuple[int, list[int], bool]]]:
        """For each step since the last call: request id -> first place, tokens, and whether its reading began anew."""
        found, self.steps = self.steps, []
        return found


class OpenRunner:
    """The changes of one GPUModelRunner. They are set on the object and not on its class, so that another engine in the
    same process keeps the functions of vLLM."""

    def __init__(self, runner: Any) -> None:
        self.runner, self.update_states = runner, runner._update_states
        self.recorder = InputRecorder(runner)
        runner._update_states = self._update_states                       # gpu_model_runner.py:329
        runner.generate_draft_token_ids = self._no_drafts_of_its_own      # gpu_model_runner.py:1556

    def _update_states(self, output: Any) -> None:
        absent = absent_answers(self.runner, output)
        add_unseen_tokens(self.runner, output)
        self.update_states(output)
        place_drafts(self.runner, output, absent)

    @staticmethod
    def _no_drafts_of_its_own(sampled: list, _: Any) -> list[list[int]]:
        return [[] for _ in sampled]


class OpenWorker:
    """Becomes a base of the worker class in each worker process (worker/worker_base.py:572-588). It may only add names.
    Each function is called through collective_rpc and answers for its own process."""

    def open_answers_install(self) -> None:
        if not isinstance(getattr(self.model_runner, "open_answers", None), OpenRunner):
            self.model_runner.open_answers = OpenRunner(self.model_runner)

    def open_answers_record(self, on: bool) -> None:
        self.model_runner.open_answers.recorder.on = on
        self.model_runner.open_answers.recorder.take()

    def open_answers_inputs(self) -> list[dict[str, tuple[int, list[int], bool]]]:
        return self.model_runner.open_answers.recorder.take()

    def open_answers_process(self) -> tuple[int, int]:
        """The number of the process that this worker runs in, and its threads."""
        import torch

        return os.getpid(), torch.get_num_threads()


def engine_arguments(arguments: Mapping[str, Any], compare: bool = True) -> dict[str, Any]:
    """The arguments of LLM for an engine with open answers. compare=False: an engine that is given no drafts.

    worker_cls has the value that "auto" stands for here. With "auto", this version refuses each speculative_config on
    this kind of GPU (platforms/rocm.py:296-312); its code for the comparison runs on it all the same."""
    more = dict(scheduler_cls="open_answer.OpenScheduler",          # engine/arg_utils.py:413, v1/engine/core.py:91
                worker_extension_cls="open_answer.OpenWorker",      # engine/arg_utils.py:422
                worker_cls="vllm.v1.worker.gpu_worker.Worker")
    if compare:
        # it turns the comparison on (v1/worker/gpu_model_runner.py:156-171); its own drafts are replaced by none
        more["speculative_config"] = {"method": "ngram", "num_speculative_tokens": MAX_DRAFTS // 2, "prompt_lookup_max": 1,
                                      "prompt_lookup_min": 1}
    else:
        more["enable_prefix_caching"] = False
    return {**arguments, **more}


# ---- what a program calls ----

class OpenAnswers:
    """The open answers of one engine. A name is any value that the caller chooses; it is free again after the end."""

    def __init__(self, llm: Any) -> None:
        self.llm, self.engine = llm, llm.llm_engine                          # entrypoints/llm.py:243
        self.scheduler = self.engine.engine_core.engine_core.scheduler       # v1/engine/core_client.py:223, core.py:107
        if not isinstance(self.scheduler, OpenScheduler):
            raise TypeError("the engine was not built with the arguments of engine_arguments()")
        llm.collective_rpc("open_answers_install")                           # entrypoints/llm.py:477
        self.compares = self.engine.vllm_config.speculative_config is not None
        self.ids: dict[Hashable, str] = {}
        self.names: dict[str, Hashable] = {}
        self.asked = 0
        self.texts: dict[Hashable, str] = {}  # new text of the last step
        self.given: set[Hashable] = set()     # answers with tokens of give() that no step has read yet

    @property
    def preempted(self) -> int:
        return self.scheduler.preempted

    @property
    def open(self) -> list[Hashable]:
        return list(self.ids)

    def ask(self, name: Hashable, prompt: list[int], limit: int, *, ignore_eos: bool = False, text: bool = True) -> None:
        """A new question. It is read in the next step. limit: most tokens of the answer. text=False: token ids only."""
        if name in self.ids:
            raise ValueError(f"the answer {name!r} is open")
        request_id = f"open-{self.asked}"
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=limit, detokenize=text, skip_special_tokens=True,
                                output_kind=RequestOutputKind.DELTA, ignore_eos=ignore_eos)
        self.engine.add_request(request_id, TokensPrompt(prompt_token_ids=prompt), params)  # v1/engine/llm_engine.py:183
        self.asked += 1
        self.ids[name], self.names[request_id] = request_id, name
        self.scheduler.open_answers[request_id] = len(prompt)

    def step(self, drafts: Mapping[Hashable, Sequence[int]]) -> dict[Hashable, tuple[list[int], bool, str | None]]:
        """One engine step with the new questions and the released answers, each with its drafts (none: an empty list).

        Returns the new tokens of each answer that got some, whether it ended, and the reason. An answer that the engine
        took out for lack of memory gets nothing in that step. Its drafts are dropped, it is read again as soon as there
        is room, and the step that reads its last token gives one token, whether it was released or not."""
        requests, reading = self.scheduler.requests, self.scheduler.reading
        released = []
        for name, tokens in drafts.items():
            request_id = self._id(name)
            if tokens and not self.compares:
                raise ValueError("this engine does not compare drafts")
            if len(tokens) > MAX_DRAFTS:
                raise ValueError(f"{len(tokens)} drafts, at most {MAX_DRAFTS} are possible")
            released.append((request_id, tokens))
        for request_id, tokens in released:
            request = requests[request_id]
            can_check = request.status == RequestStatus.RUNNING and request_id not in reading
            request.spec_token_ids = list(tokens) if can_check else []
            self.scheduler.released.add(request_id)
        self.texts, results = {}, {}
        for output in self.engine.step():                                    # v1/engine/llm_engine.py:224
            name = self.names.get(output.request_id)
            if name is None:
                raise RuntimeError("the engine served a request that is no open answer")
            part = output.outputs[0]
            results[name] = (list(part.token_ids), bool(output.finished), part.finish_reason)
            self.texts[name] = part.text
            if output.finished:
                del self.names[self.ids.pop(name)]
        self.given.difference_update(results)
        return results

    def follow(self, name: Hashable, tokens: list[int]) -> None:
        """The answer now has these tokens, prompt included. What differs is cut, and its places are computed again."""
        request = self._request(name)
        old = request._all_token_ids
        shorter = min(len(old), len(tokens))
        common = max(0, shorter - NEAR_THE_END)
        if old[:common] != tokens[:common]:
            low, high = 0, common                       # the first `low` tokens agree, the first `high` do not
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (middle, high) if old[low:middle] == tokens[low:middle] else (low, middle)
            common = low
        while common < shorter and old[common] == tokens[common]:
            common += 1
        self._put(request, common, tokens[common:])

    def give(self, name: Hashable, tokens: list[int]) -> None:
        """From the first place that is not computed yet, i.e., that of the last token, the answer has these tokens. The
        step that reads them gives one new token. So n tokens are n positions, as in a check with n - 1 drafts. A step must
        read them before the next call, which would replace them."""
        request = self._request(name)
        if not tokens:
            raise ValueError("no tokens")
        if name in self.given or request.num_computed_tokens < request.num_tokens - 1:
            raise RuntimeError(f"the answer {name!r} has tokens that no step has read yet")
        self._put(request, request.num_computed_tokens, tokens)
        self.given.add(name)

    def computed(self, name: Hashable) -> int:
        """Places of the answer, prompt included, that stand in the cache."""
        return self._request(name).num_computed_tokens

    def close(self, name: Hashable) -> None:
        """The client leaves."""
        request_id = self._id(name)
        self.engine.abort_request([request_id])                              # v1/engine/llm_engine.py:177
        del self.ids[name], self.names[request_id]
        self.given.discard(name)

    def preempt(self, name: Hashable) -> None:
        """For tests: the next step takes this answer out as the engine does when the memory runs out. The answer gets
        nothing in that step, and drafts that come with it are dropped. The step after it reads the answer again."""
        self._request(name)
        self.scheduler.take_out = self._id(name)

    # -- inside --

    def _id(self, name: Hashable) -> str:
        if name not in self.ids:
            raise KeyError(f"no open answer {name!r}")
        return self.ids[name]

    def _request(self, name: Hashable) -> Request:
        """An answer whose known tokens may be changed: it is in the memory, and nothing of it is left to read."""
        request_id = self._id(name)
        request = self.scheduler.requests[request_id]
        if request.status != RequestStatus.RUNNING or request_id in self.scheduler.reading:
            raise RuntimeError(f"the answer {name!r} is not read yet")
        return request

    def _put(self, request: Request, common: int, tokens: list[int]) -> None:
        """The first `common` tokens stay, and these come behind them. What is refused is refused before anything changes."""
        prompt, scheduler = request.num_prompt_tokens, self.scheduler
        if common < prompt:
            raise ValueError("the prompt cannot change")
        if common + len(tokens) <= prompt:
            raise ValueError("an answer that is read has at least one token")
        computed = min(request.num_computed_tokens, common, common + len(tokens) - 1)
        old = self._old_blocks(request, computed)
        if any(block.ref_cnt > 1 for _, blocks in old for block in blocks):
            raise RuntimeError("another request uses a block that would change")
        del request._output_token_ids[common - prompt:], request._all_token_ids[common:]
        request.append_output_token_ids(tokens)                              # v1/request.py:108
        request.spec_token_ids = []
        request.num_computed_tokens = computed
        known = scheduler.open_answers
        known[request.request_id] = min(known[request.request_id], common)
        if scheduler.kv_cache_manager.enable_caching:
            self._forget_blocks(request, old)

    def _old_blocks(self, request: Request, computed: int) -> list[tuple[Any, list]]:
        """The blocks behind the first `computed` places that stand in the prefix cache, for each manager that has some."""
        cache, name = self.scheduler.kv_cache_manager, request.request_id
        if not cache.enable_caching:
            return []
        full = computed // cache.block_size
        return [(one, one.req_to_blocks[name][full:]) for one in cache.coordinator.single_type_managers  # v1/core/kv_cache_coordinator.py:35
                if one.num_cached_block.get(name, 0) > full]

    def _forget_blocks(self, request: Request, old: list[tuple[Any, list]]) -> None:
        """Takes the blocks that will be written again out of the prefix cache, where they stand under the old tokens."""
        cache = self.scheduler.kv_cache_manager
        full = request.num_computed_tokens // cache.block_size
        for one, blocks in old:
            for block in blocks:
                one.block_pool._maybe_evict_cached_block(block)              # v1/core/block_pool.py:234
            one.num_cached_block[request.request_id] = full
        del cache.req_to_block_hashes[request.request_id][full:]


# ---- what the worker read ----

class InputCheck:
    """Compares the input of the forward pass with the text that the caller knows, place by place.

    For each answer it keeps the token that stands behind each computed place, as the worker wrote it. Before a step the
    caller says what the answer should hold; after the step every place that is computed must hold this token. So a wrong
    token, a wrong place and a place that was wrongly taken as computed all show."""

    def __init__(self, answers: OpenAnswers) -> None:
        self.answers = answers
        self.held: dict[tuple[int, str], list[int]] = {}
        self.expected: dict[str, list[int]] = {}
        self.compared = self.wrong = 0
        answers.llm.collective_rpc("open_answers_record", args=(True,))

    def expect(self, name: Hashable, tokens: list[int]) -> None:
        """tokens: the committed text, prompt included, and the drafts of the next step"""
        self.expected[self.answers.ids[name]] = tokens

    def after_step(self) -> dict[Hashable, bool]:
        """Right or wrong, for each answer of the step that was expected. Call it once after each step."""
        verdict: dict[str, bool] = {}
        for worker, steps in enumerate(self.answers.llm.collective_rpc("open_answers_inputs")):
            for step in steps:
                for request_id, (first, tokens, fresh) in step.items():
                    if request_id not in self.expected:
                        continue
                    text, key = self.expected[request_id], (worker, request_id)
                    if fresh:  # places before the first one come from the prefix cache of the engine
                        self.held[key] = text[:first]
                    held = self.held.setdefault(key, [])
                    right = first <= len(held)
                    held[first:] = tokens
                    right = right and held == text[:len(held)]
                    verdict[request_id] = verdict.get(request_id, True) and right
                    self.compared += 1
                    self.wrong += not right
        names = {self.answers.names.get(i, i): right for i, right in verdict.items()}
        self.expected = {}
        return names

    def stop(self) -> None:
        self.answers.llm.collective_rpc("open_answers_record", args=(False,))
