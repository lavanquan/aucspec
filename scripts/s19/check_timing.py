"""Correct tokens and times of a check of drafted tokens, for one target.

  check_timing.py --target 7b|14b|32b --check today|open --contexts 300[,2000] --out-dir DIR [--target-process same|own] [--dry-run]

--check open: the answer stays open in the engine between two checks (open_answer.py).
--check today: a new request for each check, as in the earlier runs, and the same with the scores of all requests in one
batch (batched_scores.py), which is called `a` here. Both need a target on one GPU.

First the tokens (correct_tokens.py): the trial of each check against ordinary decoding. If the worker read a wrong token
in a check, this check is a PROBLEM and is not timed; the other kinds go on. Any other failure of the trial is a PROBLEM
too, and all timings go on.

Then the times, for each context length L. The target writes 288 tokens behind prompts of L - 135 tokens. Then come 31
calls, of which the first is dropped; the context grows by 9 tokens of this text from call to call.

  kind         --check  what is timed
  today, a     today    a check of `size` requests with `drafts` drafted tokens each; the same texts for both
  split        today    today's check with a synchronisation around three of its parts: state, forward, loop
  open         open     a check of `size` open answers with `drafts` drafted tokens each
  equal        open     beside each open call, with the same answers at the same place: each answer is given drafts + 1
                        known tokens and gives one new one
  equal_step   open     a step with `size` answers that get one token each, by the ordinary path of the same engine
  open_part    open     64 open answers, of which `size` are checked; the others wait
  step         both     an ordinary step with `size` answers, as in step_timing.py
  read         both     a check of 16 answers with 8 drafts and one new question, which is read
  read_without both     the same check without the question
  a_read, a_read_without   today   the same two with the scores of all requests in one batch
  agreement    open     at 2,000 tokens: the draft model beside the answers of the target, on one more GPU

The drafts are the next tokens of the text; the ninth and all later ones are wrong. A time runs from the drafts in
Python lists to the committed tokens in Python lists. Where the 95% interval of the median of open / equal is wider than
0.02 after 30 calls, two more rounds with other texts follow at the end of the run. None
of them begins later than 38 minutes after the start.

The first line of check.txt is OK, PROBLEM, or PROBLEM CHECK with the names of the checks that failed the trial, if nothing
else is wrong. In a dry run DRY RUN stands before it.

DIR must exist and be empty. Files: timing.csv.gz, tokens.csv.gz, differences.csv.gz, places.csv, inputs.csv, gc.csv,
meta.json, check.txt, and matches.csv.gz at 2,000 tokens. They are written after each part.

Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if it did not start.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correct_tokens as ct  # noqa: E402
import s19_common as s19  # noqa: E402

import ordinary_decoding as od  # noqa: E402
import step_timing as st  # noqa: E402

sc = s19.sc

SIZES = {300: (1, 4, 8, 11, 16, 28, 32, 48, 64, 128), 2000: (1, 4, 8, 16, 32, 64)}
DRAFTS = {300: (0, 4, 8, 12, 16), 2000: (8, 12)}
MOST_ANSWERS, MOST_ANSWERS_DRAFTS = 128, (4, 8)
EQUAL_STEP_SIZES = {300: (36, 72, 99, 144, 252), 2000: (72, 144)}
PART_OF, PART_SIZES, PART_DRAFTS = 64, (8, 16, 32), 8
TODAY_SIZES = {300: (1, 4, 8, 11, 16, 32, 64), 2000: (1, 4, 8, 16, 32, 64)}
TODAY_DRAFTS = {300: (0, 8, 16), 2000: (8,)}
SPLIT_SIZES, SPLIT_DRAFTS = (1, 8, 16, 32, 64), 8
STEP_SIZES = (8, 16, 32, 64, 128)
READ_ANSWERS, READ_DRAFTS = 16, 8
READ_KINDS = {"open": ("read", "read_without"), "today": ("read", "read_without"), "a": ("a_read", "a_read_without")}
RIGHT = 8                       # drafts from the ninth on are wrong
CALLS, GROWTH, BEFORE, WRITTEN = st.CHECK_CALLS, st.CHECK_GROWTH, st.CHECK_BEFORE, st.WRITTEN
ROOM = 40                       # places behind the text that an answer may reach
WIDE, MORE_ROUNDS = 0.02, 2
PROMPTS = {"7b": 64, "14b": 64, "32b": 32}
SEED = 5200
MAY_BE_MISSING = {("open", 128), ("equal", 128), ("step", 128)}


# ---- processes ----

OWN_PROCESS = {"distributed_executor_backend": "mp"}  # vLLM then starts a worker process for one GPU too (config.py:1949)
ASKED = {"same": "none", "own": "target"}             # --target-process -> the model that was asked to have a process of its own


def process_of(llm: Any) -> tuple[int | None, int | None]:
    """Process number and threads of the first worker of an engine with open answers. None: there is no such engine."""
    return llm.collective_rpc("open_answers_process")[0] if llm is not None else (None, None)


def processes_of(asked: str, target_llm: Any, draft_llm: Any = None) -> dict[str, Any]:
    """The record of a run for meta.json, written after both engines are loaded. asked: none, target or draft."""
    import torch

    (target_pid, target_threads), (draft_pid, draft_threads) = process_of(target_llm), process_of(draft_llm)
    return {"asked": asked, "main_pid": os.getpid(), "target_pid": target_pid, "draft_pid": draft_pid,
            "main_threads": torch.get_num_threads(), "target_threads": target_threads, "draft_threads": draft_threads}


def process_problems(processes: dict[str, Any], dies: int = 1) -> list[str]:
    """Whether each model runs where it was asked to run. A target on several GPUs has workers without being asked."""
    main, problems = processes["main_pid"], []
    for model, name in (("target", "target"), ("draft", "draft model")):
        pid = processes[f"{model}_pid"]
        if processes["asked"] == model:
            if pid is None or pid == main:
                problems.append(f"the {name} was asked for in a process of its own, but it runs in process {pid} and the main "
                                f"program in process {main}")
        elif pid not in (None, main) and (model == "draft" or dies == 1):
            problems.append(f"the {name} was asked for in the main program, process {main}, but it runs in process {pid}")
    return problems


def sort_process_problems(problems: list[str], dry_run: bool) -> tuple[list[str], list[str]]:
    """Problems and notes. A dry run cannot start a worker, so there it is only a note."""
    return ([], [f"a dry run starts no worker: {problem}" for problem in problems]) if dry_run else (problems, [])


# ---- the models on the cluster ----

class OpenBench(st.Bench):
    """The target with the open check. The other parts of st.Bench are used as they are."""

    own_process = "none"  # the model that was asked to have a process of its own

    def __init__(self, name: str, contexts: list[int], target_process: str = "same", eager: bool = False) -> None:
        self.own_process = ASKED[target_process]
        self.target = sc.TARGETS[name]
        self.model, self.folder = self.found(self.target.models)
        self.dies = self.target.dies
        from edge_specsim.target_client import _hf_token  # first: it makes vLLM importable beside this transformers
        import open_answer
        from vllm import LLM

        self.config = od.read_config()
        models = self.config["models"]
        self.arguments = open_answer.engine_arguments(dict(
            model=self.model,
            tensor_parallel_size=self.dies,
            gpu_memory_utilization=s19.memory_share(name, contexts),
            max_model_len=st.MAX_MODEL_LEN,
            max_logprobs=5,
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=eager or bool(models.get("target_enforce_eager", False)),
            generation_config="vllm",
            enable_prefix_caching=True,
            **(OWN_PROCESS if target_process == "own" else {}),
        ))
        recorded = json.loads(json.dumps(self.arguments))  # the engine writes into speculative_config
        self.llm = LLM(**self.arguments, hf_token=_hf_token())
        self.arguments = recorded
        self.tokenizer = self.llm.get_tokenizer()
        self.engine = od.VllmEngine.around(self.llm, self.arguments)
        self.answers = open_answer.OpenAnswers(self.llm)
        self.input_check = open_answer.InputCheck
        self._worker = None

    def processes(self) -> dict[str, Any]:
        return processes_of(self.own_process, self.llm)

    @staticmethod
    def found(models: tuple[str, ...]) -> tuple[str, Path]:
        found = sc.find_weights(models, os.environ.get("HF_HUB_CACHE"))
        if isinstance(found, list):
            raise RuntimeError("; ".join(found))
        return found

    def articles(self) -> Iterator[str]:
        """All articles twice. The further blocks of the draft model may need more text than there is. The pieces of the second
        time begin with other tokens, since step_timing.py cuts no piece that begins like an earlier one."""
        for _ in range(2):
            yield from super().articles()

    def build(self, prompt: str) -> list[int]:
        return list(self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True))


class TodayBench(st.Bench):
    """The target with today's check, as in the s18 kit."""

    def __init__(self, name: str, contexts: list[int]) -> None:
        super().__init__(name)
        self.prepare()

    def processes(self) -> dict[str, Any]:
        """The verifier of the earlier runs has no function that names its process."""
        return processes_of("none", None)

    def prepare(self) -> None:
        import batched_scores
        import open_answer

        self.llm = self.verifier.llm
        self.recorder = open_answer.InputRecorder(batched_scores.runner_of(self.llm))
        self.scores = batched_scores.BatchedScores(self.llm)
        self.part_timer = batched_scores.PartTimer


def best_five(llm: Any, context: list[int]) -> dict[int, float]:
    """The best five tokens behind a context and their log probabilities, from an ordinary step of one request."""
    from vllm import SamplingParams

    config = llm.llm_engine.processor.model_config  # v1/engine/processor.py:40; the limit is read for each request
    kept, config.max_logprobs = config.max_logprobs, max(5, config.max_logprobs)
    try:
        output = llm.generate([{"prompt_token_ids": context}], SamplingParams(temperature=0.0, max_tokens=1, logprobs=5,
                                                                              detokenize=False), use_tqdm=False)[0]
    finally:
        config.max_logprobs = kept
    scores = sorted(((entry.logprob, token) for token, entry in output.outputs[0].logprobs[0].items()), reverse=True)
    return {int(token): float(value) for value, token in scores[:5]}


# ---- the measurements ----

def interval_of_the_median(values: list[float]) -> tuple[float, float]:
    """95% interval from the order of the values: for 30 of them the 10th and the 21st."""
    ordered, count = sorted(values), len(values)
    below, tail = -1, 0.0
    chance = 0.5 ** count
    while tail + chance <= 0.025:  # number of values that may lie below the median by chance
        tail += chance
        below += 1
        chance = chance * (count - below) / (below + 1)
    if below < 0:
        return ordered[0], ordered[-1]
    return ordered[below], ordered[count - 1 - below]


class CheckTimings(st.Timings):
    def __init__(self, bench: Any, check: str, folder: Path, streams: Any, timer: Callable[[], float], watch: od.CollectionLog,
                 dry_run: bool) -> None:
        super().__init__(bench, folder, streams, timer, watch)
        self.stopped: str | None = None
        self.ended: list[int] = []
        self.preempted = 0  # answers that the trial of the tokens took out of the memory
        self.check, self.dry_run = check, dry_run
        self.record: ct.Record | None = None
        self.outcomes: dict[str, ct.Outcome] = {}
        self.random = random.Random(f"check timing {check}")
        self.not_timed: set[str] = set()  # checks for which the worker read a wrong token

    # -- helpers --

    def _row(self, context: int, kind: str, size: int, drafts: int, round_: int, repeat: int, ms: float, positions: int,
             accepted: Any = "", parts: dict[str, float] | None = None) -> list:
        parts = parts or {}
        return [context, kind, size, drafts, round_, repeat, ms, positions, accepted, "", "", "",
                *(parts.get(name, "") for name in ("state", "forward", "loop"))]

    def _texts(self, size: int, context: int) -> list[list[int]]:
        """Prompts of L - 135 tokens and what the target writes behind them."""
        self._fits(size, context - BEFORE + WRITTEN + ROOM)
        prompts = [self.pieces.take(context - BEFORE) for _ in range(size)]
        return [prompt + written for prompt, written in zip(prompts, self._write(prompts, WRITTEN, True))]

    def _drafts(self, text: list[int], start: int, count: int) -> list[int]:
        """The next tokens of the text; from the ninth on another token, so that the engine takes at most eight."""
        words = len(self.bench.tokenizer)
        return [token if k < RIGHT else (token + 1) % words for k, token in enumerate(text[start:start + count])]

    def _timed(self, work: Callable[[], Any]) -> tuple[Any, float]:
        self.watch.step += 1
        self.watch.billed = True
        try:
            start = self.timer()
            result = work()
            end = self.timer()
        finally:
            self.watch.billed = False
        return result, 1000.0 * (end - start)

    @staticmethod
    def _place(context: int, call: int) -> int:
        """Tokens of the text, prompt included, before call 1, 2, ..."""
        return context - BEFORE + GROWTH * (call - 1)

    # -- ordinary steps --

    def ordinary(self, context: int, size: int, kind: str) -> list[list]:
        return [[context, kind, size, 0, 0, row[3], row[4], size, "", *row[5:8], "", "", ""] for row in self.steps(context, size)]

    # -- open answers --

    def _ask(self, texts: list[list[int]], context: int) -> None:
        """Opens one answer for each text and lets the engine read the prompts. Not timed."""
        answers = self.bench.answers
        for name, text in enumerate(texts):
            # one token less than before the first call, since an answer that is read has a token of its own
            answers.ask(name, text[:context - BEFORE - 1], WRITTEN + ROOM, ignore_eos=True)
        seen: set[int] = set()
        while len(seen) < len(texts):
            seen |= set(answers.step({}))
            if len(seen) < len(texts) and not answers.scheduler.waiting and not answers.scheduler.reading:
                raise RuntimeError("a question was not read")

    def _close(self) -> None:
        for name in self.bench.answers.open:
            self.bench.answers.close(name)

    def _move(self, texts: list[list[int]], place: int, names: list[int]) -> None:
        """Afterwards the answers have the first `place` tokens of their text, and only the last one is not computed yet."""
        answers = self.bench.answers
        behind = [name for name in names if answers.computed(name) < place - 1]
        for name in behind:
            answers.follow(name, texts[name][:place - 1])
        if behind:
            answers.step({name: [] for name in behind})
        for name in names:
            answers.follow(name, texts[name][:place])

    def _checked(self, texts: list[list[int]], place: int, names: list[int], drafts: int) -> tuple[float, int]:
        """One timed check. Returns ms and the number of accepted drafts."""
        tokens = {name: self._drafts(texts[name], place, drafts) for name in names}
        results, ms = self._timed(lambda: self.bench.answers.step(tokens))
        self._all_served(results, names)
        return ms, sum(len(new) - 1 for new, _, _ in results.values())

    def _all_served(self, results: dict, names: list[int]) -> None:
        if set(results) != set(names):
            raise RuntimeError(f"{len(results)} of {len(names)} answers were served in a timed step")
        if self.bench.answers.preempted != self.preempted:
            raise RuntimeError("an answer was taken out of the memory in a timed part")

    def open_checks(self, context: int, size: int, drafts: int, texts: list[list[int]], round_: int) -> list[list]:
        answers, names, rows = self.bench.answers, list(range(size)), []
        self._ask(texts, context)
        try:
            for call in range(1, CALLS + 1):
                place = self._place(context, call)
                times: dict[str, tuple[float, Any]] = {}
                for kind in ("open", "equal") if call % 2 else ("equal", "open"):
                    self._move(texts, place, names)
                    if kind == "open":
                        times[kind] = self._checked(texts, place, names, drafts)
                    else:
                        known = {name: texts[name][place - 1:place + drafts] for name in names}

                        def equal() -> dict:
                            for name, tokens in known.items():
                                answers.give(name, tokens)
                            return answers.step(dict.fromkeys(names, ()))
                        results, ms = self._timed(equal)
                        self._all_served(results, names)
                        if any(len(new) != 1 for new, _, _ in results.values()):
                            raise RuntimeError("an equal step gave another number than one token")
                        times[kind] = ms, ""
                if call > 1:
                    rows += [self._row(context, kind, size, drafts, round_, call, *times[kind][:1], size * (drafts + 1), times[kind][1])
                             for kind in ("open", "equal")]
            return rows
        finally:
            self._close()

    def open_pairs(self, context: int, size: int) -> None:
        """All draft lengths of one size with the same texts."""
        lengths = MOST_ANSWERS_DRAFTS if size == MOST_ANSWERS else DRAFTS[context]
        turn = SIZES[context].index(size) % len(lengths)
        self._pairs(context, size, lengths[turn:] + lengths[:turn], 0)

    def further_rounds(self, contexts: list[int]) -> None:
        """Two more rounds with other texts for the draft lengths whose ratio is not sharp after the first one. They come last
        and stop by themselves, since everything else of the run would be lost at the time limit."""
        for context in contexts:
            for size in SIZES[context]:
                timed = sorted({row[3] for row in self.rows if row[:3] == [context, "open", size]})
                lengths = tuple(drafts for drafts in timed if self._ratio_is_wide(context, size, drafts))
                for round_ in range(1, 1 + MORE_ROUNDS if lengths else 1):
                    if s19.time_is_short():
                        self.notes.append(f"no further round of open and equal from round {round_} of size {size} at context {context} "
                                          "on: the time limit is near")
                        return
                    self._part(lambda: self._pairs(context, size, lengths, round_),
                               f"round {round_} of open and equal {size} at context {context}")

    def _pairs(self, context: int, size: int, lengths: tuple[int, ...], round_: int) -> None:
        texts = self._texts(size, context)
        for drafts in lengths:
            self.rows += self.open_checks(context, size, drafts, texts, round_)
            gc.collect()

    def _ratio_is_wide(self, context: int, size: int, drafts: int) -> bool:
        ms = {(row[1], row[5]): row[6] for row in self.rows if row[0] == context and row[2:5] == [size, drafts, 0]}
        low, high = interval_of_the_median([time / ms["equal", call] for (kind, call), time in ms.items() if kind == "open"])
        return high - low > WIDE

    def open_part(self, context: int) -> None:
        """Checks of 8, 16 or 32 of 64 open answers. Before each one, all answers are moved to the same place, and as many
        other ones are checked. So the answers of a timed check were not in the step before it."""
        texts, everyone = self._texts(PART_OF, context), list(range(PART_OF))
        for size in PART_SIZES:
            self._ask(texts, context)
            rows = []
            try:
                for call in range(1, CALLS + 1):
                    place = self._place(context, call)
                    self._move(texts, place, everyone)
                    drawn = self.random.sample(everyone, 2 * size)
                    self.bench.answers.step({name: self._drafts(texts[name], place, PART_DRAFTS) for name in drawn[size:]})
                    ms, accepted = self._checked(texts, place, drawn[:size], PART_DRAFTS)
                    if call > 1:
                        rows.append(self._row(context, "open_part", size, PART_DRAFTS, 0, call, ms, size * (PART_DRAFTS + 1), accepted))
                    self._move(texts, place, drawn)
            finally:
                self._close()
            self.rows += rows
            gc.collect()

    def open_reading(self, context: int) -> list[list]:
        texts, names, rows = self._texts(READ_ANSWERS, context), list(range(READ_ANSWERS)), []
        length = s19.PROMPT_OF_A_QUESTION[context]
        self._fits(READ_ANSWERS + 1, max(context - BEFORE + WRITTEN + ROOM, length + ROOM))
        answers = self.bench.answers
        self._ask(texts, context)
        try:
            for call in range(1, CALLS + 1):
                place = self._place(context, call)
                for kind in ("read", "read_without") if call % 2 else ("read_without", "read"):
                    self._move(texts, place, names)
                    drafts = {name: self._drafts(texts[name], place, READ_DRAFTS) for name in names}
                    question = self.pieces.take(length) if kind == "read" else None

                    def step() -> dict:
                        if question:
                            answers.ask("question", question, ROOM, ignore_eos=True)
                        return answers.step(drafts)
                    results, ms = self._timed(step)
                    self._all_served(results, names + ["question"] * bool(question))
                    if question:
                        answers.close("question")
                    if call > 1:
                        rows.append(self._row(context, kind, READ_ANSWERS, READ_DRAFTS, 0, call, ms,
                                              READ_ANSWERS * (READ_DRAFTS + 1) + (length if question else 0)))
            return rows
        finally:
            self._close()

    # -- today's check --

    def _verify(self, contexts: list[list[int]], drafts: list[list[int]]) -> tuple[list, float]:
        requests = [self._request(i, context, tokens, st.REMAINING) for i, (context, tokens) in enumerate(zip(contexts, drafts))]
        return self._timed(lambda: self.bench.verify(requests))

    @staticmethod
    def _request(number: int, context: list[int], drafts: list[int], left: int) -> tuple:
        from edge_specsim.models import DraftResult

        return context, DraftResult(client_id=number, token_ids=drafts, draft_logprobs=[], text="", latency_ms=0.0, worker_id=-1,
                                    distribution_payload="delta_proposal"), left

    def today_checks(self, context: int, size: int) -> None:
        """Today's check and the one with batched scores, call by call beside each other, with the same texts."""
        texts = self._texts(size, context)
        lengths, place = TODAY_DRAFTS[context], TODAY_SIZES[context].index(size)
        turn = place % len(lengths)
        kinds = [kind for kind in (("today", "a") if place % 2 else ("a", "today")) if kind not in self.not_timed]
        for drafts in lengths[turn:] + lengths[:turn]:
            self.bench.set_tail(drafts + 1)
            for kind in kinds:  # each kind has 31 calls of its own, since a call finds the text of the last one cached
                rows: list[list] = []
                self._calls(kind, context, size, drafts, texts, rows)
                self.rows += rows
                gc.collect()

    def _calls(self, kind: str, context: int, size: int, drafts: int, texts: list[list[int]], rows: list[list]) -> None:
        """31 calls whose context grows by 9 tokens. The prefix cache is emptied before the first one, so that each kind
        finds only what it has computed itself."""
        parts = None
        if not self.bench.engine._scheduler.reset_prefix_cache():  # v1/core/sched/scheduler.py:936
            raise RuntimeError("the prefix cache was not emptied")
        if kind == "a":
            self.bench.scores.on()
        if kind == "split":
            parts = self.bench.part_timer(self.bench.llm, self.timer)
            parts.start()
        try:
            for call in range(1, CALLS + 1):
                place = self._place(context, call)
                results, ms = self._verify([text[:place] for text in texts], [self._drafts(text, place, drafts) for text in texts])
                times = parts.take() if parts else None
                if call > 1:
                    rows.append(self._row(context, kind, size, drafts, 0, call, ms, size * (drafts + 1),
                                          sum(result.accepted_length for result in results), times))
        finally:
            if parts:
                parts.stop()
            self.bench.scores.off()

    def split_checks(self, context: int, size: int) -> list[list]:
        rows: list[list] = []
        self.bench.set_tail(SPLIT_DRAFTS + 1)
        self._calls("split", context, size, SPLIT_DRAFTS, self._texts(size, context), rows)
        return rows

    def today_reading(self, context: int, check: str) -> list[list]:
        """The question enters as one more request of the check, with its prompt and without drafts."""
        texts, rows = self._texts(READ_ANSWERS, context), []
        length, kinds = s19.PROMPT_OF_A_QUESTION[context], READ_KINDS[check]
        self.bench.set_tail(READ_DRAFTS + 1)
        if check == "a":
            self.bench.scores.on()
        try:
            for call in range(1, CALLS + 1):
                place = self._place(context, call)
                for kind in kinds if call % 2 else kinds[::-1]:
                    contexts = [text[:place] for text in texts]
                    drafts = [self._drafts(text, place, READ_DRAFTS) for text in texts]
                    positions = READ_ANSWERS * (READ_DRAFTS + 1)
                    if kind == kinds[0]:
                        contexts, drafts, positions = contexts + [self.pieces.take(length)], drafts + [[]], positions + length
                    _, ms = self._verify(contexts, drafts)
                    if call > 1:
                        rows.append(self._row(context, kind, READ_ANSWERS, READ_DRAFTS, 0, call, ms, positions))
            return rows
        finally:
            self.bench.scores.off()

    # -- correct tokens --

    def _write_all(self, prompts: list[list[int]], limits: list[int]) -> list[list[int]]:
        """Ordinary decoding of all prompts together, each with its own limit."""
        additions = []
        for prompt, limit in zip(prompts, limits):
            additions += self._new_requests([prompt], limit, False)
        written: dict[str, list[int]] = {addition[0]: [] for addition in additions}
        for addition in additions:
            self.engine.add(*addition)
        left = len(written)
        while left:
            for request_id, tokens, _, finished, _, _ in self.engine.step():
                written[request_id] += tokens
                left -= finished
        return list(written.values())

    def tokens(self, prompts: int) -> None:
        texts = self.bench.question_prompts()[:prompts]
        record = self.record = ct.Record([self.bench.build(text) for text in texts])
        ct.write_references(record, self._write_all)
        words = len(self.bench.tokenizer)

        def again(context: list[int]) -> dict[int, float]:
            return best_five(self.bench.llm, context)
        record.compare("second", 0, again)
        if self.check == "open":
            input_check = self.bench.input_check(self.bench.answers)
            try:
                for number, drafts in enumerate(ct.DRAFTS):
                    ct.open_trial(record, self.bench.answers, input_check, drafts, SEED, words,
                                  ct.TAKEN_OUT // 3 + (number < ct.TAKEN_OUT % 3))
            finally:
                input_check.stop()
            checks = ("open",)
        else:
            checks = ("today", "a")
            self.bench.recorder.on = True
            try:
                for check in checks:
                    if check == "a":
                        self.bench.scores.on()
                    for drafts in ct.DRAFTS:
                        self.bench.set_tail(drafts + 1)
                        self.bench.recorder.take()
                        ct.today_trial(record, check, self._verify_trial, self._read_inputs, drafts, SEED, words)
            finally:
                self.bench.scores.off()
                self.bench.recorder.on = False
        for check in checks:
            for drafts in ct.DRAFTS:
                record.compare(check, drafts, again)
            self.outcomes[check] = record.outcome(check, places=check == "open")
        self.not_timed = {check for (check, _), (_, wrong) in record.inputs.items() if wrong}
        self.write_tokens()

    def _verify_trial(self, requests: list[tuple[list[int], list[int], int]]) -> list[tuple[list[int], bool]]:
        results = self.bench.verify([self._request(i, *request) for i, request in enumerate(requests)])
        return [(list(result.committed_token_ids), bool(result.reached_eos)) for result in results]

    def _read_inputs(self) -> list[tuple[int, list[int]]]:
        """What the worker read of each request of the last call. LLM.generate numbers the requests in their order."""
        read: dict[str, tuple[int, list[int]]] = {}
        for step in self.bench.recorder.take():
            for name, (first, tokens, _) in step.items():
                if name not in read:
                    read[name] = (first, list(tokens))
                elif first == read[name][0] + len(read[name][1]):  # a prompt that was read in several steps
                    read[name][1].extend(tokens)
                else:
                    raise RuntimeError("the parts of a prompt do not follow one another")
        return [read[name] for name in sorted(read, key=int)]

    # -- order and files --

    def run_all(self, contexts: list[int], prompts: int) -> None:
        self.write_state(contexts, "the trial of the tokens did not end")
        self.tokens(prompts)
        if self.check == "open":
            self.preempted = self.bench.answers.preempted
        for number, context in enumerate(contexts):
            self.write_state(contexts[:number], f"stopped at context {context}")
            for size in STEP_SIZES:
                self._measured(lambda: self.ordinary(context, size, "step"), f"step {size} at context {context}")
            self.write()
            (self._open_context if self.check == "open" else self._today_context)(context)
            self.write()
            if self.check == "open" and context == 2000:
                self.agreement(context)
                self.write()
        if self.check == "open" and "open" not in self.not_timed:
            self.write_state(contexts, "stopped in the further rounds of open and equal")
            self.further_rounds(contexts)
        self.stopped, self.ended = None, contexts

    def _part(self, part: Callable[[], None], what: str) -> None:
        self._measured(lambda: part() or [], what)
        self.write()

    def _open_context(self, context: int) -> None:
        for size in EQUAL_STEP_SIZES[context]:
            self._measured(lambda: self.ordinary(context, size, "equal_step"), f"equal_step {size} at context {context}")
        if "open" in self.not_timed:
            return
        for size in SIZES[context]:
            self._part(lambda: self.open_pairs(context, size), f"open and equal {size} at context {context}")
        if context == 300:
            self._part(lambda: self.open_part(context), f"open_part at context {context}")
        self._measured(lambda: self.open_reading(context), f"read at context {context}")

    def _today_context(self, context: int) -> None:
        for size in TODAY_SIZES[context]:
            self._part(lambda: self.today_checks(context, size), f"today and a {size} at context {context}")
        if context == 300 and "today" not in self.not_timed:
            for size in SPLIT_SIZES:
                self._measured(lambda: self.split_checks(context, size), f"split {size} at context {context}")
        for check in ("today", "a"):
            if check not in self.not_timed:
                self._measured(lambda: self.today_reading(context, check), f"{READ_KINDS[check][0]} at context {context}")

    def write_tokens(self) -> None:
        for name, columns, rows in (("tokens.csv.gz", ct.TOKEN_COLUMNS, self.record.token_rows()),
                                    ("differences.csv.gz", ct.DIFFERENCE_COLUMNS, self.record.difference_rows()),
                                    ("places.csv", ct.PLACE_COLUMNS, self.record.place_rows()),
                                    ("inputs.csv", ct.INPUT_COLUMNS, self.record.input_rows())):
            od.write_rows(self.folder / name, columns, rows)

    def write(self) -> None:
        od.write_rows(self.folder / "timing.csv.gz", s19.TIMING_COLUMNS, self.rows)
        if self.matches:
            od.write_rows(self.folder / "matches.csv.gz", st.MATCH_COLUMNS, self.matches)
        od.write_collections(self.folder, self.watch)

    def write_state(self, ended: list[int], stopped: str | None, notes: list[str] = []) -> list[str]:  # noqa: B006
        """check.txt for the contexts that ended. stopped: what stands there if the job is killed now."""
        self.stopped = stopped
        self.ended = ended
        wrong = {check: list(outcome.reasons) for check, outcome in self.outcomes.items() if outcome.reasons}
        for check in self.not_timed:
            wrong[check].append(f"the {check} check is not timed, since the worker read wrong tokens")
        problems = self.state + ([stopped] if stopped else []) + self.missing(ended)
        words = [f"the tokens of the {check} check: {outcome.word}" for check, outcome in self.outcomes.items()]
        words += [self.record.counts(check) for check in self.outcomes]
        s19.write_check(self.folder, problems, [*words, *self.notes, *self.stairs(ended), *notes], self.dry_run, wrong)
        return problems + list(wrong)

    def expected(self, context: int) -> dict[tuple[str, int, int], int]:
        """kind, size, drafts -> rows"""
        calls = CALLS - 1
        rows = {("step", size, 0): st.FULL_STEPS for size in STEP_SIZES}
        timed = [check for check in (("open",) if self.check == "open" else ("today", "a")) if check not in self.not_timed]
        rows |= {(kind, READ_ANSWERS, READ_DRAFTS): calls for check in timed for kind in READ_KINDS[check]}
        if self.check == "today":
            rows |= {(check, size, d): calls for check in timed for size in TODAY_SIZES[context] for d in TODAY_DRAFTS[context]}
            if context == 300 and "today" in timed:
                rows |= {("split", size, SPLIT_DRAFTS): calls for size in SPLIT_SIZES}
            return rows
        rows |= {("equal_step", size, 0): st.FULL_STEPS for size in EQUAL_STEP_SIZES[context]}
        if timed:
            rows |= {(kind, size, d): calls for kind in ("open", "equal") for size in SIZES[context]
                     for d in (MOST_ANSWERS_DRAFTS if size == MOST_ANSWERS else DRAFTS[context])}
            if context == 300:
                rows |= {("open_part", size, PART_DRAFTS): calls for size in PART_SIZES}
        return rows

    def missing(self, contexts: list[int]) -> list[str]:
        problems = []
        for context in contexts:
            for (kind, size, drafts), wanted in self.expected(context).items():
                count = sum(row[:4] == [context, kind, size, drafts] and not row[4] for row in self.rows)
                if count != wanted and (kind, size) not in MAY_BE_MISSING and kind != "equal_step":
                    problems.append(f"{kind} {size} with {drafts} drafts at context {context} has {count} rows, {wanted} expected")
            if self.check == "open" and context == 2000 and len({row[1] for row in self.matches}) != st.ACCEPTANCE_PROMPTS:
                problems.append(f"the agreement at context {context} is not complete")
        billed = sum(row[3] for row in self.watch.rows)
        if billed:
            problems.append(f"{billed} garbage collections in a timed part")
        return problems

    def stairs(self, contexts: list[int]) -> list[str]:
        """One line for each size and draft length of a check, as they are, without a fitted line."""
        found: dict[tuple, list[float]] = {}
        for context, kind, size, drafts, _, _, ms, *_ in self.rows:
            found.setdefault((context, kind, size, drafts), []).append(ms)
        lines = []
        for (context, kind, size, drafts), times in sorted(found.items()):
            if context in contexts and kind in ("today", "a", "open", "open_part"):
                line = (f"context {context}, {kind}, {size} requests, {drafts} drafts: {size * (drafts + 1)} positions, median "
                        f"{statistics.median(times):.2f} ms, mean {statistics.fmean(times):.2f} ms")
                equal = found.get((context, "equal", size, drafts))
                lines.append(line + (f", equal step {statistics.median(equal):.2f} ms" if equal and kind != "today" else ""))
        return lines


# ---- one target ----

def parse_contexts(text: str) -> list[int]:
    words = text.split(",")
    if not all(word.isdigit() for word in words) or len(set(words)) != len(words) or not set(map(int, words)) <= set(s19.CONTEXTS):
        raise argparse.ArgumentTypeError(f"expected some of {','.join(map(str, s19.CONTEXTS))}, got {text!r}")
    return [int(word) for word in words]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(sc.TARGETS))
    ap.add_argument("--check", required=True, choices=("today", "open"))
    ap.add_argument("--contexts", required=True, type=parse_contexts)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-process", choices=("same", "own"), default="same",
                    help="own: the target runs in one worker process; only for --check open")
    ap.add_argument("--dry-run", action="store_true", help="with stand-ins for the GPU, the models and the clock")
    return ap


def prepare_paths() -> None:
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # a worker in a process of its own loads open_answer.py too
    os.environ["PYTHONPATH"] = os.pathsep.join([str(s19.KIT_DIR), *filter(None, [os.environ.get("PYTHONPATH")])])


def meta_of(bench: Any, dry_run: bool, more: dict) -> dict:
    engine = bench.engine
    return {**more, "dry_run": dry_run, "model": s19.without_path(bench.model), "model_folder": bench.folder.name,
            **od.surroundings(),
            "engine_arguments": s19.without_paths(engine.arguments),
            "max_num_seqs": engine.max_num_seqs,
            "max_num_batched_tokens": engine.max_num_batched_tokens, "kv_tokens": engine.kv_tokens,
            "end_token_ids": sorted(engine.end_token_ids), "prompt_set": s19.PROMPT_SET,
            "prompt_catalog_sha256": sc.CATALOG_SHA256["test", SEED]}


def execute(args: argparse.Namespace, name: str, load: Callable[[], Any], stand_in_load: str, more: Callable[[Any], dict],
            timings_class: Callable, work: Callable[[Any], None]) -> int:
    """One run: load, measure, write. work: run_all of the timings, which writes the files after each part."""
    folder = od.checked_folder(args.out_dir)
    od.check_environment()
    prepare_paths()
    timer = time.perf_counter
    if args.dry_run:
        import stand_in

        timer = stand_in.CLOCK
    try:
        bench = getattr(stand_in, stand_in_load)(args) if args.dry_run else load()
    except Exception as exc:  # noqa: BLE001 - recorded once; there is no second attempt
        traceback.print_exc()
        s19.write_check(folder, ["did not load", od.last_line(exc)], [], args.dry_run)
        print(f"{name}: did not load")
        return od.EXIT_PROBLEM

    processes = bench.processes()
    meta = {**meta_of(bench, args.dry_run, more(bench)), "processes": processes}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    watch = od.CollectionLog()
    sockets = od.Streams(max(*STEP_SIZES, *(size for sizes in EQUAL_STEP_SIZES.values() for size in sizes)))
    timings = timings_class(bench, folder, sockets, timer, watch, args.dry_run)
    # a dry run may stand in a changed worktree; the scripts that submit and pack look at it themselves
    (timings.notes if args.dry_run else timings.state).extend(od.tree_problems(meta["commit"], meta["tree_clean"]))
    wrong_process = process_problems(processes, bench.dies)
    if getattr(args, "one_thread", False) and processes["main_threads"] != 1:
        wrong_process.append(f"one thread was asked for, but the main program has {processes['main_threads']}")
    for place, found in zip((timings.state, timings.notes), sort_process_problems(wrong_process, args.dry_run)):
        place.extend(found)
    notes: list[str] = []
    watch.install()
    try:
        work(timings)
        sockets.finish()
    except Exception as exc:  # noqa: BLE001 - the reason must stand in check.txt, the whole trace in the log
        traceback.print_exc()
        timings.stopped = timings.stopped or "the readers of the events failed"
        notes.append(f"the error: {od.last_line(exc)}")
    finally:
        watch.remove()
        sockets.stop()
    timings.write()
    problems = timings.write_state(timings.ended, timings.stopped, notes)
    print(f"{name}: {'PROBLEM' if problems else 'OK'}")
    return od.EXIT_PROBLEM if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.target_process == "own" and args.check != "open":
        parser.error("--target-process own needs --check open")

    def load() -> Any:
        if args.check == "open":
            return OpenBench(args.target, args.contexts, args.target_process)
        return TodayBench(args.target, args.contexts)

    def timings(bench: Any, *rest: Any) -> CheckTimings:
        return CheckTimings(bench, args.check, *rest)
    return execute(args, f"check_{args.target}_{args.check}",
                   load, "load_check",
                   lambda bench: {"target": args.target, "check": args.check, "contexts": args.contexts,
                                  "target_process": args.target_process,
                                  "gpu_memory_utilization": bench.arguments["gpu_memory_utilization"]},
                   timings, lambda timings: timings.run_all(args.contexts, PROMPTS[args.target]))


if __name__ == "__main__":
    sys.exit(main())
