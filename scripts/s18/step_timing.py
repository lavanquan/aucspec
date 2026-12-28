"""Times of ordinary steps and of native checks of one target, and the agreement of the draft with it.

  step_timing.py --target 7b|14b|32b --contexts 300[,2000,4000] --out-dir DIR

One engine serves everything. For each context length L:
  step      m answers are written side by side; 96 steps are timed in which every answer gets one token and no prompt is
            read. The prompts have L - 48 tokens, so the context grows from about L - 48 to L + 48.
  question  16 answers are written; 8 times, 4 steps apart, one new prompt of L - 48 tokens enters. The step that reads
            it is timed.
  check     one native check of b requests with 8 drafted tokens each. The target first writes 288 tokens behind a prompt
            of L - 135 tokens. Then come 31 calls; the drafts are the next tokens of this text, and the context grows by 9
            of its tokens from call to call. The first call reads parts of the prompt again and is not stored.
  matches   the target answers 64 prompts (greedy, at most 512 tokens), and the draft gives its best token at each
            position behind the target's own tokens. Not timed.
After the last context, for L = 300 only:
  check16   as check, with 16 drafted tokens for each request.
Steps are timed as in ordinary_decoding.py: adding requests, the engine step, writing the events. Every timed request has
a piece of article text of its own, so that the prefix cache never helps by accident.

DIR must exist and be empty. Files: timing.csv.gz, matches.csv.gz, gc.csv, meta.json, check.txt. They are written after
each part, so that a job that reaches its limit leaves what it has. If the timings stop in a context, check.txt says
PROBLEM and `stopped at context L`: the contexts before it are complete. The checks with 16 drafted tokens are extra: if
only they are missing, check.txt says so in a note.

Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if it did not start.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ordinary_decoding as od  # noqa: E402
import s18_common as sc  # noqa: E402

MAX_MODEL_LEN = 8192
CONTEXTS = (300, 2000, 4000)
FIRST_SIZES = (16, 64)
MAY_BE_MISSING = {("step", 128)}   # every other size of STEP_SIZES and CHECK_SIZES that is missing is a PROBLEM
STEP_SIZES = {300: (16, 64, 8, 32, 128), 2000: (16, 64, 8, 32), 4000: (16, 64, 8, 32)}
CHECK_SIZES = (16, 64, 1, 4, 8, 11, 32)
FULL_STEPS = 96
HALF_SPAN = FULL_STEPS // 2          # a prompt of a step has L - 48 tokens
QUESTION_ANSWERS, QUESTIONS, QUESTION_DISTANCE = 16, 8, 4
CHECK_CALLS, CHECK_GROWTH, WRITTEN = 31, 9, 288
CHECK_BEFORE = CHECK_GROWTH * (CHECK_CALLS - 1) // 2   # 135: call 1 has L - 135 tokens, call 31 has L + 135
REMAINING = 512
DRAFTS = 8
MORE_DRAFTS, MORE_CONTEXT, MORE_SIZES = 16, 300, (1, 8, 16, 32)
MIN_ACCEPTED = 0.75                  # catches drafts that do not fit the text; the time of a check is set by its positions
ACCEPTANCE_PROMPTS, ACCEPTANCE_LIMIT = 64, 512
ACCEPTANCE_SEED = 5200
UNIQUE = 16                          # no two timed requests share their first 16 tokens
KV_BLOCK = 16

TIMING_COLUMNS = ["context", "kind", "size", "repeat", "ms", "add_ms", "engine_ms", "stream_ms", "prompt_tokens_read",
                  "accepted", "drafted", "draft_tokens"]
MATCH_COLUMNS = ["context", "prompt", "pos", "target_token_id", "draft_token_id", "match", "is_eos", "prompt_tokens",
                 "answer_tokens"]


class NotMeasured(Exception):
    """A size that the engine cannot serve in the planned way: it gets a note and no time."""


def check_tail(native_tail: int, drafts: int) -> None:
    """A native check reads the logits at the last position of the context and at every drafted position."""
    if native_tail < drafts + 1:
        raise ValueError(f"native_tail {native_tail} is too small for {drafts} drafted tokens: {drafts + 1} needed")


# ---- texts ----

def article_texts() -> Iterator[str]:
    """The articles of cnn_dailymail/test in the order of the dataset."""
    from edge_specsim.dataset import _load_hf_dataset

    for row in _load_hf_dataset({}, "abisee/cnn_dailymail", "3.0.0", split="test", streaming=False):
        yield str(row["article"]).strip()


class Pieces:
    """Cuts the articles, joined and turned into token ids, into pieces that do not overlap."""

    def __init__(self, articles: Iterator[str], tokenizer: Any) -> None:
        self.articles, self.tokenizer = articles, tokenizer
        self.rest: list[int] = []
        self.starts: set[tuple[int, ...]] = set()

    def take(self, length: int) -> list[int]:
        while True:
            while len(self.rest) < length:
                try:
                    text = next(self.articles)
                except StopIteration:
                    raise RuntimeError("the articles are used up") from None
                self.rest += self.tokenizer.encode(text + "\n\n", add_special_tokens=False)
            start = tuple(self.rest[:UNIQUE])
            if start not in self.starts:
                self.starts.add(start)
                piece = self.rest[:length]
                del self.rest[:length]
                return piece
            del self.rest[0]


SUMMARY_HEAD, SUMMARY_TAIL = "Summarize the following news articles faithfully and concisely.\n\n", "\n\nSummary:"


def summary_prompt(articles: Iterator[str], tokenizer: Any, build: Callable[[str], list[int]], length: int) -> list[int]:
    """Token ids, with the chat template, of a request to summarize articles; length - 10 to length of them."""
    ids: list[int] = []
    while len(ids) < length:
        ids += tokenizer.encode(next(articles) + "\n\n", add_special_tokens=False)
    count = length - len(build(SUMMARY_HEAD + SUMMARY_TAIL))
    for _ in range(20):
        whole = build(SUMMARY_HEAD + tokenizer.decode(ids[:count]).strip() + SUMMARY_TAIL)
        if length - 10 <= len(whole) <= length:
            return whole
        count += length - 5 - len(whole)
    raise RuntimeError(f"no prompt of {length} tokens")


# ---- the target and the draft on the cluster ----

class Bench:
    """What the timings need from the models: engine, checks, tokenizer, prompts and draft."""

    def __init__(self, name: str) -> None:
        target = sc.TARGETS[name]
        found = sc.find_weights(target.models, os.environ.get("HF_HUB_CACHE"))
        if isinstance(found, list):
            raise RuntimeError("; ".join(found))
        self.model, self.folder = found
        self.dies = target.dies
        # target_client makes vLLM importable beside this transformers, so it comes first. Then the functions of vLLM
        # that the native check replaces, kept for set_tail.
        from edge_specsim.target_client import VLLMCandidateVerifier
        from vllm.v1.core.kv_cache_manager import KVCacheManager  # v1/core/kv_cache_manager.py:133
        from vllm.v1.engine.logprobs import LogprobsProcessor  # v1/engine/logprobs.py:91

        self._replaced = ((KVCacheManager, "get_computed_blocks", KVCacheManager.get_computed_blocks),
                          (LogprobsProcessor, "_update_prompt_logprobs", LogprobsProcessor._update_prompt_logprobs))

        self.config = od.read_config()
        models = self.config["models"]
        check_tail(DRAFTS + 1, DRAFTS)
        self.arguments = dict(
            model_name=self.model,
            gpu_memory_utilization=target.memory_share,
            max_model_len=MAX_MODEL_LEN,
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=bool(models.get("target_enforce_eager", False)),
            enable_prefix_caching=True,
            sampling_temperature=0.0,
            verify_mode="v1_native",
            native_tail=DRAFTS + 1,
            tensor_parallel_size=target.dies,
        )
        words = self.arguments  # meta.json records them; each one is named here so that a call can be compared with the signature
        self.verifier = VLLMCandidateVerifier(
            model_name=words["model_name"],
            gpu_memory_utilization=words["gpu_memory_utilization"],
            max_model_len=words["max_model_len"],
            dtype=words["dtype"],
            enforce_eager=words["enforce_eager"],
            enable_prefix_caching=words["enable_prefix_caching"],
            sampling_temperature=words["sampling_temperature"],
            verify_mode=words["verify_mode"],
            native_tail=words["native_tail"],
            tensor_parallel_size=words["tensor_parallel_size"],
        )
        self.tokenizer = self.verifier.tokenizer
        self.engine = od.VllmEngine.around(self.verifier.llm, self.arguments)
        self._worker = None

    @property
    def native_tail(self) -> int:
        """The tail in force, read from the function that the scheduler calls (v1/core/sched/scheduler.py:368), 0 without the patch."""
        owner, name, _ = self._replaced[0]
        return getattr(getattr(owner, name), "_native_tail", 0)

    def set_tail(self, tail: int) -> None:
        """Another number of positions that a native check computes again. The patch keeps the tail inside two functions
        that it sets on classes of vLLM, once per process. So the functions of vLLM are put back and the patch is applied
        again. vLLM looks both up on the class at each call, so an engine that is already built uses the new ones.
        No request may be open."""
        from edge_specsim import target_client

        for owner, name, function in self._replaced:
            setattr(owner, name, function)
        target_client._patch_vllm_v1_for_native_verify(tail)
        self.verifier.native_tail = tail

    def verify(self, requests: list) -> list:
        return self.verifier.verify_batch_sync(requests)

    def build(self, prompt: str) -> list[int]:
        return self.verifier.build_context_token_ids(prompt, [])

    def question_prompts(self) -> list[str]:
        from agreement_by_position import load_catalog

        run = sc.Run(sc.NATURAL, 64, ACCEPTANCE_SEED)
        split, seed, count = run.catalog
        texts = [s.prompt for s in load_catalog(dict(self.config["dataset"], seed=seed), split, count)]
        if problem := sc.catalog_problem(run, texts):
            raise RuntimeError(problem)
        return texts[:ACCEPTANCE_PROMPTS]

    def articles(self) -> Iterator[str]:
        return article_texts()

    def draft(self, context: list[int], answer: list[int]) -> list[int]:
        from agreement_by_position import draft_argmax

        device = f"cuda:{self.dies}"  # behind the dies of the target
        if self._worker is None:
            from edge_specsim.draft_worker import DraftWorker

            self._worker = DraftWorker(0, sc.DRAFT_MODEL, device)
        return draft_argmax(self._worker.model, device, context, answer)


# ---- the measurements ----

class Timings:
    def __init__(self, bench: Any, folder: Path, streams: Any, timer: Callable[[], float], watch: od.CollectionLog) -> None:
        self.bench, self.folder, self.streams, self.timer, self.watch = bench, folder, streams, timer, watch
        self.engine = bench.engine
        self.rows: list[list] = []
        self.matches: list[list] = []
        self.notes: list[str] = []
        self.articles = bench.articles()
        self.pieces = Pieces(self.articles, bench.tokenizer)
        self.requests = 0
        self.state: list[str] = []  # problems of the worktree
        self.stopped_at: int | None = None

    # -- helpers --

    def _new_requests(self, prompts: Iterable[list[int]], limit: int, ignore_eos: bool) -> list[tuple]:
        additions = []
        for prompt in prompts:
            additions.append((f"s18-{self.requests}", prompt, limit, ignore_eos))  # LLM.generate counts from "0"
            self.requests += 1
        return additions

    def _step(self, additions: list[tuple], place: dict[str, int]) -> tuple[list[tuple], list[float]]:
        """One billed step. place: request id -> its socket. Returns the outputs and ms, add, engine, stream."""
        def deliver(output: tuple) -> None:
            self.streams.send(place[output[0]], int(output[0].rsplit("-", 1)[1]), output[1], output[2])

        self.watch.step += 1
        outputs, t0, t1, t2, t3 = od.billed_step(self.engine, additions, deliver, self.timer, self.watch)
        return outputs, [1000.0 * (t3 - t0), 1000.0 * (t1 - t0), 1000.0 * (t2 - t1), 1000.0 * (t3 - t2)]

    def _fits(self, size: int, tokens: int) -> None:
        """tokens: the longest context of one request."""
        if size > self.engine.max_num_seqs:
            raise NotMeasured(f"the engine serves at most {self.engine.max_num_seqs} requests")
        if size * (math.ceil(tokens / KV_BLOCK) + 1) * KV_BLOCK > self.engine.kv_tokens:
            raise NotMeasured("the memory for the contexts is too small")

    def _answers(self, size: int, context: int) -> tuple[list[tuple], dict[str, int]]:
        """size new answers with prompts of L - 48 tokens and room for the timed steps."""
        length = context - HALF_SPAN
        self._fits(size, context + HALF_SPAN)
        reading = math.ceil(size * length / self.engine.max_num_batched_tokens)
        additions = self._new_requests((self.pieces.take(length) for _ in range(size)), FULL_STEPS + 1 + reading, True)
        return additions, {addition[0]: i for i, addition in enumerate(additions)}

    def _measured(self, part: Callable[[], list[list]], what: str) -> None:
        """Runs one part; its rows are kept only if it was served as planned."""
        try:
            self.rows += part()
        except NotMeasured as exc:
            self.notes.append(f"not measured: {what}: {exc}")
        gc.collect()  # outside the timed parts, and logged as such

    # -- step and question --

    def _full_steps(self, additions: list[tuple], place: dict[str, int], count: int) -> Iterator[list[float]]:
        """Times of the first count steps that give every answer one token and read no prompt."""
        unread, found = {addition[0] for addition in additions}, 0
        while found < count:
            full = not unread
            outputs, times = self._step(additions, place)
            additions = []
            unread -= {output[0] for output in outputs}
            if full:
                if len({output[0] for output in outputs}) != len(place) or any(len(output[1]) != 1 for output in outputs):
                    raise NotMeasured("the engine did not serve every answer in every step")
                found += 1
                yield times
            if found < count and any(output[3] for output in outputs):
                raise NotMeasured("the prompts were read in more steps than planned")

    def steps(self, context: int, size: int) -> list[list]:
        additions, place = self._answers(size, context)
        try:
            return [[context, "step", size, repeat, *times, 0, "", "", ""]
                    for repeat, times in enumerate(self._full_steps(additions, place, FULL_STEPS), start=1)]
        finally:
            self.engine.abort(list(place))

    def questions(self, context: int) -> list[list]:
        length = context - HALF_SPAN
        additions, place = self._answers(QUESTION_ANSWERS, context)
        rows = []
        try:
            for repeat in range(1, QUESTIONS + 1):
                for _ in self._full_steps(additions, place, QUESTION_DISTANCE - 1):
                    pass
                additions = []
                new = self._new_requests([self.pieces.take(length)], FULL_STEPS, True)
                everyone = {**place, new[0][0]: QUESTION_ANSWERS}
                try:
                    outputs, times = self._step(new, everyone)
                    if {output[0] for output in outputs} != set(everyone):
                        raise NotMeasured("the new prompt was not read in one step")
                finally:
                    self.engine.abort([new[0][0]])
                rows.append([context, "question", QUESTION_ANSWERS, repeat, *times, length, "", "", ""])
            return rows
        finally:
            self.engine.abort(list(place))

    # -- check --

    def _write(self, prompts: list[list[int]], limit: int, ignore_eos: bool) -> list[list[int]]:
        """The answers of the target to the prompts, all at once, not timed."""
        additions = self._new_requests(prompts, limit, ignore_eos)
        answers = {addition[0]: [] for addition in additions}
        for addition in additions:
            self.engine.add(*addition)
        left = len(answers)
        while left:
            for request_id, tokens, _, finished, _, _ in self.engine.step():
                answers[request_id] += tokens
                left -= finished
        return list(answers.values())

    def checks(self, context: int, size: int, drafts: int, kind: str) -> list[list]:
        from edge_specsim.models import DraftResult

        check_tail(self.bench.native_tail, drafts)
        self._fits(size, context + CHECK_BEFORE + max(drafts + 1, WRITTEN - 2 * CHECK_BEFORE))
        prompts = [self.pieces.take(context - CHECK_BEFORE) for _ in range(size)]
        texts = [prompt + written for prompt, written in zip(prompts, self._write(prompts, WRITTEN, True))]
        rows = []
        for call in range(1, CHECK_CALLS + 1):
            start = context - CHECK_BEFORE + CHECK_GROWTH * (call - 1)
            requests = [(text[:start], DraftResult(client_id=i, token_ids=text[start:start + drafts], draft_logprobs=[], text="",
                                                   latency_ms=0.0, worker_id=-1, distribution_payload="delta_proposal"), REMAINING)
                        for i, text in enumerate(texts)]
            self.watch.step += 1
            self.watch.billed = True
            try:
                t0 = self.timer()
                results = self.bench.verify(requests)
                t1 = self.timer()
            finally:
                self.watch.billed = False
            if call > 1:
                rows.append([context, kind, size, call, 1000.0 * (t1 - t0), "", "", "", "",
                             sum(r.accepted_length for r in results), size * drafts, drafts])
        return rows

    # -- agreement of the draft --

    def agreement(self, context: int) -> None:
        if context == 300:
            prompts = [self.bench.build(text) for text in self.bench.question_prompts()]
        else:
            prompts = [summary_prompt(self.articles, self.bench.tokenizer, self.bench.build, context) for _ in range(ACCEPTANCE_PROMPTS)]
        for number, (prompt, answer) in enumerate(zip(prompts, self._write(prompts, ACCEPTANCE_LIMIT, False))):
            for pos, (token, drafted) in enumerate(zip(answer, self.bench.draft(prompt, answer), strict=True)):
                self.matches.append([context, number, pos, token, drafted, int(token == drafted),
                                     int(token in self.engine.end_token_ids), len(prompt), len(answer)])

    # -- order and files --

    def run(self, contexts: list[int]) -> None:
        for place, context in enumerate(contexts):
            self.write_check(contexts[:place], context)  # stands if the job is killed in this context
            others = [m for m in STEP_SIZES[context] if m not in FIRST_SIZES], [b for b in CHECK_SIZES if b not in FIRST_SIZES]
            for m in FIRST_SIZES:
                self._measured(lambda: self.steps(context, m), f"step {m} at context {context}")
            self._measured(lambda: self.questions(context), f"question at context {context}")
            for b in FIRST_SIZES:
                self._measured(lambda: self.checks(context, b, DRAFTS, "check"), f"check {b} at context {context}")
            self.write()
            self.agreement(context)
            self.write()
            for m in others[0]:
                self._measured(lambda: self.steps(context, m), f"step {m} at context {context}")
            for b in others[1]:
                self._measured(lambda: self.checks(context, b, DRAFTS, "check"), f"check {b} at context {context}")
            self.write()
        self.stopped_at = None
        if MORE_CONTEXT in contexts:  # last, because it changes the tail of the native check
            self.write_check(contexts, None, [f"the checks with {MORE_DRAFTS} drafted tokens did not end"])
            self.bench.set_tail(MORE_DRAFTS + 1)
            for b in MORE_SIZES:
                self._measured(lambda: self.checks(MORE_CONTEXT, b, MORE_DRAFTS, f"check{MORE_DRAFTS}"),
                               f"check{MORE_DRAFTS} {b} at context {MORE_CONTEXT}")
            self.write()

    def write(self) -> None:
        od.write_rows(self.folder / "timing.csv.gz", TIMING_COLUMNS, self.rows)
        od.write_rows(self.folder / "matches.csv.gz", MATCH_COLUMNS, self.matches)
        od.write_collections(self.folder, self.watch)

    def write_check(self, ended: list[int], stopped_at: int | None, notes: Iterable[str] = ()) -> list[str]:
        """check.txt for the contexts that ended and the one that did not. Returns the problems."""
        self.stopped_at = stopped_at
        problems = self.state + self.problems(ended)
        if stopped_at is not None:
            problems.append(f"stopped at context {stopped_at}")
        od.write_check(self.folder, problems, [*self.notes, *self.share_notes(ended), *self.more_notes(), *notes])
        return problems

    def _accepted_share(self, context: int, kind: str) -> float | None:
        rows = [row for row in self.rows if row[0] == context and row[1] == kind]
        return sum(row[9] for row in rows) / sum(row[10] for row in rows) if rows else None

    def problems(self, contexts: list[int]) -> list[str]:
        def count(context: int, kind: str, size: int) -> int:
            return sum(row[:3] == [context, kind, size] for row in self.rows)

        problems = []
        for context in contexts:
            for kind, sizes, wanted in (("step", STEP_SIZES[context], FULL_STEPS), ("check", CHECK_SIZES, CHECK_CALLS - 1)):
                for size in sorted(sizes):
                    if count(context, kind, size) != wanted and (kind, size) not in MAY_BE_MISSING:
                        problems.append(f"{kind} {size} at context {context} has {count(context, kind, size)} rows, {wanted} expected")
            if count(context, "question", QUESTION_ANSWERS) != QUESTIONS:
                problems.append(f"question at context {context} has {count(context, 'question', QUESTION_ANSWERS)} rows, {QUESTIONS} expected")
            answers = len({row[1] for row in self.matches if row[0] == context})
            if answers != ACCEPTANCE_PROMPTS:
                problems.append(f"{answers} answers with matches at context {context}, {ACCEPTANCE_PROMPTS} expected")
            share = self._accepted_share(context, "check")
            if share is not None and share < MIN_ACCEPTED:
                problems.append(f"the checks at context {context} accepted less than {MIN_ACCEPTED:.0%} of the drafted tokens")
        billed = sum(row[3] for row in self.watch.rows)
        if billed:
            problems.append(f"{billed} garbage collections in a timed part")
        return problems

    def share_notes(self, contexts: list[int]) -> list[str]:
        shares = [(context, self._accepted_share(context, "check")) for context in contexts]
        return [f"the checks at context {context} accepted {share:.1%} of the drafted tokens" for context, share in shares if share is not None]

    def more_notes(self) -> list[str]:
        share = self._accepted_share(MORE_CONTEXT, f"check{MORE_DRAFTS}")
        if share is not None and share < MIN_ACCEPTED:
            return [f"the checks with {MORE_DRAFTS} drafted tokens accepted less than {MIN_ACCEPTED:.0%} of them"]
        return []


# ---- one target ----

def parse_contexts(text: str) -> list[int]:
    try:
        contexts = [int(word) for word in text.split(",")]
    except ValueError:
        contexts = []
    if not contexts or len(set(contexts)) != len(contexts) or not set(contexts) <= set(CONTEXTS):
        raise argparse.ArgumentTypeError(f"expected some of {','.join(map(str, CONTEXTS))}, got {text!r}")
    return contexts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(sc.TARGETS))
    ap.add_argument("--contexts", required=True, type=parse_contexts)
    ap.add_argument("--out-dir", required=True)
    return ap


def meta_of(name: str, contexts: list[int], bench: Any) -> dict:
    engine = bench.engine
    return {
        "target": name, "model": bench.model, "model_folder": str(bench.folder), "draft_model": sc.DRAFT_MODEL,
        "dies": sc.TARGETS[name].dies, "gpu_memory_utilization": sc.TARGETS[name].memory_share, "contexts": contexts,
        **od.surroundings(), "engine_arguments": engine.arguments,
        "max_num_seqs": engine.max_num_seqs, "max_num_batched_tokens": engine.max_num_batched_tokens, "kv_tokens": engine.kv_tokens,
        "end_token_ids": sorted(engine.end_token_ids), "prompt_catalog_sha256": sc.CATALOG_SHA256["test", ACCEPTANCE_SEED],
    }


def main(argv: list[str] | None = None, *, load: Callable[[str], Any] = Bench, streams: Callable[[int], Any] = od.Streams,
         timer: Callable[[], float] = time.perf_counter) -> int:
    args = build_parser().parse_args(argv)
    folder = od.checked_folder(args.out_dir)
    od.check_environment()
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        bench = load(args.target)
    except Exception as exc:  # noqa: BLE001 - recorded once; there is no second attempt
        traceback.print_exc()
        (folder / "check.txt").write_text(f"PROBLEM did not load\n{od.last_line(exc)}\n", encoding="utf-8")
        print(f"timing_{args.target}: did not load")
        return od.EXIT_PROBLEM

    meta = meta_of(args.target, args.contexts, bench)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    watch = od.CollectionLog()
    sockets = streams(max(*(m for sizes in STEP_SIZES.values() for m in sizes), QUESTION_ANSWERS + 1))
    timings = Timings(bench, folder, sockets, timer, watch)
    timings.state = od.tree_problems(meta["commit"], meta["tree_clean"])
    notes = []
    watch.install()
    try:
        timings.run(args.contexts)
        sockets.finish()
    except Exception as exc:  # noqa: BLE001 - the reason must stand in check.txt, the whole trace in the log
        traceback.print_exc()
        notes.append(f"the error: {od.last_line(exc)}")
        if timings.stopped_at is None:
            notes.insert(0, f"the checks with {MORE_DRAFTS} drafted tokens did not end")
    finally:
        watch.remove()
        sockets.stop()
    timings.write()
    ended = args.contexts if timings.stopped_at is None else args.contexts[:args.contexts.index(timings.stopped_at)]
    problems = timings.write_check(ended, timings.stopped_at, notes)
    print(f"timing_{args.target}: {'PROBLEM' if problems else 'OK'}")
    return od.EXIT_PROBLEM if problems else 0


if __name__ == "__main__":
    sys.exit(main())
