"""Times of the draft model on the GPU that holds the target.

  draft_timing.py --contexts 300,2000 --out-dir DIR [--target 7b|14b] [--own-process none|target|draft] [--eager-target]
                  [--one-thread] [--draft-share 0.20] [--more-until 38] [--name NAME] [--dry-run]

The process loads the target with the open check and then the draft model beside it, both on one GPU.
--own-process: this model runs in a worker process of its own. With `draft`, step_split is left out, since it reads the parts of
a step inside the main program. --eager-target: the target runs without compiled graphs. --one-thread: the launcher sets
OMP_NUM_THREADS=1, and the run is a PROBLEM if the main program has more threads.
The answers of the draft model stay open too (open_answer.py); its engine has no prefix cache and gets no drafts.

For each context length L, with m answers:

  same          16 answers (64 too at 300): the tokens of the rounds below against those of new requests with the same
                contexts, and the input of the worker against the text. Not timed. If the worker read a wrong token, `round`
                and `fresh` are not timed. Behind the first difference of a round the two contexts are not the same, so the
                rest of this round is not compared. At most 5% of the compared tokens may be first differences
  step          each answer gets one token and no prompt is read. Prompts of L - 48 tokens, blocks of 96 steps, each block
                with other prompts: 8 blocks, and at 16, 32 and 64 answers up to 24, until the half-width of the 95% t
                interval over the medians of the blocks is at most 0.5 ms. The blocks after the eighth come at the end of
                the run, and none of them begins later than --more-until minutes after the
                start
  step_beside   the same at 16 and 32 answers, but before every 8 steps the target makes one check of as many answers with
                8 drafts. As many blocks as `step`, and more by the same rule if the two differ by more than 0.5 ms
  step_split    the same as `step` in two blocks at 8, 16, 32 and 64 answers. forward_ms: the forward pass and the output
                layer, between two synchronisations with the GPU
  round         31 rounds, of which the first is dropped. In a round each answer follows the text: a random number of its
                last drafts is refused and another token comes behind the accepted ones. Then come `drafts` steps
  fresh         16 answers, 8 drafts, 33 rounds: in every fourth round one more question comes, with a new prompt of 114
                tokens at 300 and 2,000 at 2,000. It takes part in all steps of this round and then leaves
  fresh_without the other rounds of the same run, i.e., 16 answers and no question

ms runs from the texts in Python lists to the new tokens in Python lists. For a round it is the sum of add_ms (the question
is added, the answers follow the text), first_ms (the first step) and rest_ms (the other steps).

DIR must exist and be empty. Files: timing.csv.gz, same.csv.gz, inputs.csv, gc.csv, meta.json, check.txt.
Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if it did not start.
"""

from __future__ import annotations

import argparse
import gc
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_timing as ch  # noqa: E402
import s19_common as s19  # noqa: E402

import ordinary_decoding as od  # noqa: E402
import step_timing as st  # noqa: E402

SIZES = {300: (16, 32, 64, 1, 8, 128), 2000: (16, 32, 64, 1, 8)}
SHARP_SIZES = (16, 32, 64)
BLOCKS, MOST_BLOCKS, HALF_WIDTH = 8, 24, 0.5
STEPS = st.FULL_STEPS
BESIDE_SIZES, BESIDE_STEPS, BESIDE_DRAFTS, DIFFERENT = (16, 32), 8, 8, 0.5
SPLIT_SIZES, SPLIT_BLOCKS = (8, 16, 32, 64), 2
ROUND_SIZES = {300: (8, 16, 32, 64, 128), 2000: (8, 16, 32, 64)}
ROUND_DRAFTS, ROUNDS = (4, 8, 12), 31
FRESH_ANSWERS, FRESH_DRAFTS, FRESH_ROUNDS, FRESH_EVERY = 16, 8, 33, 4
SAME = {300: ((16, 4), (16, 8), (16, 12), (64, 8)), 2000: ((16, 8),)}  # answers, drafts
OTHER_TOKEN = 0.05              # first differences of the rounds, for each token drafted behind the same context
WORDS = 400                     # tokens of an article from which the token behind the accepted drafts is drawn
# 0.975 quantiles of the t distribution, by degrees of freedom
T = {7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314, 16: 2.1199,
     17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739, 23: 2.0687}


# ---- numbers from the times ----

def half_width(medians: list[float]) -> float:
    """Of the 95% t interval over the blocks. The steps of one block are not independent, so the block is the unit."""
    return T[len(medians) - 1] * statistics.stdev(medians) / math.sqrt(len(medians))


def more_blocks(medians: list[float], sharp: bool = True) -> bool:
    return len(medians) < BLOCKS or (sharp and len(medians) < MOST_BLOCKS and half_width(medians) > HALF_WIDTH)


def comes_from_beside(step: Mapping[int, float], beside: Mapping[int, float]) -> bool:
    return any(abs(beside[size] - step[size]) > DIFFERENT for size in BESIDE_SIZES)


def draft_step(step: Mapping[int, float], beside: Mapping[int, float]) -> dict[int, float]:
    """Time of a draft step for each number of answers. If the target beside it makes the step slower, or faster, by more
    than 0.5 ms, that measurement counts where it was made, and the mean difference is added at the other sizes."""
    if not comes_from_beside(step, beside):
        return dict(step)
    shift = statistics.fmean(beside[size] - step[size] for size in BESIDE_SIZES)
    return {size: beside.get(size, ms + shift) for size, ms in step.items()}


def price_of_following(rounds: list[float], drafts: int, step: float) -> float:
    return statistics.median(rounds) - drafts * step


# ---- the measurements ----

class DraftTimings:
    split = True  # whether step_split is measured

    def __init__(self, bench: Any, folder: Path, streams: Any, timer: Any, watch: od.CollectionLog, dry_run: bool) -> None:
        """bench: a target with the open check, with draft_answers (OpenAnswers) and draft_engine for the draft model"""
        self.bench, self.folder, self.timer, self.watch, self.dry_run = bench, folder, timer, watch, dry_run
        self.target = ch.CheckTimings(bench, "open", folder, streams, timer, watch, dry_run)
        self.pieces = self.target.pieces
        self.answers, self.engine = bench.draft_answers, bench.draft_engine
        # the parts of a step are read in the runner of the engine, which another process holds with a worker of its own
        self.split = getattr(bench, "own_process", "none") != "draft"
        self.rows: list[list] = []
        self.same_rows: list[list] = []
        self.inputs: dict[int, tuple[int, int]] = {}  # drafts -> compared, wrong
        self.notes: list[str] = []
        self.state: list[str] = []
        self.wrong: dict[str, list[str]] = {}
        self.stopped: str | None = None
        self.ended: list[int] = []

    def _fits(self, size: int, tokens: int) -> None:
        if size > self.engine.max_num_seqs or size * (tokens // st.KV_BLOCK + 2) * st.KV_BLOCK > self.engine.kv_tokens:
            raise RuntimeError(f"the draft engine does not hold {size} answers of {tokens} tokens")

    def _row(self, context: int, kind: str, size: int, drafts: int, block: int, repeat: int, ms: float, *parts: float,
             forward: float | str = "") -> None:
        self.rows.append([context, kind, size, drafts, block, repeat, ms, *(parts or ("", "", "")), forward])

    def _timed(self, start: float) -> float:
        return 1000.0 * (self.timer() - start)

    def _open(self, prompts: list[list[int]], limit: int, check: Any = None) -> list[list[int]]:
        """Opens one answer for each prompt, reads the prompts and returns the first tokens. Not timed."""
        first: dict[int, list[int]] = {}
        for name, prompt in enumerate(prompts):
            self.answers.ask(name, prompt, limit, ignore_eos=True, text=False)
        while len(first) < len(prompts):
            if check:
                for name in range(len(prompts)):
                    check.expect(name, prompts[name])
            for name, (tokens, _, _) in self.answers.step({}).items():
                first[name] = tokens
            if check:
                check.after_step()
        return [first[name] for name in range(len(prompts))]

    def _close(self) -> None:
        for name in self.answers.open:
            self.answers.close(name)
        if self.answers.preempted:
            raise RuntimeError("the draft engine took an answer out of its memory")

    # -- steps --

    def _block(self, context: int, kind: str, size: int, block: int, texts: list[list[int]] | None = None) -> None:
        length = context - st.HALF_SPAN
        self._fits(size, length + STEPS + 1)
        self._open([self.pieces.take(length) for _ in range(size)], STEPS + 2)
        parts = self.bench.part_timer(self.bench.draft_llm, self.timer, scores=False) if kind == "step_split" else None
        gc.collect()
        everyone = dict.fromkeys(range(size), ())
        if parts:
            parts.start()
        try:
            for step in range(STEPS):
                if texts and step % BESIDE_STEPS == 0:
                    self._check(texts, context, step // BESIDE_STEPS)
                self.watch.step += 1
                self.watch.billed = True
                start = self.timer()
                results = self.answers.step(everyone)
                ms = self._timed(start)
                self.watch.billed = False
                if len(results) != size:
                    raise RuntimeError(f"{len(results)} of {size} answers got a token in a draft step")
                self._row(context, kind, size, 0, block, step + 1, ms, forward=parts.take()["forward"] if parts else "")
        finally:
            self.watch.billed = False
            if parts:
                parts.stop()
        self._close()

    def _check(self, texts: list[list[int]], context: int, number: int) -> None:
        names = list(range(len(texts)))
        place = self.target._place(context, number + 1)
        self.target._move(texts, place, names)
        self.target._checked(texts, place, names, BESIDE_DRAFTS)

    def medians(self, context: int, kind: str, size: int) -> list[float]:
        """The medians of the blocks."""
        blocks: dict[int, list[float]] = {}
        for row in self.rows:
            if row[:3] == [context, kind, size]:
                blocks.setdefault(row[4], []).append(row[6])
        return [statistics.median(times) for times in blocks.values()]

    def step_times(self, context: int, kind: str) -> dict[int, float]:
        return {size: statistics.median(found) for size in SIZES[context] if (found := self.medians(context, kind, size))}

    def _beside(self, context: int, size: int) -> list[list[int]]:
        """Open answers of the target, for the checks of step_beside. Their texts."""
        texts = self.target._texts(size, context)
        self.target._ask(texts, context)
        return texts

    def steps(self, context: int) -> None:
        for size in SIZES[context]:
            texts = self._beside(context, size) if size in BESIDE_SIZES else None
            for block in range(BLOCKS):
                self._block(context, "step", size, block)
                if texts:
                    self._block(context, "step_beside", size, block, texts)
            self.target._close()
        for size in SPLIT_SIZES if self.split else ():
            for block in range(SPLIT_BLOCKS):
                self._block(context, "step_split", size, block)

    def further_blocks(self, contexts: list[int]) -> None:
        """More blocks where the draft step is not sharp after eight. They come last and stop by themselves; a draft step that is
        not sharp is a result too, but a run that is stopped by its time limit is none."""
        for context in contexts:
            for size in SHARP_SIZES:
                self._until_sharp(context, "step", size)
            if comes_from_beside(self.step_times(context, "step"), self.step_times(context, "step_beside")):
                for size in BESIDE_SIZES:
                    self._until_sharp(context, "step_beside", size)

    def _until_sharp(self, context: int, kind: str, size: int) -> None:
        texts = None
        while more_blocks(done := self.medians(context, kind, size)):
            if s19.time_is_short():
                self.notes.append(f"no further block of {kind} with {size} answers at context {context}: the time limit is near")
                break
            if size in BESIDE_SIZES and texts is None:
                texts = self._beside(context, size)
            if kind == "step":
                self._block(context, "step", size, len(done))
            if texts:
                self._block(context, "step_beside", size, len(self.medians(context, "step_beside", size)), texts)
            self.write()
        self.target._close()

    # -- rounds --

    def rounds(self, context: int, size: int, drafts: int, kind: str, check: Any = None) -> list[tuple]:
        """Rounds of a draft model that follows the text. With `check` the input is compared and nothing is timed; the rounds
        end where an answer gets no token.
        Returns the contexts and the new tokens of each round from the second on."""
        random_ = random.Random(f"round {context} {size} {drafts}")
        count = FRESH_ROUNDS if kind == "fresh" else ROUNDS
        length = context - count * (drafts // 2 + 1) // 2
        self._fits(size + (kind == "fresh"), max(length + count * (drafts + 1) + 1, s19.PROMPT_OF_A_QUESTION[context] + drafts))
        prompts, words = [self.pieces.take(length) for _ in range(size)], self.pieces.take(WORDS)
        if check:
            check.compared = check.wrong = 0
        texts = [prompt + first for prompt, first in zip(prompts, self._open(prompts, count * (drafts + 1) + 2, check))]
        new: list[list[int]] = [[] for _ in range(size)]
        seen = []
        gc.collect()
        for number in range(1, count + 1):
            if number > 1:
                for text, tokens in zip(texts, new):
                    text += tokens[:random_.randint(0, drafts)] + [random_.choice(words)]
            question = self.pieces.take(s19.PROMPT_OF_A_QUESTION[context]) if kind == "fresh" and number % FRESH_EVERY == 0 else None
            new, times = self._round(texts, drafts, question, check)
            if not new:
                break
            if number > 1:
                if not check:
                    self._row(context, "fresh_without" if kind == "fresh" and not question else kind, size, drafts, 0, number,
                              sum(times), *times)
                seen.append(([list(text) for text in texts], new))
        self._close()
        return seen

    def _round(self, texts: list[list[int]], drafts: int, question: list[int] | None, check: Any) -> tuple[list[list[int]], list[float]]:
        size, names = len(texts), [*range(len(texts)), *(["question"] if question else [])]
        everyone = dict.fromkeys(names, ())
        found: dict[Any, list[int]] = {name: [] for name in names}

        def step() -> None:
            for name, (tokens, _, _) in self.answers.step(everyone).items():
                found[name] += tokens

        def compared_step() -> None:
            for name in range(size):
                check.expect(name, texts[name] + found[name])
            step()
            check.after_step()

        run = compared_step if check else step
        self.watch.step += 1
        self.watch.billed = check is None
        try:
            start = self.timer()
            if question:
                self.answers.ask("question", question, drafts + 1, ignore_eos=True, text=False)
            for name, text in enumerate(texts):
                self.answers.follow(name, text)
            followed = self.timer()
            run()
            first = self.timer()
            for _ in range(drafts - 1):
                run()
            end = self.timer()
        finally:
            self.watch.billed = False
        short = sum(len(tokens) != drafts for tokens in found.values())
        if short and check:  # a worker with other tokens than the scheduler may give none
            check.wrong += short
            return [], []
        if short:
            raise RuntimeError(f"an answer got another number than {drafts} tokens in a round")
        if question:
            self.answers.close("question")
        return [found[name] for name in range(size)], [1000.0 * (b - a) for a, b in ((start, followed), (followed, first), (first, end))]

    def same(self, context: int) -> None:
        """The tokens of a draft model that follows, against those of new requests with the same contexts."""
        check = self.bench.input_check(self.answers)
        rounds = {}
        try:
            for size, drafts in SAME[context]:
                rounds[size, drafts] = self.rounds(context, size, drafts, "round", check)
                compared, wrong = self.inputs.get(drafts, (0, 0))
                self.inputs[drafts] = compared + check.compared, wrong + check.wrong
        finally:
            check.stop()
        for (size, drafts), seen in rounds.items():
            for number, (contexts, followed) in enumerate(seen, 2):
                fresh = self._open(contexts, drafts)
                while self.answers.open:
                    for name, (tokens, _, _) in self.answers.step(dict.fromkeys(self.answers.open, ())).items():
                        fresh[name] = fresh[name] + tokens
                for name in range(size):
                    pairs = enumerate(zip(followed[name], fresh[name], strict=True))
                    self.same_rows += [[context, size, drafts, number, name, place, one, two] for place, (one, two) in pairs]

    # -- order and files --

    def run_all(self, contexts: list[int]) -> None:
        for number, context in enumerate(contexts):
            self.write_state(contexts[:number], f"stopped at context {context}")
            self.same(context)
            self.write()
            self.steps(context)
            self.write()
            if not self._wrong_inputs():
                for size in ROUND_SIZES[context]:
                    for drafts in ROUND_DRAFTS:
                        self.rounds(context, size, drafts, "round")
                self.rounds(context, FRESH_ANSWERS, FRESH_DRAFTS, "fresh")
            self.write()
        self.write_state(contexts, "stopped in the further blocks of step and step_beside")
        self.further_blocks(contexts)
        self.stopped, self.ended = None, contexts

    def _wrong_inputs(self) -> int:
        return sum(wrong for _, wrong in self.inputs.values())

    def first_differences(self) -> tuple[int, int]:
        """First differences of the rounds, and the tokens that both ways drafted behind the same context."""
        differs: set[tuple] = set()
        compared = 0
        for *of_round, _, one, two in self.same_rows:  # context, answers, drafts, round, answer
            if tuple(of_round) not in differs:
                compared += 1
                if one != two:
                    differs.add(tuple(of_round))
        return len(differs), compared

    def same_problems(self) -> list[str]:
        """Whether the answers of the draft model may stay open."""
        problems = []
        compared, wrong = sum(row[0] for row in self.inputs.values()), self._wrong_inputs()
        if wrong or not compared:
            problems.append(f"{wrong} of {compared} inputs of the draft model that follows are wrong; its rounds are not timed")
        first, compared = self.first_differences()
        if not compared or first > OTHER_TOKEN * compared + 1e-9:
            problems.append(f"{first} of {compared} tokens of the draft model that follows are first differences from a new request, "
                            f"at most {OTHER_TOKEN:.0%} allowed")
        return problems

    def missing(self, contexts: list[int]) -> list[str]:
        problems = []
        for context in contexts:
            wanted = {("step_split", size, 0): SPLIT_BLOCKS * STEPS for size in SPLIT_SIZES if self.split}
            if not self._wrong_inputs():
                wanted |= {("round", size, g): ROUNDS - 1 for size in ROUND_SIZES[context] for g in ROUND_DRAFTS}
                wanted["fresh", FRESH_ANSWERS, FRESH_DRAFTS] = FRESH_ROUNDS // FRESH_EVERY
                wanted["fresh_without", FRESH_ANSWERS, FRESH_DRAFTS] = FRESH_ROUNDS - 1 - FRESH_ROUNDS // FRESH_EVERY
            for (kind, size, drafts), count in wanted.items():
                found = sum(row[:4] == [context, kind, size, drafts] for row in self.rows)
                if found != count:
                    problems.append(f"{kind} {size} with {drafts} drafts at context {context} has {found} rows, {count} expected")
            for size in SIZES[context]:
                steps, beside = (len(self.medians(context, kind, size)) for kind in ("step", "step_beside"))
                if steps < BLOCKS or (size in BESIDE_SIZES and beside < steps):
                    problems.append(f"{size} answers at context {context} have {steps} blocks of step and {beside} of step_beside")
        billed = sum(row[3] for row in self.watch.rows)
        if billed:
            problems.append(f"{billed} garbage collections in a timed part")
        return problems

    def numbers(self, contexts: list[int]) -> list[str]:
        lines = []
        for context in contexts:
            step, beside = self.step_times(context, "step"), self.step_times(context, "step_beside")
            used, kind = draft_step(step, beside), "step_beside" if comes_from_beside(step, beside) else "step"
            for size in sorted(used):
                line = f"context {context}, {size} answers: draft step {used[size]:.2f} ms"
                medians = self.medians(context, kind if size in BESIDE_SIZES else "step", size)
                line += f", half-width {half_width(medians):.2f} ms over {len(medians)} blocks"
                if size in SHARP_SIZES and half_width(medians) > HALF_WIDTH:
                    line += ", NOT SHARP"
                for drafts in ROUND_DRAFTS:
                    if rounds := [row[6] for row in self.rows if row[:4] == [context, "round", size, drafts]]:
                        line += f"; {drafts} drafts: price of following {price_of_following(rounds, drafts, used[size]):.2f} ms"
                lines.append(line)
        return lines

    def write(self) -> None:
        od.write_rows(self.folder / "timing.csv.gz", s19.DRAFT_COLUMNS, self.rows)
        od.write_rows(self.folder / "same.csv.gz", s19.SAME_COLUMNS, self.same_rows)
        od.write_rows(self.folder / "inputs.csv", ch.ct.INPUT_COLUMNS,
                      [["draft", drafts, *row] for drafts, row in sorted(self.inputs.items())])
        od.write_collections(self.folder, self.watch)

    def write_state(self, ended: list[int], stopped: str | None, notes: list[str] = []) -> list[str]:  # noqa: B006
        self.stopped, self.ended = stopped, ended
        problems = self.state + ([stopped] if stopped else []) + self.missing(ended)
        same = self.same_problems() if ended else []
        first, compared = self.first_differences()
        words = [f"the draft model that follows: {first} first differences in {compared} tokens drafted behind the same context "
                 f"({first / compared:.2%})"] if compared else []
        s19.write_check(self.folder, problems, [*words, *self.notes, *self.numbers(ended), *notes], self.dry_run,
                        {"draft": same} if same else {})
        return problems + same


# ---- the two models ----

class DraftBench(ch.OpenBench):
    """The target with the open check, and the draft model beside it on the same GPU."""

    def __init__(self, contexts: list[int], target: str = "7b", own_process: str = "none", eager_target: bool = False,
                 draft_share: float = s19.DRAFT_SHARE) -> None:
        super().__init__(target, contexts, "own" if own_process == "target" else "same", eager_target)
        self.own_process = own_process
        import batched_scores
        import open_answer
        from vllm import LLM

        self.draft_model, self.draft_folder = self.draft_found()
        models = self.config["models"]
        self.draft_arguments = open_answer.engine_arguments(dict(
            model=self.draft_model,
            gpu_memory_utilization=draft_share,
            max_model_len=st.MAX_MODEL_LEN,
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=bool(models.get("target_enforce_eager", False)),
            generation_config="vllm",
            **(ch.OWN_PROCESS if own_process == "draft" else {}),
        ), compare=False)
        self.draft_llm = LLM(**self.draft_arguments)
        self.draft_engine = od.VllmEngine.around(self.draft_llm, self.draft_arguments)
        self.draft_answers = open_answer.OpenAnswers(self.draft_llm)
        self.part_timer = batched_scores.PartTimer

    def processes(self) -> dict[str, Any]:
        return ch.processes_of(self.own_process, self.llm, self.draft_llm)

    def draft_found(self) -> tuple[str, Path]:
        return self.found((s19.sc.DRAFT_MODEL,))


def bench_arguments(args: argparse.Namespace) -> tuple:
    return args.contexts, args.target, args.own_process, args.eager_target, args.draft_share


def share(text: str) -> float:
    value = float(text)
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"expected a share between 0 and 1, got {text!r}")
    return value


def run_name(text: str) -> str:
    """The word behind `draft_` in the folder of the run, e.g. line4_job2: line 4 of the list, in job 2."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", text):
        raise argparse.ArgumentTypeError(f"expected a word for the name of a folder, got {text!r}")
    return text


def line_of(name: str | None) -> int | None:
    found = re.fullmatch(r"line(\d+)_job\d+", name or "")
    return int(found[1]) if found else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", required=True, type=ch.parse_contexts)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target", choices=("7b", "14b"), default="7b")
    ap.add_argument("--own-process", choices=("none", "target", "draft"), default="none")
    ap.add_argument("--eager-target", action="store_true")
    ap.add_argument("--one-thread", action="store_true")
    ap.add_argument("--draft-share", type=share, default=s19.DRAFT_SHARE)
    ap.add_argument("--more-until", type=float, default=s19.MORE_UNTIL_S / 60, metavar="MINUTES",
                    help="no further block begins later than this after the start")
    ap.add_argument("--name", type=run_name)
    ap.add_argument("--dry-run", action="store_true", help="with stand-ins for the GPU, the models and the clock")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    s19.MORE_UNTIL_S = 60 * args.more_until
    return ch.execute(args, "draft", lambda: DraftBench(*bench_arguments(args)), "load_draft",
                      lambda bench: {"line": line_of(args.name), "name": args.name, "target": args.target,
                                     "own_process": args.own_process, "eager_target": args.eager_target,
                                     "one_thread": args.one_thread, "draft_share": args.draft_share,
                                     "contexts": args.contexts, "draft_model": s19.without_path(bench.draft_model),
                                     "draft_model_folder": bench.draft_folder.name,
                                     "draft_engine_arguments": s19.without_paths(bench.draft_arguments),
                                     "draft_kv_tokens": bench.draft_engine.kv_tokens},
                      DraftTimings, lambda timings: timings.run_all(args.contexts))


if __name__ == "__main__":
    sys.exit(main())
