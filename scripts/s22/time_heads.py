"""Times of one round of a server that drafts with a head: the check of the target with captured states, and the round of the head.

  time_heads.py --target 7b|14b|32b --job 1|2|3 --out-dir DIR [--dry-run]
  time_heads.py --target 7b|32b --pilot --out-dir DIR [--dry-run]

The target runs in vLLM in worker processes, with the open answers of scripts/s19/open_answer.py and compiled graphs. The first worker also
holds the heads (capture.py). For each number of answers and each number of drafts there are 31 calls at a text of about 300 tokens, of
which the first is dropped. One call is one round:
  check     every answer is checked with its drafts, and the states of three layers are kept. The drafts are the next tokens of the text;
            from the ninth on they are wrong, as in the earlier timings
  rows      the states of the new places of each answer are chosen
  first     the head reads the new places of all answers in one pass and drafts one token for each
  rest      the further drafts, up to Python lists
How many drafts of an answer count as accepted is drawn before the clock starts: each one with probability 0.75, up to the first that is
not. The head then reads this number of places and one more.

Kinds of rows:
  round     as above
  question  the same with one new prompt of 114 tokens. The target reads it in the check, the head in a pass of its own
  first     only the first pass, with exactly 1, 3, 5 or 9 new places for each answer

A pilot has fewer numbers of answers and drafts. It also times the check in an engine without capture (plain.csv.gz), and compares the
captured states of two prompts with those of a forward pass in transformers (states.csv).

DIR must exist and be empty. Files: timing.csv.gz, gc.csv, meta.json, check.txt; for a pilot also plain.csv.gz and states.csv. They are
written after each number of answers. meta.json says which clock each column has.

Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if it did not start.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s22_common as s22  # noqa: E402
import replay_rows  # noqa: E402
from pilot_rows import (COLUMNS, DRAFTS, FIRST_PLACES, KINDS, PILOT_DRAFTS, PILOT_SIZES, PLAIN_COLUMNS, PLAIN_DRAFTS, PLAIN_SIZES,  # noqa: E402
                        SIZES, STATE_COLUMNS, STATE_PROMPTS, rows_problems)

import check_timing as ch  # noqa: E402
import ordinary_decoding as od  # noqa: E402

s19, sc = s22.s19, s22.s19.sc
CONTEXT = 300
FIRST_DRAFTS = 8                      # of the check before the passes of kind first
CALLS = ch.CALLS                      # 31, the first is dropped
ACCEPTED = 0.75
QUESTION = s19.PROMPT_OF_A_QUESTION[CONTEXT]
CACHE_PLACES = 512
CLOCKS = {
    "check_ms": "main program, from the drafts in Python lists to the new tokens in Python lists, as in the check timings of s19",
    "rows_ms": "worker of the first GPU, GPU synchronised before and after",
    "question_ms": "worker, synchronised: the head reads the new prompt of 114 tokens in a pass of its own, with the token behind each place, "
                   "and drafts its first token. The time in which the target reads this prompt is in check_ms and not here. Empty without a question",
    "first_ms": "worker, synchronised: from the lists of accepted tokens to the first draft of every answer",
    "rest_ms": "worker, synchronised: the further drafts, up to Python lists",
    "head_ms": "worker: question_ms + first_ms + rest_ms, one span. rows_ms is not in it",
    "call_ms": "main program: the whole call of the head round, with rows_ms, head_ms and the message to the worker and back",
}
NOTES_ON_ROWS = {
    "positions": "new places that the head reads in its first pass, the sum over the answers without the new prompt",
    "check_ms": "both heads of a target follow the same check, so the value in their two rows is one measurement",
    "first": "rows of kind first have no check_ms, question_ms and rest_ms; the check before them has 8 drafts",
    "cache": "the places that a head has read before a round hold random numbers of ordinary size, since only their number counts for the time",
}


# ---- the engine ----

class HeadBench(ch.OpenBench):
    """The target of the earlier runs, whose worker also has the functions of capture.HeadWorker."""

    def __init__(self, name: str) -> None:
        import open_answer

        usual = open_answer.engine_arguments

        def with_heads(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {**usual(*args, **kwargs), "worker_extension_cls": "capture.HeadWorker"}
        open_answer.engine_arguments = with_heads
        try:
            super().__init__(name, [CONTEXT], "own")
        finally:
            open_answer.engine_arguments = usual
        self.head_names = s22.heads_of(name)

    def head_folders(self) -> dict[str, str]:
        folders = {name: s22.heads_dir() / name for name in self.head_names}
        problems = [f"head {name}: {problem}" for name, folder in folders.items() if (problem := s22.head_problem(name, folder))]
        if problems:
            raise RuntimeError("; ".join(problems))
        return {name: str(folder) for name, folder in folders.items()}

    def load_heads(self, rows: int) -> dict[str, Any]:
        return self.call("heads_load", self.head_folders(), str(self.folder), rows, CACHE_PLACES)

    def call(self, name: str, *arguments: Any) -> Any:
        """A function of the first worker."""
        return self.llm.collective_rpc(name, args=arguments)[0]

    def request(self, name: Any) -> str:
        """The name by which the worker knows an open answer."""
        return self.answers.ids[name]


# ---- the measurement ----

class HeadTimings(ch.CheckTimings):
    """The texts, the moves of the answers and the timed check are those of check_timing.py."""

    def __init__(self, args: argparse.Namespace, bench: HeadBench, *rest: Any) -> None:
        super().__init__(bench, "open", *rest)
        self.args, self.pilot = args, bool(args.pilot)
        self.job = 0 if self.pilot else args.job
        self.node = od.surroundings()["node"]
        self.sizes, self.lengths = (PILOT_SIZES, PILOT_DRAFTS) if self.pilot else (SIZES, DRAFTS)
        self.draw = random.Random(f"head timing {self.job}")
        self.table: list[dict[str, Any]] = []
        self.not_finite = 0

    # -- one call --

    def _accepted(self, size: int, drafts: int) -> list[int]:
        found = []
        for _ in range(size):
            count = 0
            while count < drafts and self.draw.random() < ACCEPTED:
                count += 1
            found.append(count)
        return found

    def _check(self, texts: list[list[int]], names: list[int], place: int, drafts: int, question: list[int] | None) -> tuple[float, list[int]]:
        """ms of the check, and the tokens of the new question with the first one of its answer"""
        answers, tokens = self.bench.answers, {name: self._drafts(texts[name], place, drafts) for name in names}

        def step() -> dict:
            if question:
                answers.ask("question", question, ch.ROOM, ignore_eos=True)
            return answers.step(tokens)
        results, ms = self._timed(step)
        self._all_served(results, names + ["question"] * bool(question))
        return ms, [*question, *results["question"][0]] if question else []

    def _head_round(self, head: str, texts: list[list[int]], names: list[int], place: int, new: list[int], drafts: int,
                    asked: list[int]) -> tuple[dict[str, Any], float]:
        """new: places that the head reads of each answer. The first of them is the last known place before the check."""
        answers = [(self.bench.request(name), row, place - 1, texts[name][place:place + count]) for row, (name, count) in enumerate(zip(names, new))]
        question = (self.bench.request("question"), len(names), 0, asked[1:]) if asked else None
        found, ms = self._timed(lambda: self.bench.call("heads_round", head, drafts, answers, question))
        if len(found["drafted"]) != len(names) or any(len(chain) != drafts for chain in found["drafted"]):
            raise RuntimeError("the head gave another number of drafts")
        self.not_finite += not found["finite"]
        return found, ms

    def _keep(self, head: str, kind: str, size: int, drafts: int, call: int, check_ms: float, found: dict[str, Any], call_ms: float,
              positions: int) -> None:
        alone = kind == "first"
        parts = found["question_ms"] + found["first_ms"] + (0.0 if alone else found["rest_ms"])
        self.table.append(dict(
            job=self.job, node=self.node, target=self.args.target, head=head, kind=kind, size=size, drafts=drafts, repeat=call - 1,
            check_ms="" if alone else check_ms, rows_ms=found["rows_ms"], question_ms=found["question_ms"] if kind == "question" else "",
            first_ms=found["first_ms"], rest_ms="" if alone else found["rest_ms"],
            head_ms=parts if kind == "question" else parts - found["question_ms"], call_ms=call_ms, positions=positions))

    def rounds(self, texts: list[list[int]], size: int, drafts: int, calls: range) -> None:
        names, heads = list(range(size)), self.bench.head_names
        for call in calls:
            place = self._place(CONTEXT, call)
            for kind in KINDS if call % 2 else KINDS[::-1]:
                self._move(texts, place, names)
                question = self.pieces.take(QUESTION) if kind == "question" else None
                new = [count + 1 for count in self._accepted(size, drafts)]
                check_ms, asked = self._check(texts, names, place, drafts, question)
                for head in heads if call % 2 else heads[::-1]:
                    found, call_ms = self._head_round(head, texts, names, place, new, drafts, asked)
                    if call > 1:
                        self._keep(head, kind, size, drafts, call, check_ms, found, call_ms, sum(new))
                if question:
                    self.bench.answers.close("question")

    def first_passes(self, texts: list[list[int]], size: int, calls: range) -> None:
        names, heads = list(range(size)), self.bench.head_names
        for call in calls:
            place = self._place(CONTEXT, call)
            self._move(texts, place, names)
            check_ms, _ = self._check(texts, names, place, FIRST_DRAFTS, None)
            for count in FIRST_PLACES if call % 2 else FIRST_PLACES[::-1]:
                for head in heads if call % 2 else heads[::-1]:
                    found, call_ms = self._head_round(head, texts, names, place, [count] * size, 1, [])
                    if call > 1:
                        self._keep(head, "first", size, 1, call, check_ms, found, call_ms, size * count)

    # -- order --

    def _open(self, size: int) -> list[list[int]]:
        texts = self._texts(size, CONTEXT)
        self._ask(texts, CONTEXT)
        return texts

    def warm_up(self) -> None:
        """Every shape once, untimed: later rounds then meet nothing new."""
        texts = self._open(max(self.sizes))
        kept, self.table = self.table, []
        try:
            for size in self.sizes:
                for drafts in self.lengths:
                    self.rounds(texts, size, drafts, range(1, 2))
                self.first_passes(texts, size, range(1, 2))
        finally:
            self._close()
            self.table = kept

    def run_all(self) -> None:
        self.write_state([], "the heads were not loaded")
        print("heads", json.dumps(self.bench.load_heads(max(self.sizes) + 1)), flush=True)
        self.write_state([], "stopped in the warm-up")
        self.warm_up()
        if self.pilot:
            self.write_state([], "stopped in the comparison of the states")
            self.compare_states()
        sizes = self.draw.sample(self.sizes, len(self.sizes))
        for size in sizes:
            self.write_state([], f"stopped at {size} answers")
            texts = self._texts(size, CONTEXT)
            for drafts in self.draw.sample(self.lengths, len(self.lengths)):
                self._ask(texts, CONTEXT)
                try:
                    self.rounds(texts, size, drafts, range(1, CALLS + 1))
                finally:
                    self._close()
                ch.gc.collect()
            self._ask(texts, CONTEXT)
            try:
                self.first_passes(texts, size, range(1, CALLS + 1))
            finally:
                self._close()
            ch.gc.collect()
            self.write()
        self.stopped, self.ended = None, [CONTEXT]

    # -- the states of a pilot --

    def compare_states(self) -> None:
        """Captured states of two prompts against those of transformers, which another process has written before."""
        import torch
        from safetensors.torch import load_file

        rows = []
        for number in range(STATE_PROMPTS):
            reference = load_file(self.folder / f"reference_{number}.safetensors")
            prompt = reference.pop("tokens").tolist()
            # All prompts begin with the same tokens. The engine would take these from its prefix cache and not compute their states.
            # The scheduler is asked itself: LLM.reset_prefix_cache() of vLLM 0.9.1 drops the answer (v1/engine/core.py:305). It refuses
            # while an answer holds a block (v1/core/block_pool.py:293-307).
            if self.bench.answers.scheduler.reset_prefix_cache() is not True:
                raise RuntimeError("the prefix cache was not emptied, since an answer is still open")
            self.bench.answers.ask("state", prompt, ch.ROOM, ignore_eos=True)
            self.bench.answers.step({})
            path = self.folder / f"captured_{number}.safetensors"
            count = self.bench.call("heads_states", self.bench.request("state"), str(path))
            self.bench.answers.close("state")
            if count != len(prompt):
                raise RuntimeError(f"{count} places of a prompt of {len(prompt)} tokens were read in one step")
            captured = load_file(path)
            from head_model import layers_read

            for i, layer in enumerate(layers_read(int(reference.pop("layers")))):
                one = captured[f"captured_{i}"].float()
                for compared in (layer - 1, layer, layer + 1):
                    cosine = torch.cosine_similarity(one, reference[f"state_{compared}"].float(), dim=-1).mean()
                    rows.append([number, layer, compared, f"{float(cosine):.6f}"])
            path.unlink()
            (self.folder / f"reference_{number}.safetensors").unlink()
        replay_rows.write_rows(self.folder / "states.csv", STATE_COLUMNS, rows)

    # -- files --

    def write(self) -> None:
        replay_rows.write_rows(self.folder / "timing.csv.gz", COLUMNS, ([row[name] for name in COLUMNS] for row in self.table))
        od.write_collections(self.folder, self.watch)

    def write_state(self, ended: list[int], stopped: str | None, notes: list[str] = []) -> list[str]:  # noqa: B006
        self.stopped, self.ended = stopped, ended
        problems = self.state + ([stopped] if stopped else [])
        if not stopped:
            problems += rows_problems(self.table, self.bench.head_names, self.pilot)
            if self.pilot:
                problems += [f"{name} was not written" for name in ("plain.csv.gz", "states.csv") if not (self.folder / name).is_file()]
        if self.not_finite:
            problems.append(f"the states were not finite in {self.not_finite} rounds")
        if billed := sum(row[3] for row in self.watch.rows):
            problems.append(f"{billed} garbage collections in a timed part")
        s19.write_check(self.folder, problems, [*self.notes, *notes], self.dry_run)
        return problems


# ---- the parts of a pilot that need an engine of their own ----

class PlainTimings(ch.CheckTimings):
    """The check without capture, in the engine of the earlier runs."""

    def run_all(self) -> None:
        self.rows = []
        for size in PLAIN_SIZES:
            texts, names = self._texts(size, CONTEXT), list(range(size))
            for drafts in PLAIN_DRAFTS:
                self._ask(texts, CONTEXT)
                try:
                    for call in range(1, CALLS + 1):
                        place = self._place(CONTEXT, call)
                        self._move(texts, place, names)
                        ms, _ = self._checked(texts, place, names, drafts)
                        if call > 1:
                            self.rows.append([size, drafts, call - 1, ms])
                finally:
                    self._close()
                ch.gc.collect()
        replay_rows.write_rows(self.folder / "plain.csv.gz", PLAIN_COLUMNS, self.rows)
        self.stopped = None

    def write(self) -> None:
        pass

    def write_state(self, ended: list[int], stopped: str | None, notes: list[str] = []) -> list[str]:  # noqa: B006
        problems = self.state + [text for text in (stopped, *notes) if text]
        if billed := sum(row[3] for row in self.watch.rows):
            problems.append(f"{billed} garbage collections in a timed part")
        s19.write_check(self.folder, problems, self.notes, self.dry_run)
        return problems


def write_reference(args: argparse.Namespace) -> int:
    """The states of two prompts in transformers, at the layers that a head reads and at their neighbours."""
    import torch
    from head_model import layers_read
    from replay_heads import PARTS, Source
    from safetensors.torch import save_file
    from target_states import config_of, text_states

    if args.dry_run:
        import stand_in_heads

        source: Any = stand_in_heads.TimingSource(args.target)
    else:
        source = Source(args.target)
    prompts = source.prompts()[:STATE_PROMPTS]
    layers = config_of(source.folder).num_hidden_layers if not args.dry_run else source.layers
    keep = sorted({i + shift for i in layers_read(layers) for shift in (-1, 0, 1)})
    found = (source.states(prompts, keep) if args.dry_run
             else text_states(source.folder, prompts, [keep] * len(prompts), source.device, torch.bfloat16, PARTS[args.target]))
    for number, (prompt, one) in enumerate(zip(prompts, found)):
        save_file({**{f"state_{i}": s.contiguous() for i, s in one.states.items()}, "tokens": torch.tensor(prompt),
                   "layers": torch.tensor(layers)}, str(Path(args.out_dir) / f"reference_{number}.safetensors"))
    return 0


def run_parts(args: argparse.Namespace, folder: Path) -> list[str]:
    """Each part in a process of its own, so that the GPU is empty again before the engine with the heads is loaded."""
    problems = []
    for part in ("reference", "plain"):
        place = folder / f"part_{part}"
        place.mkdir()
        print(f"part {part}", flush=True)
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--target", args.target, "--pilot", "--part", part,
                               "--out-dir", str(place), *(["--dry-run"] if args.dry_run else [])], check=False).returncode
        if code:
            check = place / "check.txt"
            problems.append(f"part {part} ended with exit code {code}: "
                            + ("; ".join(check.read_text(encoding="utf-8").splitlines()[1:]) if check.is_file() else "see the log"))
        for path in place.iterdir():
            if path.name.startswith("reference_") or path.name == "plain.csv.gz":
                path.rename(folder / path.name)
            else:
                path.unlink()
        place.rmdir()
    return problems


# ---- one run ----

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(sc.TARGETS))
    kind = ap.add_mutually_exclusive_group(required=True)
    kind.add_argument("--pilot", action="store_true")
    kind.add_argument("--job", type=int, choices=s22.JOBS)
    ap.add_argument("--part", choices=("reference", "plain"), help="only this part of a pilot; the pilot starts it itself")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true", help="with stand-ins for the GPU, the models and the clock")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.part and not args.pilot:
        raise SystemExit("--part needs --pilot")
    ch.prepare_paths()
    # a worker in a process of its own loads capture.py too
    os.environ["PYTHONPATH"] = os.pathsep.join([str(s22.KIT_DIR), *filter(None, [os.environ.get("PYTHONPATH")])])
    if args.dry_run:
        import stand_in_heads

        stand_in_heads.install()
    if args.part == "reference":
        od.checked_folder(args.out_dir)
        return write_reference(args)

    def more(bench: Any) -> dict[str, Any]:
        return {"target": args.target, "job": None if args.pilot else args.job, "pilot": args.pilot, "context": CONTEXT,
                "gpu_memory_utilization": bench.arguments["gpu_memory_utilization"], "clocks": CLOCKS, "notes_on_rows": NOTES_ON_ROWS,
                "accepted_probability": ACCEPTED, "heads": {name: s22.HEADS[name].sha256 for name in s22.heads_of(args.target)}}
    if args.part == "plain":
        return ch.execute(args, f"plain_{args.target}", lambda: ch.OpenBench(args.target, [CONTEXT], "own"), "load_plain", more,
                          lambda bench, *rest: PlainTimings(bench, "open", *rest), lambda timings: timings.run_all())

    name = f"pilot_{args.target}" if args.pilot else f"times_{args.target}_job{args.job}"
    folder = Path(args.out_dir)
    parts: list[str] = []
    od.checked_folder(args.out_dir)
    if args.pilot:
        s19.write_check(folder, ["the run did not end"], [], args.dry_run)
        parts = run_parts(args, folder)

    def timings(bench: Any, *rest: Any) -> HeadTimings:
        made = HeadTimings(args, bench, *rest)
        made.state += parts
        return made
    return execute_in(folder, args, name, lambda: HeadBench(args.target), more, timings)


def execute_in(folder: Path, args: argparse.Namespace, name: str, load: Any, more: Any, timings: Any) -> int:
    """execute() of check_timing.py, for a folder in which a pilot has files already."""
    usual = od.checked_folder
    od.checked_folder = lambda _: folder
    try:
        return ch.execute(args, name, load, "load_heads", more, timings, lambda made: made.run_all())
    finally:
        od.checked_folder = usual


if __name__ == "__main__":
    sys.exit(main())
