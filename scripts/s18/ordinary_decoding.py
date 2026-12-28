"""One run of the target alone, answering a fixed number of clients in a closed loop.

  ordinary_decoding.py --workload natural|fixed96 --clients N --seed S --out-dir DIR

Every client asks its prompts one after the other and gets every token as soon as the engine has made it. The clock is
virtual: it advances by the measured time of adding the new requests, of the engine step with the text of its tokens,
and of writing the tokens to the clients. The rest of the loop is measured too and stored as unbilled time. A question
reaches the server half a round trip after the client sent it, and the next one is sent when the answer has arrived.

Each client has a socket pair. The other ends are held by stream_reader.py, a process of its own, which counts and
hashes what arrives.

DIR must exist and be empty. Files written there:
  steps.csv.gz    one row per engine step; running is the number of answers that got a token in the step, waiting is read
                  after the step
  tokens.csv.gz   one row per token, in the order received
  answers.csv.gz  one row per question that reached the server; -1 in the columns first_step, last_step and
                  cached_prompt_tokens if it got no token before the end
  gc.csv          one row per garbage collection after the loop began
  clients.csv, meta.json
  check.txt       OK or PROBLEM, then one line for each problem or note; written last

Exit codes: 0 OK, 3 PROBLEM, 2 or 1 if the run did not start.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import heapq
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import traceback
from array import array
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s18_common as sc  # noqa: E402

END_MS = 150_000.0
WINDOW_MS = (30_000.0, 150_000.0)
NOTE_UNBILLED_SHARE = 0.05
EXIT_PROBLEM = 3
READER_TIMEOUT_S = 60


class RunProblem(Exception):
    """A check before the loop failed: the run stops with this line in check.txt."""


# ---- engine ----

class VllmEngine:
    """Every call to vLLM. The comments name file and line in the source of vLLM 0.9.1.

    An output is (request id, new token ids, new text, finished, reason, cached prompt tokens)."""

    def __init__(self, engine: Any, sampling_params: Callable, tokens_prompt: Callable, delta: Any,
                 arguments: dict, eos_token_id: int) -> None:
        self.engine = engine  # vllm/v1/engine/llm_engine.py:41
        self._sampling_params, self._tokens_prompt, self._delta = sampling_params, tokens_prompt, delta
        self.arguments = arguments
        config = engine.vllm_config  # v1/engine/llm_engine.py:67
        self.max_num_seqs = int(config.scheduler_config.max_num_seqs)  # used at v1/core/sched/scheduler.py:66
        self.max_num_batched_tokens = int(config.scheduler_config.max_num_batched_tokens)  # scheduler.py:67
        # number of blocks: v1/engine/core.py:85; block size: v1/core/sched/scheduler.py:93
        self.kv_tokens = int(config.cache_config.num_gpu_blocks) * int(config.cache_config.block_size)
        # An answer ends at the end token of the tokenizer or at one of the generation config of the model
        # (v1/engine/processor.py:46 and :274, sampling_params.py:469, v1/core/sched/utils.py:14 and :19).
        more = engine.processor.generation_config_fields.get("eos_token_id") or []
        self.end_token_ids = frozenset([eos_token_id, *([more] if isinstance(more, int) else more)])
        # in-process client: v1/engine/core_client.py:223, scheduler: v1/engine/core.py:107
        self._scheduler = engine.engine_core.engine_core.scheduler

    @classmethod
    def around(cls, llm: Any, arguments: dict) -> "VllmEngine":
        """The engine inside an LLM object (entrypoints/llm.py:243)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt  # inputs/data.py:39
        from vllm.sampling_params import RequestOutputKind  # sampling_params.py:109

        return cls(llm.llm_engine, SamplingParams, TokensPrompt, RequestOutputKind.DELTA, arguments,
                   int(llm.get_tokenizer().eos_token_id))  # entrypoints/llm.py:250

    @classmethod
    def load(cls, config: dict) -> "VllmEngine":
        """The engine of the earlier runs (the arguments of scripts/s8/agreement_by_position.py)."""
        from edge_specsim.target_client import _hf_token  # first: it makes vLLM importable beside this transformers
        from vllm import LLM

        models = config["models"]
        arguments = dict(
            model=models["target"],
            tensor_parallel_size=1,
            gpu_memory_utilization=float(models.get("target_gpu_memory_utilization", 0.88)),
            max_model_len=int(models.get("target_max_model_len", 8192)),
            dtype=str(models.get("target_dtype", "auto")),
            enforce_eager=bool(models.get("target_enforce_eager", False)),
            generation_config="vllm",
            enable_prefix_caching=bool(models.get("target_enable_prefix_caching", True)),
        )
        return cls.around(LLM(**arguments, hf_token=_hf_token()), arguments)  # entrypoints/llm.py:155

    def add(self, request_id: str, token_ids: list[int], limit: int, ignore_eos: bool = False) -> None:
        params = self._sampling_params(temperature=0.0, top_p=1.0, max_tokens=limit, detokenize=True,
                                       skip_special_tokens=True, output_kind=self._delta, ignore_eos=ignore_eos)
        self.engine.add_request(request_id, self._tokens_prompt(prompt_token_ids=token_ids), params)  # llm_engine.py:183

    def step(self) -> list[tuple[str, list[int], str, bool, str | None, int]]:
        # llm_engine.py:224; with DELTA the token ids and the text are the new ones (v1/engine/output_processor.py:202),
        # and the end token is in the token ids and has no text (v1/engine/detokenizer.py:93)
        return [(out.request_id, list(out.outputs[0].token_ids), out.outputs[0].text, bool(out.finished),
                 out.outputs[0].finish_reason, out.num_cached_tokens) for out in self.engine.step()]

    def queue(self) -> tuple[int, int]:
        """Numbers of running and of waiting requests (v1/core/sched/scheduler.py:98)."""
        return len(self._scheduler.running), len(self._scheduler.waiting)

    def abort(self, request_ids: list[str]) -> None:
        self.engine.abort_request(request_ids)  # llm_engine.py:177


# ---- garbage collection ----

class CollectionLog:
    """Collects once, keeps later collections from starting by themselves, and logs each one that still happens."""

    def __init__(self) -> None:
        self.rows: list[tuple[int, int, float, int]] = []  # step, generation, ms, billed
        self.step = 0
        self.billed = False
        self._started = 0.0

    def __call__(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._started = time.perf_counter()
        else:
            self.rows.append((self.step, info["generation"], 1000.0 * (time.perf_counter() - self._started), int(self.billed)))

    def install(self) -> None:
        gc.collect()
        gc.freeze()
        gc.disable()
        gc.callbacks.append(self)

    def remove(self) -> None:
        gc.callbacks.remove(self)
        gc.unfreeze()
        gc.enable()


# ---- events ----

def event_bytes(request: int, tokens: list[int], text: str) -> bytes:
    content = json.dumps({"id": request, "t": tokens, "text": text}, separators=(",", ":"), ensure_ascii=False)
    return b"data: " + content.encode("utf-8") + b"\n\n"


class Streams:
    """One socket pair for each client, and the process that reads the other ends."""

    def __init__(self, clients: int) -> None:
        pairs = [socket.socketpair() for _ in range(clients)]
        self.sockets = [ours for ours, _ in pairs]
        theirs = [other for _, other in pairs]
        fds = [other.fileno() for other in theirs]
        reader = Path(__file__).resolve().parent / "stream_reader.py"
        self.process = subprocess.Popen([sys.executable, str(reader), *map(str, fds)], pass_fds=fds,
                                        stdout=subprocess.PIPE, text=True)
        for other in theirs:
            other.close()

    def send(self, client: int, request: int, tokens: list[int], text: str) -> None:
        self.sockets[client].sendall(event_bytes(request, tokens, text))

    def finish(self) -> list[dict]:
        """Closes the sockets and returns the report of the reader, one entry for each client."""
        for sock in self.sockets:
            try:
                sock.shutdown(socket.SHUT_WR)  # reaches the reader even if a process of the engine holds a copy
            except OSError:
                pass  # the reader is gone; its exit code says so below
            sock.close()
        try:
            out, _ = self.process.communicate(timeout=READER_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()
            raise RuntimeError("stream_reader.py did not end") from None
        if self.process.returncode != 0:
            raise RuntimeError(f"stream_reader.py ended with exit code {self.process.returncode}")
        return json.loads(out)["clients"]

    def stop(self) -> None:
        """Ends the reader without its report, after an error."""
        if self.process.returncode is None:
            self.process.kill()
            self.process.communicate()


# ---- the loop ----

class Step(NamedTuple):
    clock_start_ms: float
    add_ms: float
    engine_ms: float
    stream_ms: float
    running: int
    waiting: int
    new_questions: int
    new_prompt_tokens: int
    tokens_out: int

    @property
    def end_ms(self) -> float:
        return self.clock_start_ms + self.add_ms + self.engine_ms + self.stream_ms


class Answer:
    __slots__ = ("client", "number", "sample_id", "prompt_tokens", "cached", "arrival_ms", "first_step", "last_step",
                 "tokens", "reason", "pieces", "last_token")

    def __init__(self, client: int, number: int, sample_id: str, prompt_tokens: int, arrival_ms: float) -> None:
        self.client, self.number, self.sample_id = client, number, sample_id
        self.prompt_tokens, self.arrival_ms = prompt_tokens, arrival_ms
        self.cached = self.first_step = self.last_step = self.last_token = -1
        self.tokens = 0
        self.reason = "open"
        self.pieces: list[str] = []


class LoopLog:
    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.unbilled_ms = array("d")
        self.token_step, self.token_client, self.token_answer, self.token_id = (array("q") for _ in range(4))
        self.answers: list[Answer] = []   # in the order in which they were added
        self.open_requests: list[str] = []
        self.events: Counter = Counter()  # events sent to each client
        self.problems: Counter = Counter()
        self.first_seen: dict[str, int] = {}
        self.wall_ms = 0.0

    def problem(self, text: str, step: int) -> None:
        self.problems[text] += 1
        self.first_seen.setdefault(text, step)

    @property
    def billed_ms(self) -> float:
        return sum(s.add_ms + s.engine_ms + s.stream_ms for s in self.steps)

    @property
    def unbilled_share(self) -> float:
        outside = sum(self.unbilled_ms)
        total = self.billed_ms + outside
        return outside / total if total else 0.0


def billed_step(engine: Any, additions: list[tuple], send: Callable, timer: Callable[[], float],
                watch: CollectionLog) -> tuple[list[tuple], float, float, float, float]:
    """The part of a step that moves the clock: add the new requests, one engine step, write its events.
    additions: arguments of engine.add. send gets each output. Returns the outputs and the four times in s."""
    watch.billed = True
    try:
        t0 = timer()
        for addition in additions:
            engine.add(*addition)
        t1 = timer()
        outputs = engine.step()
        t2 = timer()
        for output in outputs:
            send(output)
        t3 = timer()
    finally:
        watch.billed = False
    return outputs, t0, t1, t2, t3


def closed_loop(engine: Any, round_trips: list[float], prompts: list[list[tuple[str, list[int]]]], limit: int,
                send: Callable[[int, int, list[int], str], None], timer: Callable[[], float], watch: CollectionLog,
                end_ms: float = END_MS) -> LoopLog:
    """Serves the clients until the clock reaches end_ms. prompts[i] are (sample_id, token ids) of client i, in the
    order in which it asks them; it starts again when they are used up."""
    log = LoopLog()
    arrivals = [(trip / 2, client) for client, trip in enumerate(round_trips)]  # the first question leaves at 0
    heapq.heapify(arrivals)
    asked = [0] * len(round_trips)
    running: dict[str, Answer] = {}  # request id -> its answer, for every request in the engine
    requests = 0
    clock = 0.0
    step = 0

    def deliver(output: tuple) -> None:
        send(running[output[0]].client, int(output[0]), output[1], output[2])

    began = timer()
    previous = None  # end of the billed part of the last step
    while clock < end_ms:
        if not running and arrivals[0][0] > clock:
            clock = arrivals[0][0]
        additions = []
        new_prompt_tokens = 0
        while arrivals and arrivals[0][0] <= clock:
            arrival, client = heapq.heappop(arrivals)
            bank, number = prompts[client], asked[client]
            sample_id, token_ids = bank[number % len(bank)]
            asked[client] += 1
            answer = Answer(client, number, sample_id, len(token_ids), arrival)
            log.answers.append(answer)
            running[str(requests)] = answer
            additions.append((str(requests), token_ids, limit))
            requests += 1
            new_prompt_tokens += len(token_ids)
        asking = list(running.values())
        watch.step = step

        outputs, t0, t1, t2, t3 = billed_step(engine, additions, deliver, timer, watch)
        if previous is not None:
            log.unbilled_ms.append(1000.0 * (t0 - previous))
        previous = t3
        start = clock
        clock += 1000.0 * (t3 - t0)

        waiting = engine.queue()[1]
        served = []
        tokens_out = 0
        for request_id, tokens, text, finished, reason, cached in outputs:
            answer = running[request_id]
            if len(tokens) != 1 or answer.last_step == step:
                log.problem("an answer got another number than one token in a step", step)
            if answer.first_step < 0:
                answer.first_step, answer.cached = step, cached
            answer.last_step = step
            for token in tokens:
                log.token_step.append(step)
                log.token_client.append(answer.client)
                log.token_answer.append(answer.number)
                log.token_id.append(token)
                answer.last_token = token
            answer.tokens += len(tokens)
            answer.pieces.append(text)
            log.events[answer.client] += 1
            tokens_out += len(tokens)
            served.append(answer)
            if finished:
                answer.reason = reason
                del running[request_id]
                heapq.heappush(arrivals, (clock + round_trips[answer.client], answer.client))
        log.steps.append(Step(start, 1000.0 * (t1 - t0), 1000.0 * (t2 - t1), 1000.0 * (t3 - t2), len(served), waiting,
                              len(additions), new_prompt_tokens, tokens_out))
        if waiting or len(served) != len(asking):
            # an answer may wait for its first token only if the prompts to read exceed the budget of one step
            unread = sum(a.prompt_tokens for a in asking if a.first_step in (-1, step))
            answering = sum(a.first_step not in (-1, step) for a in asking)
            over_budget = unread + answering > engine.max_num_batched_tokens
            if waiting and not over_budget:
                log.problem("a request waits after a step whose prompts fit into the budget of the engine", step)
            if len(served) != len(asking):
                late = [a for a in asking if a.last_step != step]
                if any(a.first_step >= 0 for a in late) or not over_budget:
                    log.problem("a running answer did not get one token in a step", step)
        step += 1
    ended = timer()
    if previous is not None:
        log.unbilled_ms.append(1000.0 * (ended - previous))
    log.wall_ms = 1000.0 * (ended - began)
    log.open_requests = list(running)
    return log


# ---- checks after the loop ----

def sent_text(tokenizer: Any, tokens: list[int]) -> str:
    """The text of an answer as far as the engine sends it: a last letter whose bytes are not complete is held back."""
    while tokens:
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        if not text.endswith("\ufffd"):
            return text
        tokens = tokens[:-1]
    return ""


def loop_problems(log: LoopLog, watch: CollectionLog, report: list[dict], round_trips: list[float], limit: int,
                  tokenizer: Any, end_token_ids: frozenset) -> list[str]:
    problems = [f"{text} ({count} times, first in step {log.first_seen[text]})" for text, count in log.problems.items()]

    clients = range(len(round_trips))
    tokens_sent = Counter(log.token_client)
    text_sent = [hashlib.sha256() for _ in clients]
    tokens_of: dict[tuple[int, int], list[int]] = {}
    for client, number, token in zip(log.token_client, log.token_answer, log.token_id):
        tokens_of.setdefault((client, number), []).append(token)
    for answer in log.answers:  # the answers of one client stand in the order in which it got them
        text_sent[answer.client].update("".join(answer.pieces).encode("utf-8"))
    for client in clients:
        read = report[client]
        for name, sent in (("events", log.events[client]), ("tokens", tokens_sent[client]), ("sha256", text_sent[client].hexdigest())):
            if read[name] != sent:
                problems.append(f"client {client}: {name} sent and read differ")

    wrong_text = too_long = no_end = 0
    for answer in log.answers:
        too_long += answer.tokens > limit
        if answer.reason == "open":
            continue
        wrong_text += "".join(answer.pieces) != sent_text(tokenizer, tokens_of[answer.client, answer.number])
        no_end += answer.tokens < limit and answer.last_token not in end_token_ids
    if wrong_text:
        problems.append(f"{wrong_text} answers whose pieces do not join to their decoded text")
    if too_long:
        problems.append(f"{too_long} answers with more tokens than the limit")
    if no_end:
        problems.append(f"{no_end} answers that ended below the limit without the end token")

    billed = sum(row[3] for row in watch.rows)
    if billed:
        problems.append(f"{billed} garbage collections in the billed part")

    ends = [s.end_ms for s in log.steps]
    in_window = {client for step, client in zip(log.token_step, log.token_client)
                 if WINDOW_MS[0] < ends[step] + round_trips[client] / 2 <= WINDOW_MS[1]}
    missing = sorted(set(clients) - in_window)
    if missing:
        problems.append(f"clients without a token in the window: {' '.join(map(str, missing))}")
    return problems


def tree_problems(commit: str | None, clean: bool | None) -> list[str]:
    problems = []
    if not commit:
        problems.append("the commit is not known")
    if not clean:
        problems.append("the worktree is changed" if clean is False else "the state of the worktree is not known")
    return problems


# ---- files ----

def write_rows(path: Path, header: list[str], rows: Any) -> None:
    opened = gzip.open if path.suffix == ".gz" else open
    part = path.with_name(path.name + ".partial")
    with opened(part, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(part, path)


def write_collections(folder: Path, watch: CollectionLog) -> None:
    write_rows(folder / "gc.csv", ["step", "generation", "ms", "billed"], watch.rows)


def write_check(folder: Path, problems: list[str], notes: list[str]) -> None:
    lines = ["PROBLEM" if problems else "OK", *problems, *(f"NOTE {note}" for note in notes)]
    (folder / "check.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def write_run(folder: Path, log: LoopLog, watch: CollectionLog, round_trips: list[float]) -> None:
    write_rows(folder / "steps.csv.gz",
               ["step", "clock_start_ms", "add_ms", "engine_ms", "stream_ms", "unbilled_ms", "running", "waiting",
                "new_questions", "new_prompt_tokens", "tokens_out"],
               ([i, *s[:4], outside, *s[4:]] for i, (s, outside) in enumerate(zip(log.steps, log.unbilled_ms))))
    write_rows(folder / "tokens.csv.gz", ["step", "client_id", "answer", "token_id"],
               zip(log.token_step, log.token_client, log.token_answer, log.token_id))
    write_rows(folder / "answers.csv.gz",
               ["client_id", "answer", "sample_id", "prompt_tokens", "cached_prompt_tokens", "arrival_ms", "first_step",
                "last_step", "tokens", "reason"],
               ([a.client, a.number, a.sample_id, a.prompt_tokens, a.cached, a.arrival_ms, a.first_step, a.last_step,
                 a.tokens, a.reason] for a in log.answers))
    write_rows(folder / "clients.csv", ["client_id", "rtt_ms"], enumerate(round_trips))
    write_collections(folder, watch)


def resident_mb() -> float:
    """Resident memory of this process: now, or the largest so far where /proc is absent."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def surroundings() -> dict:
    """Commit, libraries and place of a run, for meta.json."""
    from agreement_by_position import _versions

    return {"commit": sc.git_commit(), "tree_clean": sc.git_tree_clean(),
            "library_versions": {**_versions(), "python": platform.python_version()},
            "node": os.environ.get("SLURMD_NODENAME") or platform.node(),
            "device": os.environ.get("ROCR_VISIBLE_DEVICES")}


# ---- one run ----

def read_config() -> dict:
    import yaml

    return yaml.safe_load((sc.REPO_ROOT / sc.CONFIG).read_text(encoding="utf-8"))


def load_prompts(run: sc.Run, config: dict) -> tuple[list[list[tuple[str, list[int]]]], Any, str]:
    """The prompts of each client as token ids, the tokenizer, and the hash of the catalog."""
    from agreement_by_position import load_catalog

    split, seed, count = run.catalog
    samples = load_catalog(dict(config["dataset"], seed=seed), split, count)
    texts = [sample.prompt for sample in samples]
    if problem := sc.catalog_problem(run, texts):
        raise RunProblem(problem)

    from transformers import AutoTokenizer

    from edge_specsim.target_client import VLLMCandidateVerifier, _hf_token

    tokenizer = AutoTokenizer.from_pretrained(config["models"]["target"], token=_hf_token())
    builder = SimpleNamespace(tokenizer=tokenizer)  # the context builder of the earlier runs uses only the tokenizer
    token_ids = [VLLMCandidateVerifier.build_context_token_ids(builder, text, []) for text in texts]
    prompts = [[(samples[i].sample_id, token_ids[i]) for i in sc.prompt_indices(run, client)] for client in range(run.clients)]
    return prompts, tokenizer, sc.CATALOG_SHA256[split, seed]


def checked_folder(name: str) -> Path:
    folder = Path(name)
    if not folder.is_dir():
        raise SystemExit(f"there is no folder {folder}")
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty; nothing is overwritten")
    return folder


def check_environment() -> None:
    for name, value in (("VLLM_USE_V1", "1"), ("VLLM_ENABLE_V1_MULTIPROCESSING", "0")):
        if os.environ.get(name) != value:
            raise SystemExit(f"{name} must be {value}")


def execute(run: sc.Run, folder: Path, load_engine: Callable, prepare: Callable, timer: Callable[[], float]) -> tuple[list[str], list[str]]:
    """The run and its files except check.txt. Returns problems and notes."""
    config = read_config()
    prompts, tokenizer, catalog_sha256 = prepare(run, config)
    clients = sc.all_clients(run)
    if problem := sc.clients_problem(run, clients):
        raise RunProblem(problem)
    round_trips = [client.rtt_ms for client in clients[:run.clients]]

    streams = Streams(run.clients)
    try:
        return measure(run, folder, config, prompts, tokenizer, catalog_sha256, round_trips, streams, load_engine, timer)
    finally:
        streams.stop()


def measure(run: sc.Run, folder: Path, config: dict, prompts: list, tokenizer: Any, catalog_sha256: str, round_trips: list[float],
            streams: Streams, load_engine: Callable, timer: Callable[[], float]) -> tuple[list[str], list[str]]:
    engine = load_engine(config)
    if engine.max_num_seqs < run.clients:
        raise RunProblem(f"max_num_seqs {engine.max_num_seqs} of the engine is below the {run.clients} clients")

    watch = CollectionLog()
    before = resident_mb()
    watch.install()
    try:
        log = closed_loop(engine, round_trips, prompts, run.limit, streams.send, timer, watch)
    finally:
        watch.remove()
    after = resident_mb()
    engine.abort(log.open_requests)
    report = streams.finish()

    around = surroundings()
    problems = loop_problems(log, watch, report, round_trips, run.limit, tokenizer, engine.end_token_ids)
    problems += tree_problems(around["commit"], around["tree_clean"])
    notes = []
    if log.unbilled_share > NOTE_UNBILLED_SHARE:
        notes.append(f"the unbilled share of the loop is above {NOTE_UNBILLED_SHARE:.0%}")
    write_run(folder, log, watch, round_trips)
    meta = {
        "workload": run.workload, "clients": run.clients, "seed": run.seed, "limit": run.limit,
        "prompt_catalog_sha256": catalog_sha256, **around,
        "model": config["models"]["target"], "engine_arguments": engine.arguments,
        "max_num_seqs": engine.max_num_seqs, "max_num_batched_tokens": engine.max_num_batched_tokens, "kv_tokens": engine.kv_tokens,
        "end_token_ids": sorted(engine.end_token_ids),
        "rss_before_mb": before, "rss_after_mb": after,
        "loop_wall_ms": log.wall_ms, "billed_ms": log.billed_ms, "unbilled_share": log.unbilled_share,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return problems, notes


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", required=True, choices=sorted(sc.LIMITS))
    ap.add_argument("--clients", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True, help="seed of a natural run, label of a run with 96 tokens")
    ap.add_argument("--out-dir", required=True)
    return ap


def main(argv: list[str] | None = None, *, load_engine: Callable = VllmEngine.load, load_prompts: Callable = load_prompts,
         timer: Callable[[], float] = time.perf_counter) -> int:
    args = build_parser().parse_args(argv)
    try:
        run = sc.Run(args.workload, args.clients, args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    folder = checked_folder(args.out_dir)
    check_environment()
    for path in (sc.REPO_ROOT / "legacy" / "src", sc.REPO_ROOT / "scripts" / "s8"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        problems, notes = execute(run, folder, load_engine, load_prompts, timer)
    except RunProblem as exc:
        problems, notes = [str(exc)], []
    except Exception as exc:  # noqa: BLE001 - the reason must stand in check.txt, the whole trace in the log
        traceback.print_exc()
        problems, notes = [f"the run stopped: {last_line(exc)}"], []
    write_check(folder, problems, notes)
    print(f"{run.tag}: {'PROBLEM' if problems else 'OK'}")
    return EXIT_PROBLEM if problems else 0


def last_line(exc: BaseException) -> str:
    """The last line of the trace of an exception."""
    return "".join(traceback.format_exception_only(type(exc), exc)).strip().splitlines()[-1]


if __name__ == "__main__":
    sys.exit(main())
