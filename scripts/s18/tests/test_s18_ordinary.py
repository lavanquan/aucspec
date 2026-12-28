"""Tests of the run of ordinary decoding: clients, prompts, clock, events and self-checks. No GPU, no vLLM, no dataset.

Each test has the same case with a wrong variant of the code. The variant is the source of the module with one line
changed (mutant), and the check of the test must reject it.

  python -m pytest -q scripts/s18/tests                                      all tests
  python scripts/s18/tests/test_s18_ordinary.py --write DIR WORKLOAD N SEED  one run with the stand-in engine, in DIR
"""

from __future__ import annotations

import csv
import gc
import gzip
import hashlib
import json
import socket
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import ordinary_decoding as od  # noqa: E402
import s18_common as sc  # noqa: E402
import s8_common as kc  # noqa: E402

END_TOKEN = 256


def mutant(name: str, *changes: tuple[str, str]) -> types.ModuleType:
    """The module of the kit with each old text, which must stand there exactly once, replaced by the new one."""
    source = (KIT / f"{name}.py").read_text(encoding="utf-8")
    for old, new in changes:
        assert source.count(old) == 1, f"{old!r} stands {source.count(old)} times in {name}.py"
        source = source.replace(old, new)
    module = types.ModuleType(f"{name}_mutant")
    module.__file__ = str(KIT / f"{name}.py")
    sys.modules[module.__name__] = module  # dataclasses look their module up
    exec(compile(source, f"{name}_mutant.py", "exec"), module.__dict__)
    return module


def rejects(check, *args) -> None:
    """The check of a test must fail for the wrong variant."""
    with pytest.raises(AssertionError) as caught:
        check(*args)
    print(f"must fail, and failed: {str(caught.value).splitlines()[0][:200]}")


# ---- stand-ins ----

class Clock:
    """A timer in seconds, as time.perf_counter, moved by hand in ms."""

    def __init__(self) -> None:
        self.ms = 0.0

    def __call__(self) -> float:
        return self.ms / 1000.0

    def move(self, ms: float) -> None:
        self.ms += ms


class ByteTokenizer:
    """Token ids 0 to 255 are bytes, 256 is the end token."""
    eos_token_id = END_TOKEN

    def decode(self, ids, skip_special_tokens=True) -> str:
        assert skip_special_tokens
        return bytes(i for i in ids if i != END_TOKEN).decode("utf-8", errors="replace")


class FakeEngine:
    """The members of ordinary_decoding.VllmEngine. Serves as the scheduler of vLLM does: first one token for every
    running answer, then prompts in order of arrival while the budget lasts. A piece of text is held back while it
    ends inside a letter."""

    def __init__(self, clock: Clock, *, add_ms=0.0, step_ms=10.0, prompt_ms=0.0, queue_ms=0.0, budget=8192,
                 max_num_seqs=256, answer=None, in_step=None) -> None:
        self.clock, self.add_ms, self.step_ms, self.prompt_ms, self.queue_ms = clock, add_ms, step_ms, prompt_ms, queue_ms
        self.max_num_batched_tokens, self.max_num_seqs, self.kv_tokens = budget, max_num_seqs, 500_000
        self.end_token_ids = frozenset({END_TOKEN})
        self.arguments = {"model": "stand-in"}
        self.answer = answer or (lambda prompt, position: 97 + (sum(prompt) + position) % 26)
        self.in_step = in_step or (lambda engine: None)
        self.running, self.waiting, self.contexts, self.steps = [], [], [], 0

    def add(self, request_id, token_ids, limit, ignore_eos=False) -> None:
        assert isinstance(request_id, str) and token_ids and limit > 0
        assert request_id not in [r.id for r in self.running + self.waiting]
        self.waiting.append(SimpleNamespace(id=request_id, prompt=list(token_ids), limit=limit, ignore=ignore_eos,
                                            unread=len(token_ids), out=[], shown=""))
        self.clock.move(self.add_ms)

    def step(self):
        self.steps += 1
        budget, served = self.max_num_batched_tokens, []
        for request in list(self.running):
            need = request.unread or 1
            take = min(need, budget)
            budget -= take
            request.unread -= min(take, request.unread)
            if take == need:
                served.append(request)
        while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            request = self.waiting.pop(0)
            self.running.append(request)
            take = min(request.unread, budget)
            budget -= take
            request.unread -= take
            if not request.unread:
                served.append(request)
            self.clock.move(self.prompt_ms)
        self.contexts.append([len(r.prompt) + len(r.out) for r in served])
        self.in_step(self)
        outputs = []
        for request in served:
            token = self.answer(request.prompt, len(request.out))
            request.out.append(token)
            whole = ByteTokenizer().decode(request.out)
            piece = "" if whole.endswith("\ufffd") else whole[len(request.shown):]
            request.shown += piece
            reason = "stop" if token == END_TOKEN and not request.ignore else \
                "length" if len(request.out) >= request.limit else None
            if reason:
                self.running.remove(request)
            outputs.append((request.id, [token], piece, reason is not None, reason, 0))
        self.clock.move(self.step_ms)
        return outputs

    def queue(self):
        self.clock.move(self.queue_ms)
        return len(self.running), len(self.waiting)

    def abort(self, request_ids) -> None:
        self.running = [r for r in self.running if r.id not in request_ids]
        self.waiting = [r for r in self.waiting if r.id not in request_ids]


def loop(module, round_trips, limit, end_ms, engine, clock, send=None, prompts=None):
    prompts = prompts or [[(f"p-{i}", [i + 1])] for i in range(len(round_trips))]
    watch = module.CollectionLog()
    watch.install()
    try:
        return module.closed_loop(engine, round_trips, prompts, limit, send or (lambda *event: None), clock, watch, end_ms)
    finally:
        watch.remove()


def receive_times(log, round_trips) -> dict[int, list[float]]:
    """End of the step on the clock plus half a round trip, for each token of each client."""
    end = [s.clock_start_ms + s.add_ms + s.engine_ms + s.stream_ms for s in log.steps]
    times = defaultdict(list)
    for step, client in zip(log.token_step, log.token_client):
        times[client].append(round(end[step] + round_trips[client] / 2, 6))
    return times


# ---- the loop and its clock ----

def check_loop(module) -> None:
    clock = Clock()
    log = loop(module, [20.0, 40.0], 3, 140.0, FakeEngine(clock), clock)
    times = receive_times(log, [20.0, 40.0])
    assert times[0][:6] == [30, 40, 50, 80, 90, 100]
    assert times[1][:6] == [50, 60, 70, 120, 130, 140]
    in_window = [sum(30 < t <= 80 for t in times[c]) for c in (0, 1)]
    assert in_window == [3, 3]
    rates = [n / 0.050 for n in in_window]
    assert (min(rates), sum(rates)) == (60.0, 120.0)


def test_loop_of_two_clients():
    check_loop(od)


@pytest.mark.parametrize("old,new", [
    ("heapq.heappush(arrivals, (clock + round_trips[answer.client], answer.client))",
     "heapq.heappush(arrivals, (clock + round_trips[answer.client] / 2, answer.client))"),
    # a question enters a step that is already running, up to its end
    ("while arrivals and arrivals[0][0] <= clock:", "while arrivals and arrivals[0][0] <= clock + 10.0:"),
])
def test_loop_must_fail(old, new):
    rejects(check_loop, mutant("ordinary_decoding", (old, new)))


def test_a_question_waits_for_the_next_step():
    def check(module):  # it arrives at 15 ms, while the step from 10 to 20 ms runs
        clock = Clock()
        log = loop(module, [20.0, 30.0], 3, 60.0, FakeEngine(clock), clock)
        assert receive_times(log, [20.0, 30.0])[1][:3] == [45, 55, 65]
    check(od)
    rejects(check, mutant("ordinary_decoding", ("while arrivals and arrivals[0][0] <= clock:",
                                                "while arrivals and arrivals[0][0] <= clock + 9.999:")))


def check_clock(module) -> None:
    clock = Clock()
    engine = FakeEngine(clock, add_ms=1.0, step_ms=8.0, queue_ms=5.0)
    log = loop(module, [0.0], 1, 25.0, engine, clock, send=lambda *event: clock.move(1.0))
    assert [round(s.clock_start_ms, 6) for s in log.steps] == [0, 10, 20]
    for step, outside in zip(log.steps, log.unbilled_ms):
        assert [round(v, 6) for v in (step.add_ms, step.engine_ms, step.stream_ms, outside)] == [1, 8, 1, 5]


def test_clock_bills_add_engine_and_stream():
    check_clock(od)


@pytest.mark.parametrize("old,new", [
    ("clock += 1000.0 * (t3 - t0)", "clock += 1000.0 * (t3 - t0) + 5.0"),
    ("clock += 1000.0 * (t3 - t0)", "clock += 1000.0 * (t2 - t0)"),
])
def test_clock_must_fail(old, new):
    rejects(check_clock, mutant("ordinary_decoding", (old, new)))


def check_idle_jump(module) -> None:
    clock = Clock()
    log = loop(module, [20.0], 1, 90.0, FakeEngine(clock), clock)
    assert receive_times(log, [20.0])[0][:3] == [30, 60, 90]


def test_clock_jumps_when_idle():
    check_idle_jump(od)


def test_idle_jump_must_fail():
    # without the jump a step of an empty engine moves the clock by 10 ms, and an arrival at 15 ms waits for 20 ms
    def check(module):
        clock = Clock()
        log = loop(module, [30.0], 1, 90.0, FakeEngine(clock), clock)
        assert receive_times(log, [30.0])[0][:2] == [40, 80]
    check(od)
    rejects(check, mutant("ordinary_decoding", ("if not running and arrivals[0][0] > clock:", "if False:")))
    rejects(check_idle_jump, mutant("ordinary_decoding", ("clock = arrivals[0][0]", "clock = arrivals[0][0] + 1.0")))


def test_questions_enter_in_order_of_arrival_and_client():
    clock, seen = Clock(), []
    engine = FakeEngine(clock)
    engine.add = lambda rid, ids, limit, ignore_eos=False, add=engine.add: (seen.append(ids[0]), add(rid, ids, limit))
    loop(od, [30.0, 10.0, 30.0], 1, 16.0, engine, clock)
    assert seen == [2, 1, 3]  # client 1 arrives at 5 ms; clients 0 and 2 both at 15 ms


# ---- clients and prompts ----

def check_clients(module) -> None:
    for seed in range(5200, 5206):
        run = module.Run(module.NATURAL, 128, seed)
        assert module.clients_problem(run, module.all_clients(run)) is None
        assert module.drawn(seed, 64) == kc.drawn_clients(seed)
    trips = [c.rtt_ms for c in module.drawn(5201, 128)]
    assert (trips[31], trips[16]) == (28.304857690659205, 15.122674270939907)
    fixed = module.Run(module.FIXED96, 128, 4021)
    assert module.clients_problem(fixed, module.all_clients(fixed)) is None


def test_clients():
    check_clients(sc)


def test_clients_must_fail():
    run = sc.Run(sc.NATURAL, 64, 5201)
    assert "sum to" in sc.clients_problem(run, sc.drawn(5202, 128))
    rejects(check_clients, mutant("s18_common", ("trip = rng.uniform(15.0, 100.0)\n        speed = rng.uniform(20.0, 60.0)",
                                                 "speed = rng.uniform(20.0, 60.0)\n        trip = rng.uniform(15.0, 100.0)")))


def test_fixed_clients_file_is_checked(tmp_path):
    changed = tmp_path / "clients_fixed.csv"
    changed.write_bytes(sc.FIXED_CLIENTS_FILE.read_bytes().replace(b"18.44", b"18.45", 1))
    with pytest.raises(ValueError, match="sha256"):
        sc.fixed_clients(changed)


def check_prompts(module) -> None:
    three = module.prompt_indices(module.Run(module.NATURAL, 8, 5201), 3)
    assert three == list(range(240, 320))
    assert module.prompt_indices(module.Run(module.NATURAL, 128, 5201), 127) == list(range(1270, 1280))
    assert module.prompt_indices(module.Run(module.FIXED96, 64, 4011), 1)[0] == 116
    assert module.prompt_indices(module.Run(module.FIXED96, 128, 4021), 1)[0] == 58


def test_prompts():
    check_prompts(sc)
    rejects(check_prompts, mutant("s18_common", ("list(range(count * client, count * (client + 1)))",
                                                 "[client + run.clients * k for k in range(count)]")))


def check_cycle(module) -> None:
    clock = Clock()
    bank = [[(f"p-{i}", [i + 1]) for i in range(240, 320)]]
    log = loop(module, [0.0], 1, 810.0, FakeEngine(clock), clock, prompts=bank)
    assert [a.sample_id for a in log.answers][:81] == [f"p-{i}" for i in range(240, 320)] + ["p-240"]
    assert [a.number for a in log.answers][:81] == list(range(81))


def test_prompts_start_again():
    check_cycle(od)
    rejects(check_cycle, mutant("ordinary_decoding", ("bank[number % len(bank)]", "bank[min(number, len(bank) - 1)]")))


@pytest.mark.parametrize("workload,clients,seed", [
    ("natural", 32, 5201), ("natural", 64, 5206), ("fixed96", 64, 4021), ("fixed96", 128, 4020), ("other", 64, 5201)])
def test_unknown_runs_are_refused(workload, clients, seed):
    with pytest.raises(ValueError):
        sc.Run(workload, clients, seed)


def test_catalog_hash(monkeypatch):
    by_hand = hashlib.sha256(b'["a","b"]').hexdigest()
    monkeypatch.setitem(sc.CATALOGS, sc.NATURAL, ("test", 2))
    monkeypatch.setitem(sc.CATALOG_SHA256, ("test", 5201), by_hand)
    run = sc.Run(sc.NATURAL, 8, 5201)

    def check(module):
        assert module.catalog_problem(run, ["a", "b"]) is None
        assert "sha256" in str(module.catalog_problem(run, ["a", "c"]))
        assert "2 expected" in str(module.catalog_problem(run, ["a"]))
    check(sc)
    wrong = mutant("s18_common", ("if found != CATALOG_SHA256[split, seed]:", "if False:"))
    wrong.CATALOG_SHA256 = sc.CATALOG_SHA256
    rejects(check, wrong)


# ---- events and the reader ----

def reader_report(events: list[tuple[int, bytes]], clients: int) -> list[dict]:
    pairs = [socket.socketpair() for _ in range(clients)]
    process = subprocess.Popen([sys.executable, str(KIT / "stream_reader.py"), *(str(theirs.fileno()) for _, theirs in pairs)],
                               pass_fds=[theirs.fileno() for _, theirs in pairs], stdout=subprocess.PIPE, text=True)
    for _, theirs in pairs:
        theirs.close()
    for client, data in events:
        pairs[client][0].sendall(data)
    for ours, _ in pairs:
        ours.close()
    out, _ = process.communicate(timeout=30)
    assert process.returncode == 0
    return json.loads(out)["clients"]


def test_reader():
    first = od.event_bytes(7, [1, 2], "one\n\nline ")
    second = od.event_bytes(8, [3], "\u00e9\u4e2d")
    assert first == b'data: {"id":7,"t":[1,2],"text":"one\\n\\nline "}\n\n'
    cut = second.index("\u4e2d".encode()) + 1  # inside a letter
    found = reader_report([(0, first), (1, first), (0, second[:cut]), (1, second), (0, second[cut:])], 2)
    text = hashlib.sha256("one\n\nline \u00e9\u4e2d".encode()).hexdigest()
    size = len(first) + len(second)
    assert found == [{"events": 2, "tokens": 3, "bytes": size, "sha256": text, "rest": 0}] * 2


def small_run(module, tmp_path, monkeypatch, *, engine=None, clock=None, clients=None, workload="natural", number=8, seed=5201,
              answer=None, end_ms=None) -> tuple[int, Path]:
    """main() of the kit with the stand-in engine and tokenizer, prompts of a few tokens and the real reader."""
    clock = clock or Clock()
    engine = engine or FakeEngine(clock, step_ms=40.0, answer=answer)
    out = tmp_path / f"out{len(list(tmp_path.iterdir()))}"
    out.mkdir()
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(sc, "git_tree_clean", lambda *a: True)
    monkeypatch.setattr(sc, "git_commit", lambda *a: "0" * 40)
    code = module.main(["--workload", workload, "--clients", str(number), "--seed", str(seed), "--out-dir", str(out)],
                       load_engine=lambda config: engine, load_prompts=fake_prompts, timer=clock)
    return code, out


def fake_prompts(run, config):
    prompts = [[(f"gsm8k-{run.catalog[0]}-{i}", [1 + i % 90, 2, 3]) for i in sc.prompt_indices(run, c)] for c in range(run.clients)]
    return prompts, ByteTokenizer(), sc.CATALOG_SHA256[run.catalog[:2]]


def first_line(out: Path) -> str:
    return (out / "check.txt").read_text(encoding="utf-8").splitlines()[0]


def rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_run_writes_all_files(tmp_path, monkeypatch):
    code, out = small_run(od, tmp_path, monkeypatch)
    assert (code, (out / "check.txt").read_text(encoding="utf-8")) == (0, "OK\n")
    assert sorted(p.name for p in out.iterdir()) == ["answers.csv.gz", "check.txt", "clients.csv", "gc.csv", "meta.json",
                                                     "steps.csv.gz", "tokens.csv.gz"]
    steps, tokens, answers = (rows(out / f"{n}.csv.gz") for n in ("steps", "tokens", "answers"))
    assert list(steps[0]) == ["step", "clock_start_ms", "add_ms", "engine_ms", "stream_ms", "unbilled_ms", "running", "waiting",
                              "new_questions", "new_prompt_tokens", "tokens_out"]
    assert list(tokens[0]) == ["step", "client_id", "answer", "token_id"]
    assert list(answers[0]) == ["client_id", "answer", "sample_id", "prompt_tokens", "cached_prompt_tokens", "arrival_ms",
                                "first_step", "last_step", "tokens", "reason"]
    assert (out / "gc.csv").read_text(encoding="utf-8") == "step,generation,ms,billed\n"
    clients = list(csv.DictReader((out / "clients.csv").open(encoding="utf-8")))
    assert [float(r["rtt_ms"]) for r in clients] == [c.rtt_ms for c in kc.drawn_clients(5201)[:8]]
    assert len(tokens) == sum(int(s["tokens_out"]) for s in steps) == sum(int(a["tokens"]) for a in answers)
    assert float(steps[-1]["clock_start_ms"]) < 150_000 <= float(steps[-1]["clock_start_ms"]) + 40.0
    assert {a["reason"] for a in answers} == {"length", "open"}
    assert [a["sample_id"] for a in answers if a["client_id"] == "3"][0] == "gsm8k-test-240"
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert (meta["workload"], meta["clients"], meta["seed"], meta["limit"]) == ("natural", 8, 5201, 512)
    assert meta["prompt_catalog_sha256"] == sc.CATALOG_SHA256["test", 5201]
    assert (meta["commit"], meta["tree_clean"], meta["max_num_seqs"], meta["unbilled_share"]) == ("0" * 40, True, 256, 0.0)
    for key in ("model", "engine_arguments", "max_num_batched_tokens", "kv_tokens", "library_versions", "node", "device",
                "rss_before_mb", "rss_after_mb", "loop_wall_ms", "billed_ms"):
        assert key in meta


def test_an_event_left_out_is_a_problem(tmp_path, monkeypatch):
    def check(module):
        code, out = small_run(module, tmp_path, monkeypatch)
        assert (code, first_line(out)) == (0, "OK")
    check(od)
    wrong = mutant("ordinary_decoding", ("self.sockets[client].sendall(event_bytes(request, tokens, text))",
                                         "request != 11 and self.sockets[client].sendall(event_bytes(request, tokens, text))"))
    rejects(check, wrong)
    code, out = small_run(wrong, tmp_path, monkeypatch)
    assert code == 3 and "events" in (out / "check.txt").read_text(encoding="utf-8")


# ---- self-checks ----

WORD = list("a\u00e9\u4e2d".encode())  # 1, 2 and 3 bytes


def test_pieces_join_to_the_decoded_answer(tmp_path, monkeypatch):
    def answer(prompt, position):
        return END_TOKEN if position == 12 else WORD[position % 6]

    def check(module):
        code, out = small_run(module, tmp_path, monkeypatch, answer=answer)
        assert (code, first_line(out)) == (0, "OK")
        assert {a["reason"] for a in rows(out / "answers.csv.gz")} <= {"stop", "open"}
    check(od)
    rejects(check, mutant("ordinary_decoding", ("answer.pieces.append(text)", "answer.tokens != 3 and answer.pieces.append(text)")))


def test_an_answer_cut_inside_a_letter_is_no_problem(tmp_path, monkeypatch):
    # 96 tokens end behind the second of the three bytes of a letter, which the engine never sends
    def answer(prompt, position):
        return WORD[3 + position % 3] if position >= 94 else 97
    code, out = small_run(od, tmp_path, monkeypatch, workload="fixed96", number=64, seed=4011, answer=answer)
    assert (code, first_line(out)) == (0, "OK")
    assert od.sent_text(ByteTokenizer(), [97, *WORD[3:5]]) == "a"
    assert od.sent_text(ByteTokenizer(), [97, *WORD[3:6]]) == "a\u4e2d"


def collected(module, tmp_path, monkeypatch, where: str):
    clock = Clock()
    engine = FakeEngine(clock, step_ms=40.0)
    if where == "step":
        engine.in_step = lambda e: e.steps == 5 and gc.collect()
    else:
        queue = engine.queue
        engine.queue = lambda: (engine.steps == 5 and gc.collect(), queue())[1]
    code, out = small_run(module, tmp_path, monkeypatch, engine=engine, clock=clock)
    return code, list(csv.DictReader((out / "gc.csv").open(encoding="utf-8")))


def test_collections(tmp_path, monkeypatch):
    def check(module):
        code, found = collected(module, tmp_path, monkeypatch, "step")
        assert code == 3
        assert [(r["step"], r["generation"], r["billed"]) for r in found] == [("4", "2", "1")]
        code, found = collected(module, tmp_path, monkeypatch, "queue")
        assert code == 0
        assert [(r["step"], r["generation"], r["billed"]) for r in found] == [("4", "2", "0")]
    check(od)
    rejects(check, mutant("ordinary_decoding", ("gc.callbacks.append(self)", "pass"), ("gc.callbacks.remove(self)", "pass")))
    assert gc.isenabled()


def test_engine_limit_below_the_clients(tmp_path, monkeypatch):
    def check(module):
        clock = Clock()
        engine = FakeEngine(clock, step_ms=40.0, max_num_seqs=64)
        code, out = small_run(module, tmp_path, monkeypatch, engine=engine, clock=clock, number=128)
        assert (code, first_line(out), engine.steps) == (3, "PROBLEM", 0)
        assert "max_num_seqs 64" in (out / "check.txt").read_text(encoding="utf-8")
    check(od)
    rejects(check, mutant("ordinary_decoding", ("if engine.max_num_seqs < run.clients:", "if False:")))


def two_tokens(engine):
    step = engine.step

    def changed():
        out = step()
        if engine.steps == 5:
            rid, tokens, text, *rest = out[0]
            out[0] = (rid, [*tokens, 97], text + "a", *rest)
        return out
    engine.step = changed
    return engine


def no_token(engine):
    step = engine.step

    def changed():
        out = step()
        return out[1:] if engine.steps == 5 else out
    engine.step = changed
    return engine


@pytest.mark.parametrize("change,line", [
    (two_tokens, "if len(tokens) != 1 or answer.last_step == step:"),
    (no_token, "if len(served) != len(asking):"),
])
def test_one_token_for_each_running_answer(tmp_path, monkeypatch, change, line):
    def check(module):
        clock = Clock()
        code, out = small_run(module, tmp_path, monkeypatch, engine=change(FakeEngine(clock, step_ms=40.0)), clock=clock)
        lines = (out / "check.txt").read_text(encoding="utf-8")
        assert code == 3 and "one token" in lines
    check(od)
    wrong = mutant("ordinary_decoding", (line, "if False:"))
    rejects(check, wrong)


def test_a_waiting_request_is_a_problem_unless_the_prompts_exceed_the_budget(tmp_path, monkeypatch):
    def outcome(module, budget, stuck):
        clock = Clock()
        engine = FakeEngine(clock, step_ms=40.0, budget=budget)
        if stuck:
            engine.queue = lambda: (len(engine.running) - 1, 1)
        return small_run(module, tmp_path, monkeypatch, engine=engine, clock=clock, number=16)[0]
    assert outcome(od, 8192, False) == 0
    assert outcome(od, 20, False) == 0  # 16 prompts of 3 tokens do not fit into 20: they are read in several steps
    assert outcome(od, 8192, True) == 3
    assert outcome(mutant("ordinary_decoding", ("if waiting and not over_budget:", "if False:")), 8192, True) == 0


def test_limit_and_end_token(tmp_path, monkeypatch):
    def outcome(change):
        clock = Clock()
        engine = FakeEngine(clock, step_ms=40.0)
        add = engine.add
        engine.add = lambda rid, ids, limit, ignore_eos=False: add(rid, ids, change(limit))
        code, out = small_run(od, tmp_path, monkeypatch, engine=engine, clock=clock)
        return code, (out / "check.txt").read_text(encoding="utf-8")
    assert outcome(lambda limit: limit)[0] == 0
    code, text = outcome(lambda limit: limit + 1)
    assert code == 3 and "more tokens than the limit" in text
    code, text = outcome(lambda limit: limit - 1)
    assert code == 3 and "without the end token" in text


def test_a_client_without_a_token_in_the_window(tmp_path, monkeypatch):
    clock = Clock()
    engine = FakeEngine(clock, step_ms=60_000.0)  # steps end at about 60 and 120 s; client 0 only ever waits
    step = engine.step
    engine.step = lambda: [o for o in step() if o[0] != "0"]
    code, out = small_run(od, tmp_path, monkeypatch, engine=engine, clock=clock)
    assert code == 3 and "without a token" in (out / "check.txt").read_text(encoding="utf-8")


def test_changed_tree_and_unknown_commit(tmp_path, monkeypatch):
    code, out = small_run(od, tmp_path, monkeypatch)
    assert code == 0
    for name, value, words in (("git_tree_clean", False, "worktree"), ("git_tree_clean", None, "worktree"), ("git_commit", None, "commit")):
        def main(*args, name=name, value=value, **kw):
            monkeypatch.setattr(sc, name, lambda *a: value)
            return od.main(*args, **kw)
        code, out = small_run(SimpleNamespace(main=main), tmp_path, monkeypatch)
        assert code == 3 and words in (out / "check.txt").read_text(encoding="utf-8")


FORBIDDEN = ("floor", "goodput", "tokens/s", "step_ms")


def test_no_rate_in_check_and_job_output(tmp_path, monkeypatch, capfd):
    def check(module):
        clock = Clock()
        engine = FakeEngine(clock, step_ms=40.0, queue_ms=5.0)  # an unbilled share above 5% gives a NOTE
        capfd.readouterr()
        _, out = small_run(module, tmp_path, monkeypatch, engine=engine, clock=clock)
        text = (out / "check.txt").read_text(encoding="utf-8")
        assert text.splitlines()[0] == "OK" and text.splitlines()[1].startswith("NOTE ")
        everything = (text + "".join(capfd.readouterr())).lower()
        assert not [word for word in FORBIDDEN if word in everything]
    check(od)
    rejects(check, mutant("ordinary_decoding", ("def write_check(folder: Path, problems: list[str], notes: list[str]) -> None:",
                                                "def write_check(folder: Path, problems: list[str], notes: list[str]) -> None:\n"
                                                "    notes = [*notes, 'floor 12.3 tokens/s']")))


def test_output_folder_and_environment(tmp_path, monkeypatch):
    code, out = small_run(od, tmp_path, monkeypatch)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    arguments = ["--workload", "natural", "--clients", "8", "--seed", "5201", "--out-dir"]
    with pytest.raises(SystemExit, match="not empty"):
        od.main([*arguments, str(out)])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    with pytest.raises(SystemExit, match="no folder"):
        od.main([*arguments, str(tmp_path / "absent")])
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with pytest.raises(SystemExit, match="VLLM_ENABLE_V1_MULTIPROCESSING"):
        od.main([*arguments, str(empty)])
    assert not list(empty.iterdir())


def test_a_crash_leaves_a_problem(tmp_path, monkeypatch):
    clock = Clock()
    engine = FakeEngine(clock, step_ms=40.0)

    def stop(e):
        if e.steps == 5:
            raise RuntimeError("no such memory")
    engine.in_step = stop
    code, out = small_run(od, tmp_path, monkeypatch, engine=engine, clock=clock)
    assert code == 3
    assert (out / "check.txt").read_text(encoding="utf-8").splitlines() == ["PROBLEM", "the run stopped: RuntimeError: no such memory"]
    assert gc.isenabled()


# ---- the calls to vLLM, against a stand-in with its names ----

def test_engine_calls():
    calls = []

    class Engine:
        vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=256, max_num_batched_tokens=8192),
                                      cache_config=SimpleNamespace(num_gpu_blocks=100, block_size=16))
        processor = SimpleNamespace(generation_config_fields={"eos_token_id": [151645, 151643]})
        engine_core = SimpleNamespace(engine_core=SimpleNamespace(scheduler=SimpleNamespace(running=[1, 2], waiting=[3])))

        def add_request(self, *words):
            calls.append(("add_request", *words))

        def step(self):
            return [SimpleNamespace(request_id="5", finished=True, num_cached_tokens=16,
                                    outputs=[SimpleNamespace(token_ids=[7], text="x", finish_reason="stop")])]

        def abort_request(self, ids):
            calls.append(("abort_request", ids))

    engine = od.VllmEngine(Engine(), sampling_params=lambda **kw: kw, tokens_prompt=dict, delta="DELTA", arguments={}, eos_token_id=151645)
    engine.add("5", [1, 2], 96)
    assert calls.pop() == ("add_request", "5", {"prompt_token_ids": [1, 2]}, {
        "temperature": 0.0, "top_p": 1.0, "max_tokens": 96, "detokenize": True, "skip_special_tokens": True,
        "output_kind": "DELTA", "ignore_eos": False})
    assert engine.step() == [("5", [7], "x", True, "stop", 16)]
    assert engine.queue() == (2, 1)
    engine.abort(["5"])
    assert calls.pop() == ("abort_request", ["5"])
    assert (engine.max_num_seqs, engine.max_num_batched_tokens, engine.kv_tokens) == (256, 8192, 1600)
    assert engine.end_token_ids == {151643, 151645}


def write_fake_run(out: Path, workload: str, clients: int, seed: int) -> int:
    """One run with the stand-in engine: step time 20 ms and 0.2 ms for each running answer."""
    clock = Clock()
    engine = FakeEngine(clock, step_ms=20.0, prompt_ms=0.5, in_step=lambda e: clock.move(0.2 * len(e.running)),
                        answer=lambda prompt, position: END_TOKEN if position == 150 + sum(prompt) % 200 else 97 + position % 26)
    out.mkdir(parents=True, exist_ok=True)
    return od.main(["--workload", workload, "--clients", str(clients), "--seed", str(seed), "--out-dir", str(out)],
                   load_engine=lambda config: engine, load_prompts=fake_prompts, timer=clock)


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] != "--write":
        raise SystemExit("usage: test_s18_ordinary.py --write DIR WORKLOAD N SEED")
    sys.exit(write_fake_run(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])))
