"""Tests of the timings of steps and checks. No GPU, no vLLM, no dataset: stand-in engine, timer and modules.

  python scripts/s18/tests/test_s18_timing.py --write DIR TARGET CONTEXTS   one run with the stand-in engine, in DIR
"""

from __future__ import annotations

import ast
import json
import re
import statistics
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_s18_ordinary import END_TOKEN, FORBIDDEN, Clock, FakeEngine, mutant, rejects, rows  # noqa: E402

import ordinary_decoding as od  # noqa: E402
import s18_common as sc  # noqa: E402
import step_timing as st  # noqa: E402

sys.path.insert(0, str(sc.REPO_ROOT / "legacy" / "src"))


class NumberTokenizer:
    """A text is a row of numbers, and a token is one of them. Words count as one token each."""

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [int(word) if word.isdigit() else 5 for word in text.split()]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def numbered_articles(length=800):
    for k in range(1, 100_000):
        yield " ".join(str(1000 * k + i) for i in range(length))


class FakeBench:
    def __init__(self, clock, *, tail=st.DRAFTS + 1, share=1.0, check_ms=lambda b, d: 17.2 + 4.87 * b, **engine) -> None:
        self.clock, self.check_ms, self.share = clock, check_ms, share
        self.engine = FakeEngine(clock, **{"answer": lambda prompt, position: 97 + position % 26, **engine})
        self.tokenizer, self.native_tail = NumberTokenizer(), tail
        self.model, self.folder = "stand-in", Path("/models/stand-in")
        self.checked: list[tuple[int, list[int], list[int]]] = []  # tail, lengths of the contexts, numbers of drafts
        self.asked: list[list[int]] = []
        add = self.engine.add
        self.engine.add = lambda rid, ids, limit, ignore_eos=False: (self.asked.append(list(ids)), add(rid, ids, limit, ignore_eos))

    def set_tail(self, tail):
        self.native_tail = tail

    def verify(self, requests):
        self.checked.append((self.native_tail, [len(c) for c, _, _ in requests], [len(d.token_ids) for _, d, _ in requests]))
        assert {(d.distribution_payload, d.worker_id, r) for _, d, r in requests} == {("delta_proposal", -1, 512)}
        self.clock.move(self.check_ms(len(requests), len(requests[0][1].token_ids)))
        return [SimpleNamespace(accepted_length=int(self.share * len(d.token_ids))) for _, d, _ in requests]

    def build(self, prompt):
        return [7] * 30 + self.tokenizer.encode(prompt)

    def question_prompts(self):
        return [f"{i + 1} {i + 2} question" for i in range(64)]

    def articles(self):
        return numbered_articles()

    def draft(self, context, answer):
        return [t if (i + len(context)) % 9 else t + 1 for i, t in enumerate(answer)]


def timings(module, bench):
    watch = module.od.CollectionLog()
    return module.Timings(bench, Path("."), SimpleNamespace(send=lambda *event: None), bench.clock, watch)


def column(rows_, name):
    return [row[st.TIMING_COLUMNS.index(name)] for row in rows_]


# ---- steps ----

def check_full_steps(module) -> None:
    clock = Clock()
    bench = FakeBench(clock, step_ms=10.0, prompt_ms=4.0, budget=256)  # one prompt of 252 tokens ends in each step
    found = timings(module, bench).steps(300, 3)
    served = [len(c) for c in bench.engine.contexts]
    assert served == [1, 2] + [3] * 97  # the third step reads the third prompt, so it is not full
    assert len(found) == 96
    assert {round(ms, 6) for ms in column(found, "ms")} == {10.0}
    assert column(found, "repeat") == list(range(1, 97)) and set(column(found, "size")) == {3}


def test_only_full_steps_are_stored():
    check_full_steps(st)
    rejects(check_full_steps, mutant("step_timing", ("full = not unread\n", "full = True\n"),
                                     ("if len({output[0] for output in outputs}) != len(place)", "if False")))
    rejects(check_full_steps, mutant("step_timing", ("full = not unread\n", "full = len(unread) < 2\n")))


def check_length(module) -> None:
    bench = FakeBench(Clock())
    found = timings(module, bench).steps(300, 1)
    assert [len(ids) for ids in bench.asked] == [252]
    assert bench.engine.contexts[0] == [252]
    assert (bench.engine.contexts[1], bench.engine.contexts[96], len(bench.engine.contexts)) == ([253], [348], 97)
    assert len(found) == 96 and set(column(found, "prompt_tokens_read")) == {0}
    assert not bench.engine.running  # the answer was aborted


def test_length_of_the_contexts():
    check_length(st)
    rejects(check_length, mutant("step_timing", ("length = context - HALF_SPAN\n        self._fits", "length = context\n        self._fits")))


def test_the_limit_leaves_room_for_the_steps():
    # 8192 tokens per step, m = 64 and L = 4000: 252,928 tokens are read in 31 steps; the first answer gets 31 + 96 tokens
    for size, context, limit in ((3, 300, 98), (64, 300, 99), (128, 300, 101), (64, 4000, 128)):
        bench = FakeBench(Clock())
        additions, _ = timings(st, bench)._answers(size, context)
        assert {a[2] for a in additions} == {limit} and {a[3] for a in additions} == {True}


def check_pieces(module) -> None:
    bench = FakeBench(Clock())
    run = timings(module, bench)
    run.steps(300, 16)
    run.steps(300, 8)
    run.questions(300)
    run.checks(300, 4, 8, "check")
    assert len(bench.asked) == 16 + 8 + 16 + 8 + 4
    assert len({tuple(ids[:16]) for ids in bench.asked}) == len(bench.asked)
    assert len({token for ids in bench.asked for token in ids}) == sum(len(ids) for ids in bench.asked)


def test_no_two_requests_share_a_text():
    check_pieces(st)
    rejects(check_pieces, mutant("step_timing", ("                del self.rest[:length]\n", ""),
                                 ("if start not in self.starts:", "if True:")))


def test_a_repeated_start_is_left_out():
    pieces = st.Pieces(iter(["1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18"] * 2), NumberTokenizer())
    assert pieces.take(18) == list(range(1, 19))
    assert pieces.take(17) == list(range(2, 19))
    with pytest.raises(RuntimeError, match="used up"):
        pieces.take(1)


# ---- question ----

def check_question(module) -> None:
    clock = Clock()
    bench = FakeBench(clock, step_ms=10.0, prompt_ms=4.0)
    run = timings(module, bench)
    steps = run.steps(300, 16)
    before = len(bench.engine.contexts)
    questions = run.questions(300)
    q = statistics.median(column(questions, "ms")) - statistics.median(column(steps, "ms"))
    assert q == pytest.approx(4.0)
    assert set(column(questions, "prompt_tokens_read")) == {252} and column(questions, "repeat") == list(range(1, 9))
    served = [len(c) for c in bench.engine.contexts[before:]]
    places = [i for i, n in enumerate(served) if n == 17]
    assert len(places) == 8 and {b - a for a, b in zip(places, places[1:])} == {4}
    assert set(served) == {16, 17} and not bench.engine.running


def test_cost_of_a_question():
    check_question(st)
    rejects(check_question, mutant("step_timing", (
        "                    pass\n", '                    rows.append([context, "question", QUESTION_ANSWERS, repeat, *_, length, "", "", ""])\n')))


# ---- check ----

def check_checks(module) -> None:
    bench = FakeBench(Clock())
    found = timings(module, bench).checks(300, 4, 8, "check")
    assert [lengths for _, lengths, _ in bench.checked] == [[165 + 9 * k] * 4 for k in range(31)]
    assert bench.checked[-1][1] == [435] * 4
    assert column(found, "repeat") == list(range(2, 32))
    assert {round(ms, 6) for ms in column(found, "ms")} == {36.68}  # 17.2 + 4 x 4.87
    assert set(column(found, "drafted")) == {32} and set(column(found, "accepted")) == {32} and set(column(found, "draft_tokens")) == {8}
    assert {n for _, _, drafts in bench.checked for n in drafts} == {8}


def test_checks():
    check_checks(st)
    rejects(check_checks, mutant("step_timing", ("if call > 1:", "if True:")))
    rejects(check_checks, mutant("step_timing", ("start = context - CHECK_BEFORE + CHECK_GROWTH * (call - 1)",
                                                 "start = context - CHECK_BEFORE + 8 * (call - 1)")))


def test_drafts_are_the_text_behind_the_context():
    bench, seen = FakeBench(Clock()), []
    verify = bench.verify
    bench.verify = lambda requests: (seen.append([(c, d.token_ids) for c, d, _ in requests]), verify(requests))[1]
    timings(st, bench).checks(300, 1, 8, "check")
    prompt, written = bench.asked[0], [97 + i % 26 for i in range(288)]
    whole = prompt + written
    for k, [(context, drafts)] in enumerate(seen):
        assert context + drafts == whole[:165 + 9 * k + 8]


def check_tail_of_the_checks(module) -> None:
    with pytest.raises(ValueError, match="native_tail 8 is too small for 8"):
        try:
            timings(module, FakeBench(Clock(), tail=8)).checks(300, 4, 8, "check")
        except AssertionError:
            raise
        assert False, "a tail of 8 was accepted for 8 drafted tokens"


def test_tail():
    check_tail_of_the_checks(st)
    st.check_tail(9, 8)
    rejects(check_tail_of_the_checks, mutant("step_timing", ("if native_tail < drafts + 1:", "if native_tail < drafts:")))


# ---- sizes that are not measured ----

def test_sizes_without_memory_or_place():
    small = FakeBench(Clock())
    small.engine.kv_tokens = 64 * 400
    with pytest.raises(st.NotMeasured, match="memory"):
        timings(st, small).steps(300, 128)
    assert len(timings(st, small).steps(300, 16)) == 96
    with pytest.raises(st.NotMeasured, match="at most 64"):
        timings(st, FakeBench(Clock(), max_num_seqs=64)).steps(300, 128)


def test_an_answer_taken_back_is_not_measured():
    bench = FakeBench(Clock())
    bench.engine.in_step = lambda e: None
    step = bench.engine.step
    bench.engine.step = lambda: step()[1:] if bench.engine.steps == 40 else step()
    run = timings(st, bench)
    with pytest.raises(st.NotMeasured, match="every answer"):
        run.steps(300, 16)
    assert not bench.engine.running
    run._measured(lambda: run.steps(300, 8), "step 8 at context 300")
    assert len(run.rows) == 96


# ---- prompts with articles ----

@pytest.mark.parametrize("length", [2000, 4000])
def test_summary_prompts(length):
    bench, articles = FakeBench(Clock()), numbered_articles(37)
    found = [st.summary_prompt(articles, bench.tokenizer, bench.build, length) for _ in range(3)]
    assert all(length - 10 <= len(ids) <= length for ids in found)
    assert found[0] != found[1]


# ---- one run ----

def run_main(module, tmp_path, monkeypatch, bench, contexts="300", target="7b"):
    out = tmp_path / f"out{len(list(tmp_path.iterdir()))}"
    out.mkdir()
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(sc, "git_tree_clean", lambda *a: True)
    monkeypatch.setattr(sc, "git_commit", lambda *a: "0" * 40)

    def load(name):
        if isinstance(bench, Exception):
            load.calls += 1
            raise bench
        return bench
    load.calls = 0
    code = module.main(["--target", target, "--contexts", contexts, "--out-dir", str(out)], load=load,
                       timer=getattr(bench, "clock", Clock()))
    return code, out, load.calls


def test_run_writes_all_files(tmp_path, monkeypatch, capfd):
    bench = FakeBench(Clock(), step_ms=30.0, prompt_ms=2.0)
    code, out, _ = run_main(st, tmp_path, monkeypatch, bench, "300,2000")
    assert code == 0 and (out / "check.txt").read_text(encoding="utf-8").splitlines() == [
        "OK", "NOTE the checks at context 300 accepted 100.0% of the drafted tokens",
        "NOTE the checks at context 2000 accepted 100.0% of the drafted tokens"]
    assert sorted(p.name for p in out.iterdir()) == ["check.txt", "gc.csv", "matches.csv.gz", "meta.json", "timing.csv.gz"]
    found = rows(out / "timing.csv.gz")
    assert list(found[0]) == st.TIMING_COLUMNS == [
        "context", "kind", "size", "repeat", "ms", "add_ms", "engine_ms", "stream_ms", "prompt_tokens_read", "accepted", "drafted", "draft_tokens"]
    counts = Counter((r["context"], r["kind"], int(r["size"])) for r in found)
    expected = {}
    for context, step_sizes in (("300", (8, 16, 32, 64, 128)), ("2000", (8, 16, 32, 64))):
        expected |= {(context, "step", m): 96 for m in step_sizes} | {(context, "question", 16): 8}
        expected |= {(context, "check", b): 30 for b in (1, 4, 8, 11, 16, 32, 64)}
    expected |= {("300", "check16", b): 30 for b in (1, 8, 16, 32)}
    assert counts == expected
    assert {(r["kind"], r["draft_tokens"]) for r in found} == {("step", ""), ("question", ""), ("check", "8"), ("check16", "16")}
    assert {r["drafted"] for r in found if r["kind"] == "check16" and r["size"] == "8"} == {"128"}
    # the tail grows only behind the last check with 8 drafts
    kinds = [(tail, drafts[0]) for tail, _, drafts in bench.checked]
    assert kinds == sorted(kinds) and set(kinds) == {(9, 8), (17, 16)}
    matches = rows(out / "matches.csv.gz")
    assert list(matches[0]) == st.MATCH_COLUMNS == ["context", "prompt", "pos", "target_token_id", "draft_token_id", "match", "is_eos",
                                                    "prompt_tokens", "answer_tokens"]
    assert Counter(m["context"] for m in matches) == {"300": 64 * 512, "2000": 64 * 512}
    assert all((m["match"] == "1") == (m["target_token_id"] == m["draft_token_id"]) for m in matches)
    assert all(1990 <= int(m["prompt_tokens"]) <= 2000 for m in matches if m["context"] == "2000")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert (meta["target"], meta["model_folder"], meta["dies"], meta["gpu_memory_utilization"], meta["contexts"], meta["kv_tokens"]) == (
        "7b", "/models/stand-in", 1, 0.70, [300, 2000], 500_000)
    assert not [word for word in FORBIDDEN if word in "".join(capfd.readouterr()).lower()]
    collections = (out / "gc.csv").read_text(encoding="utf-8").splitlines()
    assert collections[0] == "step,generation,ms,billed" and all(row.endswith(",0") for row in collections[1:])


def test_answers_that_end(tmp_path, monkeypatch):
    bench = FakeBench(Clock(), answer=lambda prompt, position: END_TOKEN if position == 20 + prompt[-2] % 7 else 97)
    code, out, _ = run_main(st, tmp_path, monkeypatch, bench)
    assert code == 0  # the timed answers go on behind the end token
    matches = rows(out / "matches.csv.gz")
    last = {m["prompt"]: m for m in matches}
    assert len(last) == 64 and all(m["is_eos"] == "1" and int(m["answer_tokens"]) == int(m["pos"]) + 1 for m in last.values())
    assert sum(m["is_eos"] == "1" for m in matches) == 64


def test_low_acceptance_is_a_problem(tmp_path, monkeypatch):
    def check(module):
        # 6 of 8 and 12 of 16 drafted tokens are exactly 0.75, which is enough
        code, out, _ = run_main(module, tmp_path, monkeypatch, FakeBench(Clock(), share=0.75))
        assert (code, (out / "check.txt").read_text(encoding="utf-8").splitlines()) == (
            0, ["OK", "NOTE the checks at context 300 accepted 75.0% of the drafted tokens"])
        # 5 of 8 and 11 of 16
        code, out, _ = run_main(module, tmp_path, monkeypatch, FakeBench(Clock(), share=0.7))
        assert (code, (out / "check.txt").read_text(encoding="utf-8").splitlines()) == (
            3, ["PROBLEM", "the checks at context 300 accepted less than 75% of the drafted tokens",
                "NOTE the checks at context 300 accepted 62.5% of the drafted tokens",
                "NOTE the checks with 16 drafted tokens accepted less than 75% of them"])
    check(st)
    for other in ("0.90", "0.60"):
        rejects(check, mutant("step_timing", ("MIN_ACCEPTED = 0.75", f"MIN_ACCEPTED = {other}")))


def test_missing_sizes(tmp_path, monkeypatch):
    bench = FakeBench(Clock())
    bench.engine.kv_tokens = 100 * 368  # 64 answers fit, 128 do not
    code, out, _ = run_main(st, tmp_path, monkeypatch, bench)
    assert code == 0
    assert lines_of(out) == [
        "OK", "NOTE not measured: step 128 at context 300: the memory for the contexts is too small"]


def lost(bench, kind, size):
    """The engine serves this size not as planned: a step with size answers leaves one out, or a check gives no time."""
    if kind == "check":
        verify = bench.verify

        def changed(requests):
            if (len(requests), len(requests[0][1].token_ids)) == (size, 8):
                raise st.NotMeasured("left out")
            return verify(requests)
        bench.verify = changed
    else:
        leave_one_out(bench.engine, size)
    return bench


def leave_one_out(engine, size):
    """With size timed answers in the engine, the first one gets no token. Timed answers have limits below 200."""
    add, step, limits = engine.add, engine.step, {}

    def changed(request_id, prompt, limit, *rest):
        limits[request_id] = limit
        return add(request_id, prompt, limit, *rest)

    def shorter():
        whole = len(engine.running) + len(engine.waiting) == size
        outputs = step()
        return outputs[1:] if whole and limits[outputs[0][0]] < 200 else outputs
    engine.add, engine.step = changed, shorter


@pytest.mark.parametrize("kind, size, wanted", [("step", m, 96) for m in (8, 16, 32, 64)] + [("check", b, 30) for b in (1, 4, 8, 11, 16, 32, 64)])
def test_each_missing_size_is_a_problem(tmp_path, monkeypatch, kind, size, wanted):
    line = f"{kind} {size} at context 300 has 0 rows, {wanted} expected"

    def check(module):
        monkeypatch.setattr(module, "NotMeasured", st.NotMeasured)
        code, out, _ = run_main(module, tmp_path, monkeypatch, lost(FakeBench(Clock()), kind, size))
        found = [x for x in lines_of(out) if not x.startswith(("NOTE", "question"))]  # 16 answers also carry the questions
        assert (code, found) == (3, ["PROBLEM", line])
    check(st)
    rejects(check, mutant("step_timing", ('MAY_BE_MISSING = {("step", 128)}', f'MAY_BE_MISSING = {{("step", 128), ("{kind}", {size})}}')))


def test_missing_questions_are_a_problem(tmp_path, monkeypatch):
    bench = FakeBench(Clock())
    leave_one_out(bench.engine, 17)
    code, out, _ = run_main(st, tmp_path, monkeypatch, bench)
    assert code == 3 and "question at context 300 has 0 rows, 8 expected" in lines_of(out)


def check_not_loading(module, tmp_path, monkeypatch) -> None:
    try:
        code, out, calls = run_main(module, tmp_path, monkeypatch, RuntimeError("first line\nno room on the die"))
    except RuntimeError as exc:
        raise AssertionError(f"not caught: {exc}") from None
    assert (code, calls) == (3, 1)
    assert (out / "check.txt").read_text(encoding="utf-8") == "PROBLEM did not load\nno room on the die\n"
    assert [p.name for p in out.iterdir()] == ["check.txt"]


def test_an_engine_that_does_not_load(tmp_path, monkeypatch):
    check_not_loading(st, tmp_path, monkeypatch)
    wrong = mutant("step_timing", ("    except Exception as exc:  # noqa: BLE001 - recorded once; there is no second attempt",
                                   "    except KeyError as exc:"))
    rejects(check_not_loading, wrong, tmp_path, monkeypatch)


def lines_of(out):
    """The lines of check.txt without the accepted share, which test_low_acceptance_is_a_problem looks at."""
    return [line for line in (out / "check.txt").read_text(encoding="utf-8").splitlines()
            if not re.fullmatch(r"NOTE the checks at context \d+ accepted [\d.]+% of the drafted tokens", line)]


def test_a_stop_leaves_what_was_measured(tmp_path, monkeypatch):
    bench = FakeBench(Clock())
    bench.draft = lambda context, answer: 1 / 0
    code, out, _ = run_main(st, tmp_path, monkeypatch, bench)
    assert (code, lines_of(out)) == (3, ["PROBLEM", "stopped at context 300", "NOTE the error: ZeroDivisionError: division by zero"])
    assert {(r["kind"], r["size"]) for r in rows(out / "timing.csv.gz")} == {
        ("step", "16"), ("step", "64"), ("question", "16"), ("check", "16"), ("check", "64")}


class Killed(BaseException):
    """A kill of the process: nothing in the script may run after it."""


def stop_in(bench, where, error):
    """The bench raises the error at the first check of 1 request whose first context has the length where."""
    verify = bench.verify

    def changed(requests):
        if (len(requests[0][0]), len(requests[0][1].token_ids)) == where:
            raise error
        return verify(requests)
    bench.verify = changed
    return bench


@pytest.mark.parametrize("error", [Killed(), RuntimeError("no room")])
def test_check_names_the_context_that_did_not_end(tmp_path, monkeypatch, error):
    def check(module, where, contexts, code, expected):
        bench = stop_in(FakeBench(Clock()), where, error)
        try:
            found, out, _ = run_main(module, tmp_path, monkeypatch, bench, contexts)
            assert found == code
        except Killed:
            out = max(tmp_path.iterdir(), key=lambda p: int(p.name[3:]))
        lines = lines_of(out)
        assert [line for line in lines if not line.startswith("NOTE the error: RuntimeError: no room")] == expected
        assert (len(lines) == len(expected)) == isinstance(error, Killed)
    more = (300 - 135, 16)  # in the checks with 16 drafts
    check(st, (2000 - 135, 8), "300,2000", 3, ["PROBLEM", "stopped at context 2000"])
    check(st, (300 - 135, 8), "300,2000", 3, ["PROBLEM", "stopped at context 300"])
    check(st, more, "300", 0, ["OK", "NOTE the checks with 16 drafted tokens did not end"])
    wrong = mutant("step_timing", ("self.write_check(contexts[:place], context)", "self.write_check(contexts[:place], contexts[0])"))
    rejects(check, wrong, (2000 - 135, 8), "300,2000", 3, ["PROBLEM", "stopped at context 2000"])


def test_a_problem_of_an_ended_context_stays(tmp_path, monkeypatch):
    bench = stop_in(FakeBench(Clock(), share=0.7), (2000 - 135, 8), RuntimeError("no room"))
    _, out, _ = run_main(st, tmp_path, monkeypatch, bench, "300,2000")
    assert lines_of(out) == ["PROBLEM", "the checks at context 300 accepted less than 75% of the drafted tokens",
                             "stopped at context 2000", "NOTE the error: RuntimeError: no room"]


@pytest.mark.parametrize("words", [["--target", "7b", "--contexts", "500"], ["--target", "7b", "--contexts", "300,300"],
                                   ["--target", "70b", "--contexts", "300"], ["--target", "7b", "--contexts", ""]])
def test_wrong_words(words, tmp_path):
    with pytest.raises(SystemExit) as stop:
        st.main([*words, "--out-dir", str(tmp_path)])
    assert stop.value.code == 2


# ---- the engine arguments, with stand-in modules for torch, transformers and vllm ----

AT_212FBFC = dict(model="M", tensor_parallel_size=1, gpu_memory_utilization=0.7, max_model_len=8192, max_logprobs=2, dtype="auto",
                  enforce_eager=False, generation_config="vllm", enable_prefix_caching=True, hf_token=None)


@pytest.fixture
def libraries(monkeypatch):
    """Stand-ins with the names that the kit and target_client.py import. Yields the calls of LLM."""
    calls = []

    class LLM:
        def __init__(self, **words):
            calls.append(words)
            self.llm_engine = SimpleNamespace(
                vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=256, max_num_batched_tokens=8192),
                                            cache_config=SimpleNamespace(num_gpu_blocks=10, block_size=16)),
                processor=SimpleNamespace(generation_config_fields={}),
                engine_core=SimpleNamespace(engine_core=SimpleNamespace(scheduler=SimpleNamespace(running=[], waiting=[]))))

        def get_tokenizer(self):
            return Tokenizer()

    class Tokenizer:
        eos_token_id, bos_token_id, pad_token_id, unk_token_id = 256, None, None, None

        def __len__(self):
            return 300

        def get_added_vocab(self):
            return {}

        @classmethod
        def from_pretrained(cls, name, token=None):
            return cls()

    class KVCacheManager:
        def get_computed_blocks(self, request):
            return "plain"

    class LogprobsProcessor:
        def _update_prompt_logprobs(self, tensors):
            return "plain"

    names = {
        "torch": {"Tensor": object}, "vllm": {"LLM": LLM, "SamplingParams": lambda **kw: SimpleNamespace(**kw)},
        "vllm.inputs": {"TokensPrompt": dict}, "vllm.sampling_params": {"RequestOutputKind": SimpleNamespace(DELTA="delta")},
        "vllm.v1": {}, "vllm.v1.core": {}, "vllm.v1.engine": {},
        "vllm.v1.core.kv_cache_manager": {"KVCacheManager": KVCacheManager}, "vllm.v1.engine.logprobs": {"LogprobsProcessor": LogprobsProcessor},
        "transformers": {"AutoTokenizer": Tokenizer, "AutoConfig": SimpleNamespace(from_pretrained=lambda name, token=None: SimpleNamespace(vocab_size=300))},
        "transformers.models": {}, "transformers.models.auto": {},
        "transformers.models.auto.configuration_auto": {"CONFIG_MAPPING": SimpleNamespace(register=lambda *a, **k: None)},
    }
    for name, content in names.items():
        module = types.ModuleType(name)
        module.__path__ = []
        module.__dict__.update(content)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["vllm.v1.core"].kv_cache_manager = sys.modules["vllm.v1.core.kv_cache_manager"]
    sys.modules["vllm.v1.engine"].logprobs = sys.modules["vllm.v1.engine.logprobs"]
    monkeypatch.delitem(sys.modules, "edge_specsim.target_client", raising=False)
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("PYTHONPATH", "")
    yield calls
    sys.modules.pop("edge_specsim.target_client", None)
    if "edge_specsim" in sys.modules:
        vars(sys.modules["edge_specsim"]).pop("target_client", None)


def verifier_calls(calls, change=None):
    """Arguments of LLM for a verifier without and with two dies. change: a wrong variant of target_client.py."""
    import importlib
    calls.clear()
    module = importlib.import_module("edge_specsim.target_client")
    if change:
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert source.count(change[0]) == 1
        exec(compile(source.replace(*change), module.__file__, "exec"), module.__dict__)
    words = dict(model_name="M", gpu_memory_utilization=0.7, max_model_len=8192, verify_mode="v1_native", native_tail=9)
    module.VLLMCandidateVerifier(**words)
    module.VLLMCandidateVerifier(**words, tensor_parallel_size=2)
    return calls


def test_the_call_names_every_recorded_argument():
    def check(source):
        tree = ast.parse(source)
        call, = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "VLLMCandidateVerifier"]
        recorded, = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                     and getattr(n.targets[0], "attr", "") == "arguments" and getattr(n.value.func, "id", "") == "dict"]
        assert not call.args and all(k.arg is not None for k in call.keywords)
        assert [(k.arg, k.value.slice.value) for k in call.keywords] == [(k.arg, k.arg) for k in recorded.keywords]
    source = Path(st.__file__).read_text(encoding="utf-8")
    check(source)
    line = '            native_tail=words["native_tail"],\n'
    assert source.count(line) == 1
    with pytest.raises(AssertionError):
        check(source.replace(line, ""))


def test_two_dies_and_old_behaviour(libraries):
    def check(change=None):
        first, second = verifier_calls(libraries, change)
        assert first == AT_212FBFC
        assert second == {**AT_212FBFC, "tensor_parallel_size": 2}
    check()
    rejects(check, ("                tensor_parallel_size=tensor_parallel_size,", "                tensor_parallel_size=1,"))
    rejects(check, ("tensor_parallel_size: int = 1,", "tensor_parallel_size: int = 2,"))


def test_bench_on_two_dies_and_its_tail(libraries, monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "find_weights", lambda models, cache: (models[1], tmp_path))
    bench = st.Bench("32b")
    assert libraries[-1] == {**AT_212FBFC, "model": sc.TARGETS["32b"].models[1], "tensor_parallel_size": 2, "gpu_memory_utilization": 0.80}
    assert (bench.native_tail, bench.folder, bench.engine.kv_tokens) == (9, tmp_path, 160)
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.engine.logprobs import LogprobsProcessor
    # a request of 100 tokens whose first 96 are in the cache, in blocks of 16
    request = SimpleNamespace(sampling_params=SimpleNamespace(prompt_logprobs=None), num_tokens=100)
    assert KVCacheManager().get_computed_blocks(request) == "plain"  # an ordinary request passes unchanged
    monkeypatch.setattr(bench, "_replaced", ((KVCacheManager, "get_computed_blocks", lambda self, r: (Blocks([[1] * 6]), 96)),
                                             (LogprobsProcessor, "_update_prompt_logprobs", bench._replaced[1][2])))
    request.sampling_params.prompt_logprobs = 2
    manager = KVCacheManager()
    manager.block_size = 16
    bench.set_tail(9)
    assert manager.get_computed_blocks(request)[1] == 80     # at least 9 tokens again: 91 is cut to 80
    request.num_tokens = 105
    assert manager.get_computed_blocks(request)[1] == 96
    bench.set_tail(17)
    assert manager.get_computed_blocks(request)[1] == 80     # at least 17 tokens again: 88 is cut to 80
    assert bench.verifier.native_tail == bench.native_tail == 17


def test_another_tail_reaches_both_functions_of_the_engine(libraries, monkeypatch, tmp_path):
    """Objects made before the change, as in an engine that is already built, must work with the new tail."""
    monkeypatch.setattr(sc, "find_weights", lambda models, cache: (models[0], tmp_path))
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.engine.logprobs import LogprobsProcessor

    class Row(list):
        shape = property(lambda self: (len(self),))

        def __getitem__(self, key):
            return Row(super().__getitem__(key)) if isinstance(key, slice) else super().__getitem__(key)

    class Tensors(tuple):
        def __new__(cls, *parts):
            return super().__new__(cls, parts)

    def cached(self, request):
        return Blocks([[1] * 19]), 304

    def positions(self, tensors):
        self.prompt_logprobs.extend(tensors[0])

    def check(module):
        monkeypatch.setattr(KVCacheManager, "get_computed_blocks", cached)
        monkeypatch.setattr(LogprobsProcessor, "_update_prompt_logprobs", positions)
        bench = module.Bench("7b")
        manager, processor = KVCacheManager(), LogprobsProcessor()
        manager.block_size = 16
        for tail, computed_before, empty in ((9, 304, 23), (17, 288, 15)):  # 316 tokens: 307 and 299 are cut to blocks of 16
            if tail == 17:
                try:
                    bench.set_tail(17)
                except RuntimeError as error:  # the patch refuses a second tail while the first one is in place
                    raise AssertionError(str(error)) from error
            assert bench.native_tail == tail
            request = SimpleNamespace(sampling_params=SimpleNamespace(prompt_logprobs=2), num_tokens=316)
            assert manager.get_computed_blocks(request)[1] == computed_before
            processor.prompt_logprobs = []
            processor._update_prompt_logprobs(Tensors(*[Row(range(32))] * 3))
            assert processor.prompt_logprobs == [None] * empty + list(range(empty, 32))

    check(st)
    restore = "            setattr(owner, name, function)\n"
    apply = "        target_client._patch_vllm_v1_for_native_verify(tail)\n"
    rejects(check, mutant("step_timing", (restore, "            pass\n")))
    rejects(check, mutant("step_timing", (apply, "")))
    rejects(check, mutant("step_timing", (restore, "            pass\n"), (apply, "")))


class Blocks:
    def __init__(self, blocks):
        self.blocks = blocks


def test_weights_missing_is_an_engine_that_does_not_load(libraries, monkeypatch):
    monkeypatch.setattr(sc, "find_weights", lambda models, cache: ["there is no such folder"])
    with pytest.raises(RuntimeError, match="no such folder"):
        st.Bench("32b")
    assert not libraries


def test_engine_of_the_ordinary_runs(libraries):
    engine = od.VllmEngine.load(od.read_config())
    assert libraries == [{**{k: v for k, v in AT_212FBFC.items() if k != "max_logprobs"}, "model": "Qwen/Qwen2.5-7B-Instruct",
                          "max_model_len": 4096}]
    assert "hf_token" not in engine.arguments


def write_fake_run(out: Path, target: str, contexts: str) -> int:
    clock = Clock()
    bench = FakeBench(clock, step_ms=28.0, prompt_ms=3.0, in_step=lambda e: clock.move(0.1 * len(e.running)),
                      answer=lambda prompt, position: END_TOKEN if position == 200 + sum(prompt[-8:]) % 150 else 97 + position % 26)
    out.mkdir(parents=True, exist_ok=True)
    return st.main(["--target", target, "--contexts", contexts, "--out-dir", str(out)], load=lambda name: bench, timer=clock)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--write":
        raise SystemExit("usage: test_s18_timing.py --write DIR TARGET CONTEXTS")
    sys.exit(write_fake_run(Path(sys.argv[2]), sys.argv[3], sys.argv[4]))
