"""check_timing.py with the stand-in model. Its clock: a forward pass takes 23 ms and 0.115 ms for each position, the
output layer 0.9 ms for each call."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import statistics
import sys
import time
import types

import pytest

from s19_tools import altered, answers, open_answer, rejects, stand_in, untouched_vllm
import check_timing as ch
import correct_tokens as ct
import s19_common as s19
import step_timing as st

OPEN = dict(SIZES={300: (1, 4)}, DRAFTS={300: (0, 4, 8, 12)}, EQUAL_STEP_SIZES={300: (36,)}, STEP_SIZES=(8,), PART_OF=12, PART_SIZES=(4,),
            READ_ANSWERS=4)
TODAY = dict(TODAY_SIZES={300: (1, 4)}, TODAY_DRAFTS={300: (0, 8)}, SPLIT_SIZES=(4,), STEP_SIZES=(8,), READ_ANSWERS=4)


def rows_of(path) -> list[dict]:
    with gzip.open(path, "rt") as handle:
        return list(csv.DictReader(handle))


def run(tmp_path, monkeypatch, check="open", module=ch, name="run", short_trial=True, constants=None, contexts="300"):
    """One dry run with few sizes. Returns exit code, rows and check.txt."""
    untouched_vllm()
    folder = tmp_path / name
    folder.mkdir()
    monkeypatch.setitem(sys.modules, "check_timing", module)
    monkeypatch.setitem(sys.modules["s18_common"].__dict__, "TARGETS", dict(s19.sc.TARGETS))
    for key, value in (constants or (OPEN if check == "open" else TODAY)).items():
        monkeypatch.setattr(module, key, value)
    monkeypatch.setattr(module, "PROMPTS", {"7b": 32})
    if short_trial:
        monkeypatch.setattr(ct, "LIMIT", 128)
    code = module.main(["--target", "7b", "--check", check, "--contexts", contexts, "--out-dir", str(folder), "--dry-run"])
    return code, rows_of(folder / "timing.csv.gz"), (folder / "check.txt").read_text().splitlines()


def cost(positions: int, layers: int = 1) -> float:
    return 23 + 0.115 * positions + 0.9 * layers


def times(rows, kind, size, drafts) -> list[float]:
    return [float(row["ms"]) for row in rows if (row["kind"], int(row["size"]), int(row["drafts"])) == (kind, size, drafts)]


# ---- the open check ----

def check_open(module, tmp_path, monkeypatch, name="run"):
    code, rows, lines = run(tmp_path, monkeypatch, module=module, name=name)
    assert (code, lines[0]) == (0, "DRY RUN OK"), lines[:4]
    for size, drafts in itertools.product((1, 4), (0, 4, 8, 12)):
        for kind in ("open", "equal"):  # both compute size x (drafts + 1) positions
            assert times(rows, kind, size, drafts) == pytest.approx([cost(size * (drafts + 1))] * 30), (kind, size, drafts)
        accepted = {int(row["accepted"]) for row in rows if (row["kind"], row["size"], row["drafts"]) == ("open", str(size), str(drafts))}
        assert accepted == {size * min(drafts, 8)}
    assert times(rows, "open_part", 4, 8) == pytest.approx([cost(36)] * 30)  # the eight answers that wait cost nothing here
    read, without = times(rows, "read", 4, 8), times(rows, "read_without", 4, 8)
    assert read == pytest.approx([cost(36 + 114)] * 30) and without == pytest.approx([cost(36)] * 30)
    assert times(rows, "step", 8, 0) == pytest.approx([cost(8)] * 96) and times(rows, "equal_step", 36, 0) == pytest.approx([cost(36)] * 96)
    assert {row["repeat"] for row in rows if row["kind"] == "open"} == {str(k) for k in range(2, 32)}


def test_open_check_and_equal_step_have_the_same_positions(tmp_path, monkeypatch):
    check_open(ch, tmp_path, monkeypatch)


@pytest.mark.parametrize("change", [
    ("known = {name: texts[name][place - 1:place + drafts] for name in names}", "known = {name: texts[name][place:place + drafts] or [5] for name in names}"),
    ("return [token if k < RIGHT else", "return [token if k < 99 else"),
    ("                if call > 1:\n                    rows += [self._row(context, kind", "                if call:\n                    rows += [self._row(context, kind"),
    ("        if behind:\n            answers.step({name: [] for name in behind})\n", ""),
], ids=["one token less given", "all drafts right", "first call kept", "the places before a check not computed"])
def test_other_measurements_are_seen(tmp_path, monkeypatch, change):
    rejects(check_open, altered(ch, change), tmp_path, monkeypatch)


def test_the_order_of_the_pair_changes_from_call_to_call_and_a_timed_step_has_no_waiting_work(tmp_path, monkeypatch):
    seen = []
    original = ch.CheckTimings._timed

    def timed(self, work):
        before = list(self.bench.answers.scheduler.waiting)
        result = original(self, work)
        seen.append((len(before), self.bench.answers.scheduler.num_waiting if hasattr(self.bench.answers.scheduler, "num_waiting") else 0))
        return result
    monkeypatch.setattr(ch.CheckTimings, "_timed", timed)
    code, rows, _ = run(tmp_path, monkeypatch)
    pair = [row["kind"] for row in rows if (row["size"], row["drafts"]) == ("4", "8") and row["kind"] in ("open", "equal")]
    assert code == 0 and set(seen) == {(0, 0)} and pair[:2] == ["open", "equal"]


# ---- more rounds ----

def test_interval_of_the_median():
    """30 values: ranks 10 and 21, since 9 or fewer of 30 lie below the median with probability 0.0214, 10 or fewer with 0.0494."""
    values = [float(k) for k in range(30, 0, -1)]
    assert ch.interval_of_the_median(values) == (10.0, 21.0)
    assert ch.interval_of_the_median([3.0, 1.0, 2.0]) == (1.0, 3.0)
    with pytest.raises(AssertionError):
        other = altered(ch, ("while tail + chance <= 0.025:", "while tail + chance <= 0.05:"))
        assert other.interval_of_the_median(values) == (10.0, 21.0)


def scripted(module, spread):
    """open_pairs with made-up times: a pair of a draft length has ratios 1 -/+ spread[drafts]."""
    timings = module.CheckTimings.__new__(module.CheckTimings)
    timings.rows, timings.notes, timings.write, asked = [], [], lambda: None, []

    def texts(size, context):
        asked.append(size)
        return object()

    def checks(context, size, drafts, text, round_):
        rows = []
        for call in range(2, 32):
            ratio = 1 + spread[drafts] * (call - 16.5) / 14.5
            rows += [timings._row(context, kind, size, drafts, round_, call, 40 * r, 0) for kind, r in (("open", ratio), ("equal", 1.0))]
        return rows
    timings._texts, timings.open_checks = texts, checks
    timings.open_pairs(300, 16)
    timings.further_rounds([300])
    return {g: sorted({row[4] for row in timings.rows if row[3] == g}) for g in module.DRAFTS[300]}, len(asked)


def test_sixty_more_calls_where_the_ratio_is_not_sharp():
    # ranks 10 and 21 are 11 of 29 equal steps apart: 2 x 0.02 x 11 / 29 = 0.015 and 2 x 0.03 x 11 / 29 = 0.023
    spread = {0: 0.0, 4: 0.02, 8: 0.03, 12: 0.0, 16: 0.02}
    assert scripted(ch, spread) == ({0: [0], 4: [0], 8: [0, 1, 2], 12: [0], 16: [0]}, 3)
    with pytest.raises(AssertionError):
        assert scripted(altered(ch, ("return high - low > WIDE", "return False")), spread)[0][8] == [0, 1, 2]


def test_the_further_rounds_come_last(tmp_path, monkeypatch):
    monkeypatch.setattr(ch.CheckTimings, "_ratio_is_wide", lambda self, context, size, drafts: drafts == 8)
    code, rows, _ = run(tmp_path, monkeypatch)
    order = [key for key, _ in itertools.groupby((row["kind"].removeprefix("open_").replace("equal", "open"), row["round"] != "0") for row in rows)]
    assert code == 0
    assert order[-1] == ("open", True) and [more for _, more in order].count(True) == 1
    assert len(times(rows, "open", 4, 8)) == 90 and len(times(rows, "open", 4, 4)) == 30


def test_the_further_rounds_come_after_all_contexts_and_the_agreement(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(ch.CheckTimings, "ordinary", lambda self, *_: [])
    monkeypatch.setattr(ch.CheckTimings, "_open_context", lambda self, context: seen.append(context))
    monkeypatch.setattr(ch.CheckTimings, "agreement", lambda self, context: seen.append("agreement"))
    monkeypatch.setattr(ch.CheckTimings, "further_rounds", lambda self, contexts: seen.append((contexts, self.stopped)))
    both = {name: {300: OPEN[name][300], 2000: OPEN[name][300]} for name in ("SIZES", "DRAFTS", "EQUAL_STEP_SIZES")}
    run(tmp_path, monkeypatch, contexts="300,2000", constants={**OPEN, **both})
    assert seen == [300, 2000, "agreement", ([300, 2000], "stopped in the further rounds of open and equal")]


def check_time_limit(module, tmp_path, monkeypatch, name="run"):
    """All ratios are wide, and the process has run for more than 38 minutes. Everything else is there, so the run is good."""
    monkeypatch.setattr(module.CheckTimings, "_ratio_is_wide", lambda self, context, size, drafts: True)
    monkeypatch.setattr(s19, "STARTED", time.monotonic() - 2281)
    code, rows, lines = run(tmp_path, monkeypatch, module=module, name=name)
    assert (code, lines[0]) == (0, "DRY RUN OK"), lines[:3]
    assert ("NOTE no further round of open and equal from round 1 of size 1 at context 300 on: the time limit is near") in lines
    assert {row["round"] for row in rows if row["kind"] == "open"} == {"0"} and len(times(rows, "open_part", 4, 8)) == 30


def test_no_further_round_begins_near_the_time_limit(tmp_path, monkeypatch):
    check_time_limit(ch, tmp_path, monkeypatch)
    rejects(check_time_limit, altered(ch, ("if s19.time_is_short():", "if False:")), tmp_path, monkeypatch, "second")


def check_clock(module):
    """The start is a time of this clock: not in the future, and less than an hour ago."""
    assert 0 <= time.monotonic() - module.STARTED < 3600


def test_the_clock_of_the_time_limit_runs():
    check_clock(s19)
    for never in ('float("inf")', 'float("-inf")', "time.time()"):
        rejects(check_clock, altered(s19, ("STARTED = time.monotonic()", f"STARTED = {never}")))


def test_the_time_counts_from_the_start_of_the_process(monkeypatch):
    now = s19.STARTED
    monkeypatch.setattr(s19.time, "monotonic", lambda: now + 2280)
    assert not s19.time_is_short()
    monkeypatch.setattr(s19.time, "monotonic", lambda: now + 2280.5)
    assert s19.time_is_short()
    source = (s19.KIT_DIR / "s19_common.py").read_text()
    assert source.index("STARTED = time.monotonic()") < source.index("import s18_common")


def check_broken_round(module, tmp_path, monkeypatch, name="run"):
    """In a further round the engine serves no answer. This is no question of time or text, so the run is a PROBLEM."""
    original = module.CheckTimings._checked

    def broken(self, texts, place, names, drafts):
        if self.stopped and "further rounds" in self.stopped:
            raise RuntimeError("0 of 1 answers were served in a timed step")
        return original(self, texts, place, names, drafts)
    monkeypatch.setattr(module.CheckTimings, "_ratio_is_wide", lambda self, context, size, drafts: True)
    monkeypatch.setattr(module.CheckTimings, "_checked", broken)
    code, _, lines = run(tmp_path, monkeypatch, module=module, name=name)
    assert (code, lines[:2]) == (3, ["DRY RUN PROBLEM", "stopped in the further rounds of open and equal"]), (code, lines[:2])
    assert lines[-1] == "NOTE the error: RuntimeError: 0 of 1 answers were served in a timed step"


def test_an_engine_that_breaks_in_a_further_round_is_a_problem(tmp_path, monkeypatch):
    check_broken_round(ch, tmp_path, monkeypatch)
    silent = altered(ch, ("            self.further_rounds(contexts)\n",
                          "            try:\n                self.further_rounds(contexts)\n            except Exception:\n                pass\n"))
    rejects(check_broken_round, silent, tmp_path, monkeypatch, "second")


# ---- the articles ----

def check_second_reading(cut):
    """Pieces from articles that are read twice, given to an engine with prefix cache: it finds nothing of an earlier piece."""
    found = answers()
    tokenizer = found.llm.get_tokenizer()
    texts = list(itertools.islice(stand_in.articles(), 6))
    # the articles are as long as a whole number of pieces, so without a check of the beginnings all pieces would come again
    once = 25
    while sum(len(tokenizer.encode(text + "\n\n", add_special_tokens=False)) for text in texts) > once * 165:
        texts[-1] = texts[-1].rsplit(" ", 1)[0]
    pieces = cut.Pieces(iter(texts * 2), tokenizer)
    served = []
    for number in range(2 * once - 1):  # the second time one token is left out for each piece
        served.append(pieces.take(165))
        found.ask(number, served[-1], 20, ignore_eos=True)
        found.step({})
        assert found._request(number).num_cached_tokens == 0, f"piece {number} was found in the cache"
        found.close(number)
    assert len({tuple(piece[:16]) for piece in served}) == len(served)
    # it is the same text the second time, cut one token later
    assert served[once] == served[0][1:] + served[1][:1]


def test_no_piece_of_the_second_reading_is_in_the_prefix_cache():
    check_second_reading(st)
    rejects(check_second_reading, altered(st, ("if start not in self.starts:", "if True:")))


# ---- today's check ----

def check_today(module, tmp_path, monkeypatch, name="run"):
    code, rows, lines = run(tmp_path, monkeypatch, "today", module, name)
    assert (code, lines[0]) == (0, "DRY RUN OK"), lines[:4]
    assert "NOTE the tokens of the today check: CORRECT" in lines and "NOTE the tokens of the a check: CORRECT" in lines
    today, batched = times(rows, "today", 4, 8), times(rows, "a", 4, 8)
    # the same positions; today's check calls the output layer once for each request more, and once for the new tokens
    assert [a - b for a, b in zip(today, batched)] == pytest.approx([3 * 0.9] * 30)
    split = [row for row in rows if row["kind"] == "split"]
    assert len(split) == 30 and {round(float(row["loop_ms"]), 6) for row in split} == {round(4 * 0.9, 6)}
    assert all(float(row["ms"]) == pytest.approx(float(row["forward_ms"]) + float(row["loop_ms"]) + 0.9) for row in split)
    read, without = (statistics.median(times(rows, kind, 4, 8)) for kind in ("read", "read_without"))
    assert read - without == pytest.approx(0.115 * 114 + 0.9)  # one more request with an output layer of its own
    read, without = (statistics.median(times(rows, kind, 4, 8)) for kind in ("a_read", "a_read_without"))
    assert read - without == pytest.approx(0.115 * 114)        # one output layer for all requests


def test_todays_check_and_the_batched_scores(tmp_path, monkeypatch):
    check_today(ch, tmp_path, monkeypatch)
    rejects(check_today, altered(ch, ('        if kind == "a":\n            self.bench.scores.on()', '        if kind == "a":\n            pass')),
                    tmp_path, monkeypatch, "second")


def spoilt_inputs(monkeypatch, module, of):
    """The recorder of the worker shows one wrong token, in the calls of one check only."""
    original = module.CheckTimings._read_inputs

    def read(self):
        found = original(self)
        batched = "_get_prompt_logprobs_dict" in self.bench.scores.runner.__dict__
        if batched == (of == "a"):
            found[0][1][-1] += 1
        return found
    monkeypatch.setattr(module.CheckTimings, "_read_inputs", read)


def check_only_a(module, tmp_path, monkeypatch, name="run"):
    spoilt_inputs(monkeypatch, module, "a")
    code, rows, lines = run(tmp_path, monkeypatch, "today", module, name)
    assert (code, lines[0]) == (3, "DRY RUN PROBLEM CHECK a"), lines[:4]
    assert "the a check is not timed, since the worker read wrong tokens" in lines
    assert not times(rows, "a", 4, 8) and len(times(rows, "today", 4, 8)) == 30
    assert {row["kind"] for row in rows} == {"step", "today", "split", "read", "read_without"}


def test_a_wrong_input_in_the_batched_scores_stops_only_this_check(tmp_path, monkeypatch):
    check_only_a(ch, tmp_path, monkeypatch)


def test_timing_a_check_with_a_wrong_input_is_seen(tmp_path, monkeypatch):
    rejects(check_only_a, altered(ch, ("if wrong}\n", "if False}\n")), tmp_path, monkeypatch)


def test_a_wrong_input_in_todays_check(tmp_path, monkeypatch):
    spoilt_inputs(monkeypatch, ch, "today")
    code, rows, lines = run(tmp_path, monkeypatch, "today")
    assert (code, lines[0]) == (3, "DRY RUN PROBLEM CHECK today")
    assert {row["kind"] for row in rows} == {"step", "a", "a_read", "a_read_without"}


def test_a_wrong_input_of_the_open_check(tmp_path, monkeypatch):
    broken = altered(open_answer, ("        place_drafts(self.runner, output, absent)\n", ""))
    monkeypatch.setitem(sys.modules, "open_answer", broken)
    code, rows, lines = run(tmp_path, monkeypatch)
    assert (code, lines[0]) == (3, "DRY RUN PROBLEM CHECK open")
    assert {row["kind"] for row in rows} == {"step", "equal_step"}


# ---- check.txt, files, errors ----

def check_no_paths(module, tmp_path, monkeypatch, name="run"):
    """The stand-in model is a folder with an absolute path. The engine of today's check calls the model model_name."""
    run(tmp_path, monkeypatch, "today", module, name)
    meta = json.loads((tmp_path / name / "meta.json").read_text())
    assert meta["engine_arguments"]["model_name"] == meta["model"] == meta["model_folder"]
    assert not [value for value in [*meta.values(), *meta["engine_arguments"].values()] if isinstance(value, str) and value.startswith("/")]


def test_no_path_of_a_model_in_the_meta_file_of_todays_check(tmp_path, monkeypatch):
    check_no_paths(ch, tmp_path, monkeypatch)
    rejects(check_no_paths, altered(ch, ("s19.without_paths(engine.arguments)", "engine.arguments")), tmp_path, monkeypatch, "second")


def test_files_and_meta(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch)
    folder = tmp_path / "run"
    assert set(s19.FILES[s19.CHECK_SCRIPT]) == {path.name for path in folder.iterdir()}
    meta = json.loads((folder / "meta.json").read_text())
    assert "/" not in meta["model"] and "/" not in meta["model_folder"] and meta["engine_arguments"]["model"] == meta["model"]
    assert meta["dry_run"] is True and meta["prompt_set"] == "test split, seed 5200" and len(meta["commit"]) == 40
    assert meta["engine_arguments"]["worker_cls"] == "vllm.v1.worker.gpu_worker.Worker" and meta["max_num_batched_tokens"] == 8192
    assert meta["engine_arguments"]["speculative_config"] == {"method": "ngram", "num_speculative_tokens": 16, "prompt_lookup_max": 1,
                                                              "prompt_lookup_min": 1}
    lines = (folder / "check.txt").read_text().splitlines()
    assert f"NOTE context 300, open, 4 requests, 8 drafts: 36 positions, median {cost(36):.2f} ms, mean {cost(36):.2f} ms, equal step {cost(36):.2f} ms" in lines


def test_a_run_that_is_killed_or_breaks_is_a_problem(tmp_path, monkeypatch):
    def broken(self, context):
        assert (self.folder / "check.txt").read_text().startswith("DRY RUN PROBLEM\nstopped at context 300\n")
        raise RuntimeError("no memory")
    monkeypatch.setattr(ch.CheckTimings, "open_part", broken)
    code, rows, lines = run(tmp_path, monkeypatch)
    assert code == 3 and lines[:2] == ["DRY RUN PROBLEM", "stopped at context 300"] and lines[-1] == "NOTE the error: RuntimeError: no memory"
    assert times(rows, "open", 4, 8)  # what was measured before is there


def check_stop_in_the_trial(module, tmp_path, monkeypatch, name="run"):
    """The reason stands before the rows that are missing because of it."""
    def stopped(self, prompts):
        raise RuntimeError("stopped here")
    monkeypatch.setattr(module.CheckTimings, "tokens", stopped)
    code, _, lines = run(tmp_path, monkeypatch, module=module, name=name)
    assert code == 3 and lines[1] == "the trial of the tokens did not end", lines[1]
    assert lines[2] == "step 8 with 0 drafts at context 300 has 0 rows, 96 expected"


def test_a_stop_stands_before_the_rows_that_are_missing(tmp_path, monkeypatch):
    check_stop_in_the_trial(ch, tmp_path, monkeypatch)
    rejects(check_stop_in_the_trial, altered(ch, ("self.state + ([stopped] if stopped else []) + self.missing(ended)",
                                                  "self.state + self.missing(ended) + ([stopped] if stopped else [])")), tmp_path, monkeypatch, "second")


def test_a_preemption_or_a_collection_in_a_timed_part_is_a_problem(tmp_path, monkeypatch):
    original = ch.CheckTimings._checked

    def preempted(self, texts, place, names, drafts):
        self.bench.answers.scheduler.preempted += 1
        return original(self, texts, place, names, drafts)
    with monkeypatch.context() as patch:
        patch.setattr(ch.CheckTimings, "_checked", preempted)
        code, _, lines = run(tmp_path, patch)
        assert code == 3 and "taken out of the memory" in lines[-1]

    def collecting(self, texts, place, names, drafts):
        import gc
        result = original(self, texts, place, names, drafts)
        self.watch.billed = True
        gc.collect()
        self.watch.billed = False
        return result
    monkeypatch.setattr(ch.CheckTimings, "_checked", collecting)
    code, _, lines = run(tmp_path, monkeypatch, name="second")
    assert code == 3 and "garbage collections in a timed part" in lines[1]


def test_rows_that_are_missing_are_named(tmp_path, monkeypatch):
    monkeypatch.setattr(ch.CheckTimings, "open_part", lambda self, context: None)
    code, _, lines = run(tmp_path, monkeypatch)
    assert code == 3 and lines[1] == "open_part 4 with 8 drafts at context 300 has 0 rows, 30 expected"


def test_a_model_that_does_not_load(tmp_path, monkeypatch):
    def load(args):
        raise RuntimeError("no weights")
    monkeypatch.setattr(stand_in, "load_check", load)
    (tmp_path / "run").mkdir()
    assert ch.main(["--target", "14b", "--check", "open", "--contexts", "300", "--out-dir", str(tmp_path / "run"), "--dry-run"]) == 3
    assert (tmp_path / "run/check.txt").read_text() == "DRY RUN PROBLEM\ndid not load\nRuntimeError: no weights\n"


@pytest.mark.parametrize("words", [["--contexts", "400"], ["--contexts", "300,300"], ["--contexts", ""], ["--contexts", "300", "--check", "other"]])
def test_wrong_arguments(words, tmp_path):
    with pytest.raises(SystemExit) as caught:
        ch.main(["--target", "7b", "--check", "open", "--out-dir", str(tmp_path), *words])
    assert caught.value.code == 2


def test_sizes_of_the_rules():
    assert ch.SIZES == {300: (1, 4, 8, 11, 16, 28, 32, 48, 64, 128), 2000: (1, 4, 8, 16, 32, 64)}
    assert ch.DRAFTS == {300: (0, 4, 8, 12, 16), 2000: (8, 12)} and ch.MOST_ANSWERS_DRAFTS == (4, 8)
    assert ch.EQUAL_STEP_SIZES[300] == tuple(b * 9 for b in (4, 8, 11, 16, 28)) and ch.PART_SIZES == (8, 16, 32) and ch.PART_OF == 64
    assert ch.TODAY_SIZES == {300: (1, 4, 8, 11, 16, 32, 64), 2000: (1, 4, 8, 16, 32, 64)} and ch.TODAY_DRAFTS[300] == (0, 8, 16)
    assert ch.SPLIT_SIZES == (1, 8, 16, 32, 64) and ch.STEP_SIZES == (8, 16, 32, 64, 128) and ch.PROMPTS == {"7b": 64, "14b": 64, "32b": 32}
    assert s19.PROMPT_OF_A_QUESTION == {300: 114, 2000: 2000}
    assert [s19.memory_share(t, c) for t, c in (("7b", [300]), ("14b", [300]), ("14b", [2000]), ("32b", [300, 2000]))] == [0.70, 0.70, 0.90, 0.80]


def test_best_five_reads_the_scores_and_leaves_the_limit_of_the_engine():
    from s19_tools import engine, prompts
    llm = engine(None, max_logprobs=2)
    scores = ch.best_five(llm, prompts(1)[0])
    assert len(scores) == 5 and [round(a - b, 4) for a, b in itertools.pairwise(scores.values())] == [1.0] * 4  # logits 0, -1, -2, ...
    assert llm.llm_engine.processor.model_config.max_logprobs == 2


def test_the_worker_folder_is_known_to_other_processes(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    ch.prepare_paths()
    import os
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [str(s19.KIT_DIR), "/somewhere"]


def test_parts_of_a_prompt_that_was_read_in_two_steps_are_joined():
    timings = ch.CheckTimings.__new__(ch.CheckTimings)
    steps = [{"10": (0, [1, 2], True), "9": (4, [7], True)}, {"10": (2, [3], False)}]
    timings.bench = types.SimpleNamespace(recorder=types.SimpleNamespace(take=lambda: steps))
    assert timings._read_inputs() == [(4, [7]), (0, [1, 2, 3])]
    steps[1]["10"] = (3, [3], False)
    with pytest.raises(RuntimeError, match="do not follow"):
        timings._read_inputs()
