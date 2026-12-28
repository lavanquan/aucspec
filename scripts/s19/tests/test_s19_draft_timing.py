"""draft_timing.py: the numbers from the times, with values worked out by hand, and the measurements with the stand-in model."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import sys
import time
import types

import pytest

from s19_tools import altered, another, open_answer, rejects, stand_in, untouched_vllm
import batched_scores
import draft_timing as dt
import s19_common as s19

BLOCK_MEDIANS = [9.6, 9.8, 10.0, 10.0, 10.1, 10.2, 10.3, 10.4]


# ---- numbers ----

def check_numbers(module):
    # mean 10.05, sum of squares 0.48, so 2.3646 x sqrt(0.48 / 7) / sqrt(8) = 0.219
    assert module.half_width(BLOCK_MEDIANS) == pytest.approx(0.219, abs=5e-4)
    assert not module.more_blocks(BLOCK_MEDIANS)
    spread = [10.05 + 3 * (ms - 10.05) for ms in BLOCK_MEDIANS]  # 0.657
    assert module.more_blocks(spread) and not module.more_blocks(spread, sharp=False)
    assert module.more_blocks(BLOCK_MEDIANS[:7], sharp=False) and module.more_blocks(BLOCK_MEDIANS[:7])
    assert module.more_blocks([5.0, 15.0] * 11 + [5.0]) and not module.more_blocks([5.0, 15.0] * 12)  # 24 blocks at most


def test_half_width_and_number_of_blocks():
    check_numbers(dt)


@pytest.mark.parametrize("change", [("return T[len(medians) - 1] *", "return 1.96 *"), ("len(medians) < BLOCKS or", "len(medians) < 2 or"),
                                    ("half_width(medians) > HALF_WIDTH)", "half_width(medians) > 1)"), ("len(medians) < MOST_BLOCKS and", "")],
                         ids=["normal", "two blocks", "1 ms", "no end"])
def test_other_rules_for_the_blocks_are_seen(change):
    rejects(check_numbers, altered(dt, change))


STEP = {1: 9.0, 8: 9.5, 16: 10.0, 32: 11.0, 64: 13.0, 128: 17.0}


def check_draft_step(module):
    assert module.draft_step(STEP, {16: 10.4, 32: 11.3}) == STEP
    # 0.8 and 0.4 ms: mean 0.6 at the other sizes
    assert module.draft_step(STEP, {16: 10.8, 32: 11.4}) == pytest.approx({1: 9.6, 8: 10.1, 16: 10.8, 32: 11.4, 64: 13.6, 128: 17.6})
    assert module.draft_step(STEP, {16: 10.0, 32: 10.4})[64] == pytest.approx(12.7)  # it may be faster as well


def test_draft_step_beside_the_target():
    check_draft_step(dt)


@pytest.mark.parametrize("change", [("ms + shift)", "ms)"), ("return any(abs(", "return all(abs("), ("> DIFFERENT for", "> 9 for"),
                                    ("abs(beside[size] - step[size])", "(beside[size] - step[size])")],
                         ids=["the shift left out", "both must differ", "never", "only slower"])
def test_other_rules_for_the_draft_step_are_seen(change):
    rejects(check_draft_step, altered(dt, change))


def test_price_of_following():
    assert dt.price_of_following([95.0] * 30, 8, 10.0) == 15.0


# ---- which blocks are timed ----

def scripted(module, step, beside, notes=None):
    """steps() with made-up blocks: 96 equal steps with these medians, in this order."""
    timings = module.DraftTimings.__new__(module.DraftTimings)
    timings.rows, timings.notes, timings.write = [], [], lambda: None

    class Target:
        def __getattr__(self, name):
            return lambda *_: [[]]
    timings.target = Target()

    def block(context, kind, size, number, texts=None):
        assert (kind == "step_beside") == (texts is not None)
        found = {"step": step, "step_beside": beside}.get(kind, lambda size, number: 10.0)
        for k in range(96):
            timings._row(context, kind, size, 0, number, k + 1, found(size, number) + (k % 3 - 1) * 0.01)
    timings._block = block
    timings.steps(300)
    timings.further_blocks([300])
    if notes is not None:
        notes += timings.notes
    return {(kind, size): len(timings.medians(300, kind, size)) for kind, size in {(row[1], row[2]) for row in timings.rows}}


def check_blocks(module):
    calm, wild = (lambda size, number: 10.0 + 0.1 * (number % 2)), (lambda size, number: 10.0 + 3.0 * (number % 2))
    blocks = scripted(module, calm, calm)
    assert blocks == {**{("step", size): 8 for size in (1, 8, 16, 32, 64, 128)}, ("step_beside", 16): 8, ("step_beside", 32): 8,
                      **{("step_split", size): 2 for size in (8, 16, 32, 64)}}
    # sizes that need not be sharp keep their 8 blocks; beside has as many as step
    blocks = scripted(module, wild, calm)
    assert [blocks["step", size] for size in (1, 8, 16, 32, 64, 128)] == [8, 8, 24, 24, 24, 8]
    assert blocks["step_beside", 16] == blocks["step_beside", 32] == 24
    # the draft step comes from step_beside here, so this kind must be sharp
    blocks = scripted(module, calm, lambda size, number: 12.0 + 3.0 * (number % 2))
    assert (blocks["step", 16], blocks["step_beside", 16], blocks["step_beside", 32]) == (8, 24, 24)
    # it differs by less than 0.5 ms, so step counts and beside keeps its 8 blocks however wild it is
    assert scripted(module, calm, lambda size, number: 10.0 + 0.4 * (number % 2))["step_beside", 16] == 8


def test_number_of_blocks_of_each_kind():
    check_blocks(dt)


@pytest.mark.parametrize("change", [
    ("return [statistics.median(times) for times in blocks.values()]", "return [ms for times in blocks.values() for ms in times]"),
    ("if comes_from_beside(self.step_times(context, \"step\"), self.step_times(context, \"step_beside\")):", "if False:"),
    ("            for size in SHARP_SIZES:\n", "            for size in SIZES[context]:\n"),
    ("            for size in SHARP_SIZES:\n", "            for size in ():\n"),
    ("            if texts:\n                self._block(context, \"step_beside\"", "            if texts and kind != \"step\":\n                self._block(context, \"step_beside\"")],
                         ids=["steps instead of blocks", "beside not sharp", "all sizes sharp", "no size sharp", "beside has fewer than step"])
def test_other_numbers_of_blocks_are_seen(change):
    rejects(check_blocks, altered(dt, change))


def check_block_limit(module, monkeypatch):
    """The draft step is wild everywhere, and the process has run for more than 38 minutes: eight blocks of each, and notes."""
    monkeypatch.setattr(s19, "STARTED", time.monotonic() - 2281)
    notes = []
    blocks = scripted(module, lambda size, number: 10.0 + 3.0 * (number % 2), lambda size, number: 14.0 + 3.0 * (number % 2), notes)
    assert {count for (kind, _), count in blocks.items() if kind != "step_split"} == {8}
    assert notes == [f"no further block of {kind} with {size} answers at context 300: the time limit is near"
                     for kind, size in (("step", 16), ("step", 32), ("step", 64), ("step_beside", 16), ("step_beside", 32))]


def test_no_further_block_begins_near_the_time_limit(monkeypatch):
    check_block_limit(dt, monkeypatch)
    rejects(check_block_limit, altered(dt, ("if s19.time_is_short():", "if False:")), monkeypatch)


def test_the_further_blocks_come_after_all_contexts(tmp_path, monkeypatch):
    seen = []
    for name in ("same", "steps"):
        monkeypatch.setattr(dt.DraftTimings, name, lambda self, context, name=name: seen.append((name, context)))
    monkeypatch.setattr(dt.DraftTimings, "rounds", lambda self, context, *_: seen.append(("rounds", context)))
    monkeypatch.setattr(dt.DraftTimings, "numbers", lambda self, contexts: [])
    monkeypatch.setattr(dt.DraftTimings, "further_blocks", lambda self, contexts: seen.append((self.stopped, contexts)))
    timings = dt.DraftTimings.__new__(dt.DraftTimings)
    timings.__dict__.update(rows=[], same_rows=[], inputs={}, notes=[], state=[], folder=tmp_path, dry_run=True,
                            watch=types.SimpleNamespace(rows=[]))
    timings.run_all([300, 2000])
    assert [context for _, context in seen[:-1]] == sorted(context for _, context in seen[:-1])
    assert seen[-1] == ("stopped in the further blocks of step and step_beside", [300, 2000]) and timings.stopped is None


# ---- with the stand-in model ----

SMALL = dict(SIZES={300: (16, 32, 64)}, SPLIT_SIZES=(16,), ROUND_SIZES={300: (16,)}, SAME={300: ((16, 4), (16, 8))}, BLOCKS=8, STEPS=16)


def run(tmp_path, monkeypatch, module=dt, name="run"):
    """The draft model takes 10 ms, 0.01 ms for each position, and 0.9 ms in the output layer."""
    untouched_vllm()
    folder = tmp_path / name
    folder.mkdir()
    monkeypatch.setitem(sys.modules, "draft_timing", module)
    monkeypatch.setitem(sys.modules["s18_common"].__dict__, "TARGETS", dict(s19.sc.TARGETS))
    monkeypatch.setattr(stand_in.CLOCK, "draft_cost", lambda positions, requests: 10 + 0.01 * positions)
    for key, value in SMALL.items():
        monkeypatch.setattr(module, key, value)
    code = module.main(["--contexts", "300", "--out-dir", str(folder), "--dry-run"])
    with gzip.open(folder / "timing.csv.gz", "rt") as handle:
        rows = list(csv.DictReader(handle))
    return code, rows, (folder / "check.txt").read_text().splitlines()


def values(rows, kind, column="ms", size=16, drafts=None):
    return [float(row[column]) for row in rows if row["kind"] == kind and int(row["size"]) == size and drafts in (None, int(row["drafts"]))]


def check_run(module, tmp_path, monkeypatch, name="run"):
    code, rows, lines = run(tmp_path, monkeypatch, module, name)
    assert (code, lines[0]) == (0, "DRY RUN OK"), lines[:5]
    assert values(rows, "step") == pytest.approx([11.06] * 128)  # 10 + 0.16 + 0.9
    assert values(rows, "step_beside") == pytest.approx([11.06] * 128)
    assert values(rows, "step_split", "forward_ms") == pytest.approx([11.06] * 32)
    for drafts in (4, 8, 12):
        assert len(values(rows, "round", drafts=drafts)) == 30
        assert values(rows, "round", "rest_ms", drafts=drafts) == pytest.approx([(drafts - 1) * 11.06] * 30)
        # an answer whose drafts were all accepted reads the last of them too: 16 to 32 positions
        first = values(rows, "round", "first_ms", drafts=drafts)
        assert min(first) >= 11.06 - 1e-6 and max(first) <= 11.22 and len(set(map(lambda ms: round(ms, 4), first))) > 1
    assert (len(values(rows, "fresh")), len(values(rows, "fresh_without"))) == (8, 24)
    # seven steps with one answer more, and a first step with 114 positions more
    assert [a - 77.42 for a in values(rows, "fresh", "rest_ms")] == pytest.approx([0.07] * 8)
    assert all(11.06 + 1.14 - 1e-6 <= ms <= 11.22 + 1.14 for ms in values(rows, "fresh", "first_ms"))
    assert {int(row["repeat"]) for row in rows if row["kind"] == "fresh"} == {4, 8, 12, 16, 20, 24, 28, 32}


def test_a_run(tmp_path, monkeypatch):
    check_run(dt, tmp_path, monkeypatch)
    folder = tmp_path / "run"
    assert set(s19.FILES[s19.DRAFT_SCRIPT]) == {path.name for path in folder.iterdir()}
    meta = json.loads((folder / "meta.json").read_text())
    assert not [value for value in (meta["model"], meta["draft_model"], meta["draft_model_folder"], meta["draft_engine_arguments"]["model"])
                if "/" in value]
    assert meta["draft_engine_arguments"]["enable_prefix_caching"] is False and "speculative_config" not in meta["draft_engine_arguments"]
    assert (meta["gpu_memory_utilization"] if "gpu_memory_utilization" in meta else meta["engine_arguments"]["gpu_memory_utilization"],
            meta["draft_engine_arguments"]["gpu_memory_utilization"]) == (0.70, 0.20)
    with gzip.open(folder / "same.csv.gz", "rt") as handle:
        same = list(csv.DictReader(handle))
    assert len(same) == 16 * 30 * (4 + 8) and all(row["follow_token_id"] == row["new_token_id"] for row in same)


@pytest.mark.parametrize("change", [
    ("            if number > 1:\n                if not check:", "            if number:\n                if not check:"),
    ("            for _ in range(drafts - 1):", "            for _ in range(drafts):"),
    ("text += tokens[:random_.randint(0, drafts)] + [random_.choice(words)]", "text += tokens")],
                         ids=["first round kept", "one step more", "nothing refused"])
def test_other_rounds_are_seen(tmp_path, monkeypatch, change):
    rejects(check_run, altered(dt, change), tmp_path, monkeypatch)


def check_articles_that_end(tmp_path, monkeypatch, name="run"):
    """No draft step becomes sharp, and the articles end in the further blocks. Returns how often they were read."""
    readings = []

    def few_articles():
        readings.append(0)
        for text in itertools.islice(stand_in.articles(), 1000):  # 0.7 of the 1.0 million tokens
            readings[-1] += 1
            yield text
    monkeypatch.delattr(stand_in.Parts, "articles", raising=False)       # that one has no end
    monkeypatch.setattr(dt.st, "article_texts", few_articles)
    monkeypatch.setattr(dt, "half_width", lambda medians: 9.9)
    code, rows, lines = run(tmp_path, monkeypatch, name=name)
    print(f"articles read: {readings}; blocks of step: {blocks_of(rows, 'step')}")
    assert (code, lines[0]) == (0, "DRY RUN OK"), (code, lines[:2], lines[-1])
    assert blocks_of(rows, "step") == {16: 24, 32: 24, 64: 24} and blocks_of(rows, "step_beside") == {16: 24, 32: 24}
    assert len(readings) == 2 and readings[0] == 1000 and readings[1] > 0
    assert all("NOT SHARP" in line for line in lines if "draft step" in line)


def blocks_of(rows, kind):
    return {size: len({row["block"] for row in rows if (row["kind"], row["size"]) == (kind, str(size))}) for size in (16, 32, 64)
            if any((row["kind"], row["size"]) == (kind, str(size)) for row in rows)}


def test_a_line_whose_articles_end_early_has_all_its_blocks(tmp_path, monkeypatch):
    check_articles_that_end(tmp_path, monkeypatch)
    monkeypatch.delattr(dt.ch.OpenBench, "articles")                     # every article once, as in the s18 kit
    rejects(check_articles_that_end, tmp_path, monkeypatch, "second")
    with gzip.open(tmp_path / "second/timing.csv.gz", "rt") as handle:   # all that is needed was there when the text ended
        rows = list(csv.DictReader(handle))
    assert min(blocks_of(rows, "step").values()) >= 8 and values(rows, "fresh") and blocks_of(rows, "step")[16] > 8


def check_broken_block(module, tmp_path, monkeypatch, name="run"):
    """In a further block an answer gets no token. This is no question of time or text, so the run is a PROBLEM."""
    original = module.DraftTimings._block

    def broken(self, context, kind, size, block, texts=None):
        if block >= 8:
            raise RuntimeError("15 of 16 answers got a token in a draft step")
        original(self, context, kind, size, block, texts)
    monkeypatch.setattr(module, "half_width", lambda medians: 9.9)
    monkeypatch.setattr(module.DraftTimings, "_block", broken)
    code, _, lines = run(tmp_path, monkeypatch, module, name)
    assert (code, lines[:2]) == (3, ["DRY RUN PROBLEM", "stopped in the further blocks of step and step_beside"]), (code, lines[:2])
    assert lines[-1] == "NOTE the error: RuntimeError: 15 of 16 answers got a token in a draft step"


def test_an_engine_that_breaks_in_a_further_block_is_a_problem(tmp_path, monkeypatch):
    check_broken_block(dt, tmp_path, monkeypatch)
    silent = altered(dt, ("        self.further_blocks(contexts)\n",
                          "        try:\n            self.further_blocks(contexts)\n        except Exception:\n            pass\n"))
    rejects(check_broken_block, silent, tmp_path, monkeypatch, "second")


def check_stop_before_missing_rows(module, folder):
    timings = module.DraftTimings.__new__(module.DraftTimings)
    timings.__dict__.update(rows=[], same_rows=[], inputs={}, notes=[], state=["the worktree is changed"], folder=folder, dry_run=False,
                            watch=types.SimpleNamespace(rows=[]))
    timings.numbers = lambda contexts: []
    timings.write_state([300], "stopped here")
    lines = (folder / "check.txt").read_text().splitlines()
    assert lines[:3] == ["PROBLEM", "the worktree is changed", "stopped here"], lines[:3]
    assert "rows" in lines[3]


def test_a_stop_stands_before_the_rows_that_are_missing(tmp_path):
    check_stop_before_missing_rows(dt, tmp_path)
    rejects(check_stop_before_missing_rows, altered(dt, ("self.state + ([stopped] if stopped else []) + self.missing(ended)",
                                                         "self.state + self.missing(ended) + ([stopped] if stopped else [])")), tmp_path)


def test_the_target_checks_before_every_eight_steps(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(dt.DraftTimings, "_check", lambda self, texts, context, number: seen.append((len(texts), number)))
    run(tmp_path, monkeypatch)
    assert seen == [(size, k) for size in (16, 32) for _ in range(8) for k in (0, 1)]  # 16 steps in a block of this test


def test_a_worker_that_keeps_the_refused_drafts_is_seen_and_the_rounds_are_not_timed(tmp_path, monkeypatch):
    broken = altered(open_answer, ("        add_unseen_tokens(self.runner, output)\n", ""))
    arguments, around = open_answer.engine_arguments, open_answer.OpenAnswers

    def opened(llm):  # only the engine of the draft model is broken
        return (broken.OpenAnswers if llm.llm_engine.vllm_config.speculative_config is None else around)(llm)
    monkeypatch.setattr(open_answer, "engine_arguments", lambda more, compare=True: (arguments if compare else broken.engine_arguments)(more, compare))
    monkeypatch.setattr(open_answer, "OpenAnswers", opened)
    code, rows, lines = run(tmp_path, monkeypatch)
    assert (code, lines[0]) == (3, "DRY RUN PROBLEM CHECK draft"), lines[:4]
    print(lines[1], "|", lines[2])
    assert "inputs of the draft model that follows are wrong; its rounds are not timed" in lines[1] and "at most 5% allowed" in lines[2]
    assert {row["kind"] for row in rows} == {"step", "step_beside", "step_split"}


def answer_of(place, drafts, number=2, answer=0, context=300):
    """The rows of one answer in one round. From the first other token on, all tokens are others."""
    return [[context, 16, drafts, number, answer, k, 5, 5 if place is None or k < place else 6] for k in range(drafts)]


def check_first_differences(module):
    timings = module.DraftTimings.__new__(module.DraftTimings)
    timings.inputs = {8: (100, 0)}
    # two rounds with 8 equal tokens, and one that is compared up to its first difference at place 3: 1 of 20 is exactly 5%
    timings.same_rows = answer_of(None, 8) + answer_of(None, 8, answer=1) + answer_of(3, 8, number=3)
    assert timings.first_differences() == (1, 20) and timings.same_problems() == []
    timings.same_rows = timings.same_rows[1:]                                    # 1 of 19
    assert timings.same_problems() == ["1 of 19 tokens of the draft model that follows are first differences from a new request, at most 5% allowed"]
    # the same place in another answer, round, draft length and context is another first difference
    timings.same_rows = answer_of(0, 4) + answer_of(0, 4, answer=1) + answer_of(0, 4, number=3) + answer_of(0, 8) + answer_of(1, 4, context=2000)
    assert timings.first_differences() == (5, 6)
    timings.same_rows = []
    assert len(timings.same_problems()) == 1


def test_first_differences_may_be_5_percent():
    check_first_differences(dt)


@pytest.mark.parametrize("change", [
    ("OTHER_TOKEN = 0.05 ", "OTHER_TOKEN = 0.0499 "), ("OTHER_TOKEN = 0.05 ", "OTHER_TOKEN = 0.053 "),
    ("if tuple(of_round) not in differs:", "if True:"), ("for *of_round, _, one, two in", "for *of_round, _, _, one, two in"),
    ("first > OTHER_TOKEN * compared + 1e-9", "first >= OTHER_TOKEN * compared - 1e-9"), ("if not compared or first", "if first")],
                         ids=["4.99%", "5.3%", "the whole round", "round without the answer", "exactly 5% refused", "nothing compared"])
def test_other_counts_of_first_differences_are_seen(change):
    rejects(check_first_differences, altered(dt, change))


def check_table_of_the_same(module, tmp_path, monkeypatch, name="run"):
    """One token of the draft model that follows is changed in the comparison: round 2, answer 3, place 5 of 8."""
    original = module.DraftTimings.rounds

    def changed(self, context, size, drafts, kind, check=None):
        seen = original(self, context, size, drafts, kind, check)
        if check and drafts == 8:
            seen[0][1][3][5] = another(seen[0][1][3][5])
        return seen
    monkeypatch.setattr(module.DraftTimings, "rounds", changed)
    code, _, lines = run(tmp_path, monkeypatch, module, name)
    with gzip.open(tmp_path / name / "same.csv.gz", "rt") as handle:
        others = [row for row in csv.DictReader(handle) if row["follow_token_id"] != row["new_token_id"]]
    assert [(row["drafts"], row["round"], row["answer"], row["place"]) for row in others] == [("8", "2", "3", "5")]
    # 16 answers, 30 rounds, 4 and 8 drafts are 5,760 tokens; the two behind the changed one are not compared
    assert code == 0 and "NOTE the draft model that follows: 1 first differences in 5758 tokens drafted behind the same context (0.02%)" in lines


def test_another_token_of_the_draft_model_that_follows_stands_in_the_table(tmp_path, monkeypatch):
    check_table_of_the_same(dt, tmp_path, monkeypatch)
    rejects(check_table_of_the_same, altered(dt, ("zip(followed[name], fresh[name], strict=True)", "zip(followed[name], followed[name], strict=True)")),
            tmp_path, monkeypatch, "second")


def check_following_is_timed(module, tmp_path, monkeypatch, name="run"):
    """Following the text takes 0.5 ms for each answer here."""
    follow = open_answer.OpenAnswers.follow
    with monkeypatch.context() as patch:
        patch.setattr(open_answer.OpenAnswers, "follow", lambda self, *args: (stand_in.CLOCK.advance(0.5), follow(self, *args))[1])
        _, rows, _ = run(tmp_path, monkeypatch, module, name)
    for kind in ("round", "fresh", "fresh_without"):
        assert values(rows, kind, "add_ms") == pytest.approx([8.0] * len(values(rows, kind))) and values(rows, kind)
        assert values(rows, kind) == pytest.approx([sum(parts) for parts in zip(*(values(rows, kind, f"{part}_ms") for part in ("add", "first", "rest")))])


def test_following_the_text_is_timed(tmp_path, monkeypatch):
    check_following_is_timed(dt, tmp_path, monkeypatch)
    late = altered(dt, ("            start = self.timer()\n            if question:\n", "            if question:\n"),
                   ("            followed = self.timer()\n", "            start = followed = self.timer()\n"))
    rejects(check_following_is_timed, late, tmp_path, monkeypatch, "second")


def test_sizes_of_the_rules():
    assert {k: sorted(v) for k, v in dt.SIZES.items()} == {300: [1, 8, 16, 32, 64, 128], 2000: [1, 8, 16, 32, 64]}
    assert (dt.BLOCKS, dt.MOST_BLOCKS, dt.STEPS, dt.HALF_WIDTH, dt.SHARP_SIZES) == (8, 24, 96, 0.5, (16, 32, 64))
    assert dt.SPLIT_SIZES == (8, 16, 32, 64) and dt.ROUND_SIZES == {300: (8, 16, 32, 64, 128), 2000: (8, 16, 32, 64)}
    assert (dt.ROUND_DRAFTS, dt.ROUNDS, dt.BESIDE_SIZES, dt.BESIDE_STEPS) == ((4, 8, 12), 31, (16, 32), 8)
    assert batched_scores.PartTimer  # the part of a step that is not the engine around it
