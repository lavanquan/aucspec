"""The rule on correct tokens with made-up records, and the trials with the stand-in model."""

from __future__ import annotations

from collections import Counter

import pytest

from s19_tools import altered, rejects, another, answers, engine, open_answer, ordinary, prompts, stand_in  # noqa: F401
import correct_tokens as ct


# ---- the rule ----

def record(module, prompts=64, leave=(0, 0, 0), second=0, size=0.1, second_size=0.1, wrong=0, compared=3000, places=None,
           length=10, place=0, ends=(0, 0, 0), second_ends=0, longer=-3):
    """A made-up record of the open check. The reference has `length` tokens 5 for each prompt. In each of the three runs
    `leave` answers have the token 6 at `place`, with a difference of `size`, and `ends` others end `longer` tokens later."""
    found = module.Record([[1]] * prompts)
    found.answers["reference", 0] = [[5] * length] * prompts
    for check, drafts, count, other_end, by in [("second", 0, second, second_ends, second_size),
                                                *(("open", g, n, e, size) for g, n, e in zip(module.DRAFTS, leave, ends))]:
        found.answers[check, drafts] = ([[5] * place + [6] * (length - place)] * count + [[5] * (length + longer)] * other_end
                                        + [[5] * length] * (prompts - count - other_end))
        found.compare(check, drafts, lambda context: {5: -1.0} if by is None else {5: -1.0, 6: -1.0 - by})
    found.inputs = {("open", 4): (compared, 0), ("open", 8): (0, wrong)}
    found.places["open"] = Counter(module.HARD_PLACES if places is None else places)
    return found


def word(module, **more) -> str:
    return record(module, **more).outcome("open", places=True).word


# share over the three runs of 64: 48 of 192 = 25%, 34 of 192 = 17.7%; of 32: 27 of 96 = 28.1%, 30 of 96 = 31.3%
SHARES = [(64, (16, 16, 16), 1, "WRONG"), (64, (12, 11, 11), 1, "CORRECT"), (32, (9, 9, 9), 0, "CORRECT"), (32, (10, 10, 10), 0, "WRONG"),
          (64, (12, 13, 13), 0, "CORRECT"), (64, (20, 0, 0), 0, "CORRECT")]  # 19.8%, and one run of 31% among two of 0%


# These made-up answers have few tokens, so first differences are never rare here: 48 of 48 + 144 x 10 are 3.2%.
def check_shares(module):
    assert [word(module, prompts=n, leave=leave, second=second) for n, leave, second, _ in SHARES] == [w for *_, w in SHARES]


def test_the_share_counts_over_the_three_draft_lengths_together():
    check_shares(ct)


@pytest.mark.parametrize("change", [("if self.share(check) > self.share(\"second\") + more + 1e-9 and", "if False and"),
                                    ("64: 0.20,", "64: 0.10,"), ("32: 0.30}", "32: 0.20}"),
                                    ("return sum(d.check == check for d in self.differences) / (runs * len(self.prompts))",
                                     "return max(sum(d.check == check and d.drafts == g for d in self.differences) for g in (0, *DRAFTS))"
                                     " / len(self.prompts)")], ids=["none", "0.10", "0.20 for 32", "largest run"])
def test_other_limits_on_the_share_are_seen(change):
    rejects(check_shares, altered(ct, change))


# 48 of 192 answers leave the reference, i.e., 25% against 0%. Compared tokens: 48 (place + 1) + 144 x length
RARE = [(dict(length=16, place=1), "CORRECT"),   # 48 of 96 + 2,304 = 2,400: exactly 2%
        (dict(length=16, place=0), "WRONG"),     # 48 of 48 + 2,304 = 2,352: 2.04%
        (dict(length=17, place=0), "CORRECT"),   # 48 of 48 + 2,448 = 2,496: 1.92%
        (dict(length=10, place=9), "WRONG")]     # 48 of 1,920: 2.5%


def check_rare(module):
    assert [word(module, leave=(16, 16, 16), **more) for more, _ in RARE] == [w for _, w in RARE]


def test_many_answers_may_leave_the_reference_if_first_differences_are_rare():
    check_rare(ct)


@pytest.mark.parametrize("change", [
    ("RARE = 0.02 ", "RARE = 0.0199 "), ("RARE = 0.02 ", "RARE = 0.0205 "),
    ("first > RARE * self.compared_tokens(check) + 1e-9", "first >= RARE * self.compared_tokens(check) - 1e-9"),
    ("first[drafts, number] + 1 if", "first[drafts, number] if"),
    ("first[drafts, number] + 1 if (drafts, number) in first else len(answer)", "len(answer)"),
    (" and first > RARE * self.compared_tokens(check) + 1e-9", "")],
                         ids=["1.99%", "2.05%", "exactly 2% refused", "without the first difference", "all tokens", "share alone"])
def test_other_counts_of_rare_differences_are_seen(change):
    rejects(check_rare, altered(ct, change))


# a difference of 0.25 is two steps of the half precision; float32 reads it up to 5e-7 too large
TIES = [(dict(size=0.20), "CORRECT"), (dict(size=0.25), "CORRECT"), (dict(size=0.25 + 5e-7), "CORRECT"), (dict(size=0.2502), "WRONG"),
        (dict(size=0.30), "WRONG"), (dict(size=None), "WRONG"), (dict(size=0.30, second=1, second_size=0.35), "CORRECT"),
        (dict(size=0.30, second=1, second_size=0.20), "WRONG"), (dict(size=0.40, second=1, second_size=0.35), "WRONG"),
        (dict(size=0.40, second=1, second_size=None), "WRONG")]


def check_ties(module):
    """Four such answers are too many, and three are not, over the three draft lengths together."""
    assert [word(module, leave=(4, 0, 0), **more) for more, _ in TIES] == [w for _, w in TIES]
    assert [word(module, leave=(2, 1, 1), **more) for more, _ in TIES] == [w for _, w in TIES]
    assert {word(module, leave=leave, **more) for more, _ in TIES for leave in ((3, 0, 0), (1, 1, 1))} == {"CORRECT"}


def test_near_ties():
    check_ties(ct)


@pytest.mark.parametrize("change", [("d.size > self.limit + ROUNDING)", "d.size > self.limit)"), ("ROUNDING = 1e-5", "ROUNDING = 1e-2"),
                                    ("NEAR_TIE = 0.25", "NEAR_TIE = 0.35"), ('if d.check == "second" and d.size is not None', "if False"),
                                    ("(d.size is None or d.size", "(d.size is not None and d.size"),
                                    ("WIDE_ANSWERS = 3", "WIDE_ANSWERS = 2"), ("WIDE_ANSWERS = 3", "WIDE_ANSWERS = 4")],
                         ids=["no allowance", "too much allowance", "0.35", "second reference left out", "not among the best five", "2", "4"])
def test_other_limits_on_near_ties_are_seen(change):
    rejects(check_ties, altered(ct, change))


# one answer with a large difference. The bound of 1.0 rises with the limit
CLEAR = [(dict(size=1.0), "CORRECT"), (dict(size=1.0 + 5e-7), "CORRECT"), (dict(size=1.0 + 1e-3), "WRONG"),
         (dict(size=1.0, second=1, second_size=0.35), "CORRECT"), (dict(size=1.0 + 1e-3, second=1, second_size=0.35), "WRONG"),
         (dict(size=1.2, second=1, second_size=1.2), "CORRECT"), (dict(size=1.2 + 1e-3, second=1, second_size=1.2), "WRONG"),
         (dict(size=1.2, second=1, second_size=None), "WRONG")]


def check_clear(module):
    assert [word(module, leave=(0, 1, 0), **more) for more, _ in CLEAR] == [w for _, w in CLEAR]


def test_one_clear_difference_is_too_many():
    check_clear(ct)


@pytest.mark.parametrize("change", [("CLEAR = 1.0 ", "CLEAR = 0.999 "), ("CLEAR = 1.0 ", "CLEAR = 1.001 "),
                                    ("d.size > bound + ROUNDING]", "d.size > bound]"), ("if clear := [d for d in wide", "if clear := [d for d in ()")],
                         ids=["0.999", "1.001", "no allowance", "none"])
def test_other_bounds_are_seen(change):
    rejects(check_clear, altered(ct, change))


def test_a_bound_that_does_not_rise_with_the_limit_is_seen():
    rejects(check_clear, altered(ct, ("max(CLEAR, self.limit)", "CLEAR"),
                                 ("if clear := [d for d in wide", "if clear := [d for d in self.differences if d.check == check")))


# an answer that ends earlier or later is wide. In the second reference it counts for the share and raises no limit
ENDS = [(dict(ends=(3, 0, 0)), "CORRECT"), (dict(ends=(1, 1, 1)), "CORRECT"), (dict(ends=(4, 0, 0)), "WRONG"), (dict(ends=(2, 1, 1)), "WRONG"),
        (dict(ends=(2, 0, 0), leave=(1, 0, 0), size=0.5), "CORRECT"), (dict(ends=(2, 0, 0), leave=(2, 0, 0), size=0.5), "WRONG"),
        (dict(leave=(16, 16, 16)), "WRONG"), (dict(leave=(16, 16, 16), second_ends=4), "CORRECT"),   # 25% against 0% and 6.25%
        (dict(leave=(4, 0, 0), size=0.5, second_ends=4), "WRONG")]


def check_ends(module):
    for longer in (-3, 3):
        assert [word(module, longer=longer, **more) for more, _ in ENDS] == [w for _, w in ENDS], longer


def test_an_answer_that_ends_earlier_or_later_is_wide():
    check_ends(ct)


def test_other_ends_that_are_not_looked_at_are_seen():
    rejects(check_ends, altered(ct, ("return None if len(reference) == len(other) else min(len(reference), len(other))", "return None")))
    rejects(check_ends, altered(ct, ("return None if len(reference) == len(other) else min(len(reference), len(other))",
                                     "return None if len(reference) <= len(other) else len(other)")))


def test_the_numbers_behind_the_verdict():
    # with 4 drafts two answers leave at place 2 and one ends at place 7. Compared: 2 x 3 + 8 + 189 x 10 = 1,904
    found = record(ct, leave=(2, 0, 0), ends=(1, 0, 0), size=0.375, second=1, second_size=0.3, place=2)
    assert found.counts("open") == ("the open check: 3 first differences in 1904 compared tokens (0.16%); 1.6% of its answers leave the reference, "
                                    "1.6% of the second reference; 3 wide answers with the limit 0.3000: another end, 0.3750, 0.3750")
    assert record(ct).counts("open") == ("the open check: 0 first differences in 1920 compared tokens (0.00%); 0.0% of its answers leave the "
                                         "reference, 0.0% of the second reference; 0 wide answers with the limit 0.2500")
    assert "1 wide answers with the limit 0.2500: not among the best five" in record(ct, leave=(1, 0, 0), size=None).counts("open")
    assert record(ct, leave=(4, 0, 0), size=1.5).outcome("open", places=True).reasons == [
        "4 answers of the open check leave the reference where the two tokens are no near tie, at most 3 allowed",
        "4 answers of the open check leave the reference with a difference above 1.0000"]
    assert record(ct, leave=(16, 16, 16)).outcome("open", places=True).reasons == [
        "the share of answers that leave the reference with the open check is more than 0.20 above that of ordinary decoding against itself, "
        "and more than 2% of the compared tokens are first differences"]


def check_exact_points(module):
    assert word(module) == "CORRECT"
    assert word(module, wrong=1) == "WRONG"
    assert word(module, compared=0) == "WRONG"
    for place, needed in module.HARD_PLACES.items():
        found = record(module, places={**module.HARD_PLACES, place: needed - 1}).outcome("open", places=True)
        assert found.word == "WRONG" and found.reasons == [f"NOT TESTED: {place} was hit {needed - 1} times by the open check, {needed} needed"]
    assert record(module, places={}).outcome("open", places=False).word == "CORRECT"


def test_wrong_inputs_and_places_that_were_not_hit():
    assert list(ct.HARD_PLACES.values()) == [20] * 5 + [5] * 3
    check_exact_points(ct)


@pytest.mark.parametrize("change", [("if wrong or not compared:", "if not compared:"), ("if wrong or not compared:", "if wrong:"),
                                    ("if counts[place] < needed]", "if False]")], ids=["inputs", "nothing compared", "places"])
def test_each_exact_point_is_needed(change):
    rejects(check_exact_points, altered(ct, change))


def test_limits_of_the_answers():
    assert ct.limits(64) == [96] * 16 + [512] * 48 and ct.limits(32) == [96] * 8 + [512] * 24


# ---- hard places ----

# before, drafts, tokens, reason -> the place that is counted. Block 16; the refused token stands at before + accepted
PLACES = [
    (100, [1, 2, 3], [9], None, ["none accepted"]),
    (100, [1, 2, 3], [1, 2, 3, 4], None, ["all accepted"]),
    (109, [1, 2, 3], [1, 2, 9], None, ["refused at the last place of a block"]),            # 111
    (110, [1, 2, 3], [1, 2, 9], None, ["refused at the first place of a block"]),           # 112
    (111, [1, 2, 3], [1, 2, 9], None, ["refused at the second place of a block"]),          # 113
    (112, [1, 2, 3], [9], None, ["none accepted", "refused at the first place of a block"]),
    (100, [1, 2, 3], [1, 2], "stop", ["end token inside a draft"]),
    (100, [1, 2, 3], [1, 2], "length", ["limit inside a draft"]),
    (100, [1, 2, 3], [1, 2, 9], "stop", []),                                                # refused at 102; the end stands behind it
    (100, [1, 2, 3], [1, 2, 3, 4], "length", ["all accepted"]),
]


@pytest.mark.parametrize("before,drafts,tokens,reason,wanted", PLACES)
def test_hard_places(before, drafts, tokens, reason, wanted):
    counts = Counter()
    ct.count_places(counts, before, drafts, tokens, reason)
    assert sorted(counts.elements()) == sorted(wanted)


def test_a_draft_is_the_reference_and_then_wrong():
    import random
    rng, seen = random.Random(1), Counter()
    for _ in range(2000):
        draft = ct.make_draft(list(range(100, 120)), 6, 8, rng, 200)
        right = next((k for k, token in enumerate(draft) if token != 106 + k), 8)
        assert len(draft) == 8 and all(token != 106 + k for k, token in enumerate(draft) if k >= right)
        seen[right] += 1
    assert set(seen) == set(range(9)) and min(seen.values()) > 150  # 222 each on average
    assert len(ct.make_draft([5, 6], 1, 8, rng, 200)) == 8          # behind the end of the reference


# ---- the trial of the open check ----

def open_record(module=open_answer, count=32, trial=ct):
    asked = prompts(count, seed=4)
    found = trial.Record(asked)
    trial.write_references(found, lambda texts, limits: [ordinary(p, n, ignore_eos=False) for p, n in zip(texts, limits)])
    opened = answers(module)
    check = module.InputCheck(opened)
    for drafts in ct.DRAFTS:
        trial.open_trial(found, opened, check, drafts, 5200, stand_in.VOCABULARY, 7)
        found.compare("open", drafts, lambda context: {})
    check.stop()
    return found, opened


def test_trial_of_the_open_check():
    found, opened = open_record()
    outcome = found.outcome("open", places=True)
    assert outcome == ("CORRECT", [])
    assert found.differences == [] and sum(wrong for _, wrong in found.inputs.values()) == 0
    assert all(found.answers["open", g] == found.reference for g in ct.DRAFTS)
    assert opened.preempted == 21 and found.places["open"]["goes on after a preemption"] >= 20
    assert all(len(answer) <= limit for answer, limit in zip(found.reference, found.limits))


@pytest.mark.parametrize("line", ["        add_unseen_tokens(self.runner, output)\n", "        place_drafts(self.runner, output, absent)\n"],
                         ids=["repair 1", "repair 2"])
def test_the_trial_sees_each_repair_that_is_left_out(line):
    found, _ = open_record(altered(open_answer, (line, "")))
    outcome = found.outcome("open", places=False)
    wrong = sum(n for _, n in found.inputs.values())
    print(f"wrong inputs {wrong} of {sum(n for n, _ in found.inputs.values())}, answers that leave the reference {len(found.differences)} of 96")
    assert outcome.word == "WRONG" and "inputs of the open check are wrong" in outcome.reasons[0]
    assert wrong >= 96  # each of the 3 x 32 answers reads a wrong input, and is closed once its text differs


def test_an_answer_that_leaves_the_reference_is_closed_and_its_first_difference_is_read_again():
    found = ct.Record([[1, 2, 3], [4, 5, 6]] * 16)
    found.answers = {("reference", 0): [[7, 8, 9]] * 32, ("open", 4): [[7, 8, 9]] * 30 + [[7, 5], [7, 8]]}
    asked = []

    def best(context):
        asked.append(context)
        return {8: -0.5, 5: -0.7}
    found.compare("open", 4, best)
    # the last answer ends one token earlier. No context is read again for it, and it has no row in the table
    assert asked == [[1, 2, 3, 7]]
    assert found.differences == [ct.Difference("open", 4, 30, 1, 8, 5, -0.5, -0.7), ct.Difference("open", 4, 31, 2, 9, None, None, None)]
    assert found.difference_rows() == [["open", 4, 30, 1, 8, 5, -0.5, -0.7]]


# ---- the trial of a check with new requests ----

class Requests:
    """A check that reads the context and the drafts and answers from the truth."""

    def __init__(self, truths, spoil=None):
        self.truths, self.spoil, self.read, self.calls = truths, spoil, [], 0

    def verify(self, requests):
        self.calls += 1
        self.read, results = [], []
        for context, drafts, left in requests:
            read = context + drafts
            first = max(0, len(context) - 9)
            if self.calls == self.spoil:
                read = read[:-1] + [another(read[-1])]
            self.read.append((first, read[first:]))
            truth, have = self.truths[tuple(context[:3])], len(context) - 3
            tokens = []
            for place in range(have, min(have + len(drafts) + 1, len(truth))):
                tokens.append(truth[place])
                if place - have >= len(drafts) or drafts[place - have] != truth[place]:
                    break
            tokens = tokens[:left]
            results.append((tokens, bool(tokens) and tokens[-1] == 2))
        return results


def today_record(spoil=None, module=ct):
    asked = [[i, i + 1, i + 2] for i in range(32)]
    found = module.Record(asked)
    truths = {tuple(p): [100 + (7 * i + k) % 50 for k in range(60)] + [2] for i, p in enumerate(asked)}
    found.answers["reference", 0] = found.answers["second", 0] = list(truths.values())
    requests = Requests(truths, spoil)
    for drafts in module.DRAFTS:
        module.today_trial(found, "a", requests.verify, lambda: requests.read, drafts, 5200, 200)
        found.compare("a", drafts, lambda context: {})
    return found


def test_trial_of_a_check_with_new_requests():
    found = today_record()
    assert found.outcome("a", places=False) == ("CORRECT", []) and found.places["a"]["end token inside a draft"] > 5
    assert found.answers["a", 8] == found.reference


def test_one_wrong_token_in_an_input_is_seen():
    found = today_record(spoil=5)
    assert found.outcome("a", places=False).word == "WRONG" and found.inputs["a", 4][1] > 0
    blind = altered(ct, ("wrong += tokens != (context + draft)[first:]", "wrong += 0"))
    with pytest.raises(AssertionError):
        assert today_record(spoil=5, module=blind).outcome("a", places=False).word == "WRONG"
