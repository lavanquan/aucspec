"""Whether a check gives the tokens of ordinary decoding. It is measured for each target and each check before anything
is timed, because a wrong input of the engine gives wrong tokens without an error.

Reference: ordinary greedy decoding of 64 prompts, all together. Second reference: the same prompts, 8 at a time. Trial:
the same prompts with the check, with 4, 8 and 12 drafts. A draft is the reference up to a random place and wrong behind
it. In each step a random half of the answers is checked and the others wait. The first quarter of the prompts has a limit
of 96 tokens in all of them, so that the limit falls into a draft often enough.

  1  input       the tokens that the worker reads are the committed text and the drafts, place by place
  2  near ties   where an answer first leaves the reference, both tokens are among the best five and their log
                 probabilities differ by at most 0.25, or by the largest difference of the second reference. An answer for
                 which this does not hold is wide, and so is one that ends earlier or later than the reference with the same
                 tokens before. At most 3 answers are wide, over the three draft lengths together, and no known difference
                 is above 1.0, or above the limit if that is larger
  3  few         the share of answers that leave the reference is at most that of the second reference plus 0.20 (0.30
                 with 32 prompts), or the first differences are at most 2% of the compared tokens
  4  places      each hard place was hit often enough (for the open check)

In half precision two correct ways to read the same context sometimes give different tokens, so points 2 and 3 allow a
few. Point 1 is exact. An answer that has left the reference is closed, and its rest is not compared. The compared tokens
of an answer are its places up to and including the first difference, or all if there is none.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Callable, Iterable, NamedTuple

DRAFTS = (4, 8, 12)
SHORT_LIMIT, LIMIT = 96, 512
SECOND_GROUP = 8
NEAR_TIE = 0.25
WIDE_ANSWERS = 3                       # so many may differ by more, or by an amount that is not known
CLEAR = 1.0                            # no known difference may be larger, unless the limit itself is
RARE = 0.02                            # first differences for each compared token: with at most so many, the share does not count
ROUNDING = 1e-5                        # the log probabilities are float32, so 0.25 itself is read up to 5e-7 too large
MORE_LEAVE = {64: 0.20, 32: 0.30}      # prompts -> how much the share may lie above that of the second reference
TAKEN_OUT = 20                         # answers that are taken out of the engine, over the three draft lengths
BLOCK = 16
OFTEN, SOMETIMES = 20, 5
HARD_PLACES = {
    "none accepted": OFTEN, "all accepted": OFTEN, "refused at the last place of a block": OFTEN,
    "refused at the first place of a block": OFTEN, "refused at the second place of a block": OFTEN,
    "end token inside a draft": SOMETIMES, "limit inside a draft": SOMETIMES, "goes on after a preemption": SOMETIMES,
}

TOKEN_COLUMNS = ["check", "drafts", "answer", "place", "token_id"]
DIFFERENCE_COLUMNS = ["check", "drafts", "answer", "place", "reference_token_id", "token_id", "reference_logprob", "logprob"]
PLACE_COLUMNS = ["check", "place", "count", "needed"]
INPUT_COLUMNS = ["check", "drafts", "compared", "wrong"]


class Difference(NamedTuple):
    """Where an answer leaves the reference. A token is None if this text has ended there."""
    check: str
    drafts: int
    answer: int
    place: int
    reference_token: int | None
    token: int | None
    reference_logprob: float | None  # None if the token is not among the best five
    logprob: float | None

    @property
    def size(self) -> float | None:
        return None if self.reference_logprob is None or self.logprob is None else abs(self.reference_logprob - self.logprob)

    @property
    def other_end(self) -> bool:
        return self.reference_token is None or self.token is None

    @property
    def words(self) -> str:
        return "another end" if self.other_end else "not among the best five" if self.size is None else f"{self.size:.4f}"


class Outcome(NamedTuple):
    word: str              # CORRECT or WRONG
    reasons: list[str]


def limits(prompts: int) -> list[int]:
    return [SHORT_LIMIT if number < prompts // 4 else LIMIT for number in range(prompts)]


def first_difference(reference: list[int], other: list[int]) -> int | None:
    """If one text is the beginning of the other, the place behind its end."""
    for place, (one, two) in enumerate(zip(reference, other)):
        if one != two:
            return place
    return None if len(reference) == len(other) else min(len(reference), len(other))


# ---- what was measured, and the rule ----

class Record:
    def __init__(self, prompts: list[list[int]]) -> None:
        self.prompts, self.limits = prompts, limits(len(prompts))
        self.answers: dict[tuple[str, int], list[list[int]]] = {}
        self.differences: list[Difference] = []
        self.inputs: dict[tuple[str, int], tuple[int, int]] = {}   # check, drafts -> compared, wrong
        self.places: dict[str, Counter] = {}

    @property
    def reference(self) -> list[list[int]]:
        return self.answers["reference", 0]

    def compare(self, check: str, drafts: int, best_five: Callable[[list[int]], dict[int, float]]) -> None:
        """Finds the first difference of each answer. best_five reads a context again and gives the best five tokens."""
        for number, (reference, answer) in enumerate(zip(self.reference, self.answers[check, drafts], strict=True)):
            place = first_difference(reference, answer)
            if place is None:
                continue
            one, two = (text[place] if place < len(text) else None for text in (reference, answer))
            scores = {} if one is None or two is None else best_five(self.prompts[number] + answer[:place])
            self.differences.append(Difference(check, drafts, number, place, one, two, scores.get(one), scores.get(two)))

    def share(self, check: str) -> float:
        """Of the answers of a check, over its draft lengths together, those that leave the reference."""
        runs = sum(name == check for name, _ in self.answers)
        return sum(d.check == check for d in self.differences) / (runs * len(self.prompts))

    def compared_tokens(self, check: str) -> int:
        first = {(d.drafts, d.answer): d.place for d in self.differences if d.check == check}
        return sum(first[drafts, number] + 1 if (drafts, number) in first else len(answer)
                   for (name, drafts), answers in self.answers.items() if name == check for number, answer in enumerate(answers))

    @property
    def limit(self) -> float:
        """Of a near tie."""
        return max([NEAR_TIE, *(d.size for d in self.differences if d.check == "second" and d.size is not None)])

    def wide(self, check: str) -> list[Difference]:
        return [d for d in self.differences if d.check == check and (d.size is None or d.size > self.limit + ROUNDING)]

    def counts(self, check: str) -> str:
        """The numbers behind points 2 and 3."""
        first, compared = sum(d.check == check for d in self.differences), self.compared_tokens(check)
        wide = sorted(self.wide(check), key=lambda d: (d.size is not None, -(d.size or 0.0)))
        return (f"the {check} check: {first} first differences in {compared} compared tokens ({first / max(compared, 1):.2%}); "
                f"{self.share(check):.1%} of its answers leave the reference, {self.share('second'):.1%} of the second reference; "
                f"{len(wide)} wide answers with the limit {self.limit:.4f}" + (f": {', '.join(d.words for d in wide)}" if wide else ""))

    def outcome(self, check: str, places: bool) -> Outcome:
        reasons = []
        compared, wrong = (sum(row[k] for (name, _), row in self.inputs.items() if name == check) for k in (0, 1))
        if wrong or not compared:
            reasons.append(f"{wrong} of {compared} inputs of the {check} check are wrong")
        wide, bound = self.wide(check), max(CLEAR, self.limit)
        if len(wide) > WIDE_ANSWERS:
            reasons.append(f"{len(wide)} answers of the {check} check leave the reference where the two tokens are no near tie, "
                           f"at most {WIDE_ANSWERS} allowed")
        if clear := [d for d in wide if d.size is not None and d.size > bound + ROUNDING]:
            reasons.append(f"{len(clear)} answers of the {check} check leave the reference with a difference above {bound:.4f}")
        first, more = sum(d.check == check for d in self.differences), MORE_LEAVE[len(self.prompts)]
        if self.share(check) > self.share("second") + more + 1e-9 and first > RARE * self.compared_tokens(check) + 1e-9:
            reasons.append(f"the share of answers that leave the reference with the {check} check is more than {more:.2f} above "
                           f"that of ordinary decoding against itself, and more than {RARE:.0%} of the compared tokens are first differences")
        if places:
            counts = self.places.get(check, Counter())
            reasons += [f"NOT TESTED: {place} was hit {counts[place]} times by the {check} check, {needed} needed"
                        for place, needed in HARD_PLACES.items() if counts[place] < needed]
        return Outcome("WRONG" if reasons else "CORRECT", reasons)

    # -- rows of the files --

    def token_rows(self) -> Iterable[list]:
        for (check, drafts), answers in self.answers.items():
            for number, answer in enumerate(answers):
                for place, token in enumerate(answer):
                    yield [check, drafts, number, place, token]

    def difference_rows(self) -> list[list]:
        """Without the answers that only end at another place: there is no pair of tokens. They stand in the token rows."""
        return [["" if value is None else value for value in difference] for difference in self.differences if not difference.other_end]

    def place_rows(self) -> list[list]:
        return [[check, place, counts[place], needed] for check, counts in self.places.items()
                for place, needed in HARD_PLACES.items()]

    def input_rows(self) -> list[list]:
        return [[check, drafts, compared, wrong] for (check, drafts), (compared, wrong) in self.inputs.items()]


def count_places(counts: Counter, before: int, drafts: list[int], tokens: list[int], reason: str | None) -> None:
    """Hard places of one check. before: number of tokens of the text, prompt included; the first draft stands there."""
    accepted = next((k for k, (one, two) in enumerate(zip(drafts, tokens)) if one != two), min(len(drafts), len(tokens)))
    if reason == "stop" and accepted == len(tokens):
        counts["end token inside a draft"] += 1
    elif reason == "length" and accepted == len(tokens):
        counts["limit inside a draft"] += 1
    elif accepted == len(drafts):
        counts["all accepted"] += 1
    elif accepted < len(tokens):  # a draft was refused
        counts["none accepted"] += accepted == 0
        place = (before + accepted) % BLOCK
        for word, at in (("last", BLOCK - 1), ("first", 0), ("second", 1)):
            counts[f"refused at the {word} place of a block"] += place == at


def make_draft(reference: list[int], have: int, count: int, rng: random.Random, words: int) -> list[int]:
    """The reference up to a random place, then wrong tokens. words: number of tokens that a wrong one is taken from."""
    right = rng.randint(0, count)
    draft = reference[have:have + right]
    while len(draft) < count:
        place = have + len(draft)
        wrong = rng.randrange(words)
        if place >= len(reference) or wrong != reference[place]:
            draft.append(wrong)
    return draft


# ---- the trials ----

def open_trial(record: Record, answers: Any, input_check: Any, drafts: int, seed: int, words: int, take_out: int) -> None:
    """The open check. answers and input_check: OpenAnswers and InputCheck of open_answer.py."""
    rng = random.Random(f"open {drafts} {seed}")
    prompts, reference = record.prompts, record.reference
    written: list[list[int]] = [[] for _ in prompts]
    counts = record.places.setdefault("open", Counter())
    compared, wrong = input_check.compared, input_check.wrong
    for number, prompt in enumerate(prompts):
        answers.ask(number, prompt, record.limits[number])
        input_check.expect(number, prompt)
    chosen: dict[int, list[int]] = {}
    taken: set[int] = set()
    while answers.open:
        for number, (tokens, finished, reason) in answers.step(chosen).items():
            if number in taken:
                counts["goes on after a preemption"] += 1
                taken.discard(number)
            elif chosen.get(number):
                count_places(counts, len(prompts[number]) + len(written[number]), chosen[number], tokens, reason)
            written[number] += tokens
            if not finished and written[number] != reference[number][:len(written[number])]:
                answers.close(number)
        input_check.after_step()
        ready = [number for number in answers.open if written[number] and number not in taken]
        chosen = {number: make_draft(reference[number], len(written[number]), drafts, rng, words)
                  for number in ready if rng.random() < 0.5}
        if take_out and chosen and rng.random() < 0.2:
            number = rng.choice(sorted(chosen))
            answers.preempt(number)
            taken.add(number)
            take_out -= 1
        if not chosen and ready and not taken:
            number = rng.choice(ready)
            chosen[number] = make_draft(reference[number], len(written[number]), drafts, rng, words)
        for number in answers.open:
            input_check.expect(number, prompts[number] + written[number] + (chosen.get(number, []) if number not in taken else []))
    record.answers["open", drafts] = written
    record.inputs["open", drafts] = (input_check.compared - compared, input_check.wrong - wrong)


def today_trial(record: Record, check: str, verify: Callable, read_inputs: Callable, drafts: int, seed: int, words: int) -> None:
    """A check that is a new request each time. verify gets (context, drafts, tokens left) for each answer and gives its new
    tokens and whether it ended. read_inputs gives, for each request of the last call in its order, the first place and the
    tokens that the worker read."""
    rng = random.Random(f"today {drafts} {seed}")  # the same drafts for each check of this kind
    prompts, reference = record.prompts, record.reference
    written: list[list[int]] = [[] for _ in prompts]
    is_open = set(range(len(prompts)))
    counts = record.places.setdefault(check, Counter())
    compared = wrong = 0
    while is_open:
        chosen = [number for number in sorted(is_open) if rng.random() < 0.5] or [min(is_open)]
        requests = [(prompts[n] + written[n], make_draft(reference[n], len(written[n]), drafts, rng, words),
                     record.limits[n] - len(written[n])) for n in chosen]
        results = verify(requests)
        for (context, draft, _), (first, tokens) in zip(requests, read_inputs(), strict=True):
            compared += 1
            wrong += tokens != (context + draft)[first:]
        for number, (context, draft, left), (tokens, ended) in zip(chosen, requests, results, strict=True):
            reason = "stop" if ended else "length" if len(tokens) >= left else None
            count_places(counts, len(context), draft, tokens, reason)
            written[number] += tokens
            if reason or written[number] != reference[number][:len(written[number])]:
                is_open.remove(number)
    record.answers[check, drafts] = written
    record.inputs[check, drafts] = (compared, wrong)


def write_references(record: Record, write: Callable[[list[list[int]], list[int]], list[list[int]]]) -> None:
    """write gets prompts and limits and gives the answers of ordinary decoding, all prompts together."""
    record.answers["reference", 0] = write(record.prompts, record.limits)
    second = []
    for start in range(0, len(record.prompts), SECOND_GROUP):
        second += write(record.prompts[start:start + SECOND_GROUP], record.limits[start:start + SECOND_GROUP])
    record.answers["second", 0] = second
