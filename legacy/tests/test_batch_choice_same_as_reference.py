"""VerificationQueue._select_knapsack returns the same requests in the same order as the plain dynamic program
below, which made the choices of the stored runs. CPU only.

    BATCH_CHOICE_CASES=200000 BATCH_CHOICE_SEED=1 pytest legacy/tests/test_batch_choice_same_as_reference.py

compares more random cases, or others. The expected choices of the small cases were found by hand.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from math import inf, nan

import pytest

from edge_specsim.verification_queue import VerificationQueue

CASES = int(os.environ.get("BATCH_CHOICE_CASES", "3000"))
SEED = int(os.environ.get("BATCH_CHOICE_SEED", "0"))


@dataclass(eq=False)
class Waiting:
    """What the solver reads of a request: its cost. `value` is what value_fn returns for it."""

    verifier_token_cost: int
    value: float


# ------------------------------------------------------------------ the reference
def tie_break_indices(candidate, incumbent):
    if not incumbent:
        return True
    return tuple(candidate) < tuple(incumbent)


def reference(eligible, max_batch_size, verify_token_budget, value_fn, tie_break=tie_break_indices):
    """The earlier function, line by line. Do not make it faster."""
    capped_budget = max(1, verify_token_budget)
    max_items = max(1, max_batch_size)
    dp = [[(-inf, []) for _ in range(capped_budget + 1)] for _ in range(max_items + 1)]
    dp[0][0] = (0.0, [])
    for index, request in enumerate(eligible):
        value = value_fn(request)
        cost = request.verifier_token_cost
        next_dp = [row[:] for row in dp]
        for item_count in range(max_items - 1, -1, -1):
            for used_budget in range(capped_budget - cost + 1):
                current_value, current_items = dp[item_count][used_budget]
                if current_value == -inf:
                    continue
                new_value = current_value + value
                new_budget = used_budget + cost
                existing_value, existing_items = next_dp[item_count + 1][new_budget]
                candidate_items = current_items + [index]
                if new_value > existing_value or (
                    new_value == existing_value and tie_break(candidate_items, existing_items)
                ):
                    next_dp[item_count + 1][new_budget] = (new_value, candidate_items)
        dp = next_dp

    best_value = -inf
    best_indices = []
    for item_count in range(max_items + 1):
        for used_budget in range(capped_budget + 1):
            value, indices = dp[item_count][used_budget]
            if value == -inf:
                continue
            if value > best_value or (value == best_value and tie_break(indices, best_indices)):
                best_value = value
                best_indices = indices
    return [eligible[index] for index in best_indices]


def choice(solver, costs, values, max_batch_size, budget):
    """The indices that a solver returns, in its order. value_fn is called once for each request, in order."""
    requests = [Waiting(cost, value) for cost, value in zip(costs, values, strict=True)]
    asked = []

    def value_fn(request):
        asked.append(request)
        return request.value

    chosen = solver(requests, max_batch_size, budget, value_fn)
    assert [id(r) for r in asked] == [id(r) for r in requests]
    index_of = {id(r): i for i, r in enumerate(requests)}
    return [index_of[id(r)] for r in chosen]


# ------------------------------------------------------------------ cases found by hand
BIG = 2.0**53  # BIG + 1.0 is rounded to BIG
BY_HAND = {
    # name: (costs, values, largest number of requests, budget, indices)
    "no request": ([], [], 4, 10, []),
    "one request": ([3], [2.0], 4, 10, [0]),
    "one request above the budget": ([11], [2.0], 4, 10, []),
    "one request of exactly the budget": ([10], [2.0], 4, 10, [0]),
    "a negative value": ([3], [-2.0], 4, 10, []),
    "only what is above the budget is left out": ([11, 2, 12, 3], [9.0, 1.0, 9.0, 1.0], 4, 10, [1, 3]),
    "a budget of 0 counts as 1": ([1, 2], [1.0, 5.0], 4, 0, [0]),
    "a limit of 0 requests counts as 1": ([1, 1], [1.0, 5.0], 0, 10, [1]),
    # {0, 3} and {1, 2} have 4 positions and the value 5. {1, 2} is formed first, so the later one must win.
    "a tie in one cell, the later one wins": ([1, 2, 2, 3], [1.0, 2.0, 3.0, 4.0], 2, 4, [0, 3]),
    # {0} and {1} have 2 positions and the value 3. {0} is formed first and must stay.
    "a tie in one cell, the first one stays": ([2, 2], [3.0, 3.0], 1, 2, [0]),
    # {2} has the value 3, and so has {0, 1}, with more requests and more positions.
    "a tie between numbers of requests, more win": ([2, 2, 3], [1.0, 2.0, 3.0], 2, 4, [0, 1]),
    # {0} has the value 3, and so has {1, 2}.
    "a tie between numbers of requests, fewer win": ([3, 2, 2], [3.0, 1.0, 2.0], 2, 4, [0]),
    # {0} and {0, 1} have the value 3. The shorter list is the smaller one.
    "a tie of a list with its beginning": ([1, 1], [3.0, 0.0], 2, 4, [0]),
    # {1} and {0, 1} have the value 3. The list that starts with 0 is the smaller one.
    "a value of 0 in front": ([1, 1], [0.0, 3.0], 2, 4, [0, 1]),
    # The empty selection has the value 0 too, and always loses.
    "a value of 0 alone": ([1], [0.0], 2, 4, [0]),
    "a value of minus 0 alone": ([1], [-0.0], 2, 4, [0]),
    "a sum of 0": ([1, 1], [-1.0, 1.0], 1, 4, [1]),
    # {1, 2} is BIG + 1.0, rounded to BIG: a tie with {1} that the exact sums do not have.
    "a tie from rounding": ([1, 1, 1], [-1.0, BIG, 1.0], 2, 4, [1]),
    # In the order of the requests: (BIG + 1) + 1 = BIG, but 1 + 1 + BIG = BIG + 2.
    "sums in the order of the requests": ([1, 1, 1, 3], [BIG, 1.0, 1.0, BIG + 2.0], 3, 3, [3]),
    "sums in the order of the requests, the large value last": ([1, 1, 1, 3], [1.0, 1.0, BIG, BIG + 2.0], 3, 3, [0, 1, 2]),
    # One place, and the first request is worth more: the others can be left out, also the one that comes last.
    "earlier requests of the same cost are worth more": ([2, 2, 2], [3.0, 1.0, 2.0], 1, 9, [0]),
    "a later request of the same cost is worth more": ([2, 2, 2], [1.0, 2.0, 3.0], 1, 9, [2]),
    # Two places. One earlier request is worth more than the second one, and both are taken.
    "as many places as requests": ([2, 2], [3.0, 1.0], 2, 9, [0, 1]),
    # 5 positions hold two requests of cost 2. Request 2 is worth less than two earlier ones, but request 3 is not.
    "the budget and not the places is the limit": ([2, 2, 2, 2], [3.0, 2.0, 1.0, 2.5], 4, 5, [0, 3]),
    # Request 0 is worth more and costs more. {1, 2} has the value 4 and fits, {0, 1} does not fit.
    "a request of another cost is worth more": ([4, 2, 2], [3.0, 2.0, 2.0], 2, 4, [1, 2]),
    # Request 1 is worth more by one bit. That is below the margin, and the table must decide.
    "worth more by the last bit": ([2, 2], [1.0, 1.0 + 2.0**-52], 1, 9, [1]),
    "worth less by the last bit, and rounded to a tie": ([1, 1, 1], [BIG, 1.0, 1.0 - 2.0**-53], 2, 9, [0]),
    # Three earlier requests are worth more than the last one, but sums near BIG are rounded to steps of 2:
    # (1.45 + 1.5) + BIG = BIG + 2, and (1.5 + BIG) + 1.4 = BIG + 4. {0, 2, 3} has this sum too, but of the single
    # requests 0 and 1 only the better one is kept for what follows.
    "worth more, and less after rounding": ([1, 1, 1, 1], [1.45, 1.5, BIG, 1.4], 3, 9, [1, 2, 3]),
    # The same with -BIG at the end, which only makes a sum smaller. The plain sum of all values is about 4, because BIG and
    # -BIG cancel. A margin from it would be too small and would leave out request 3; the sum of the absolute values is not.
    "large values that cancel": ([1, 1, 1, 1, 1], [1.45, 1.5, BIG, 1.4, -BIG], 3, 9, [1, 2, 3]),
    # -1e-20 + 1.0 is rounded to 1.0: {0, 1} ties with {1}, and its list is the smaller one. A negative request can be chosen.
    "a negative value that rounding swallows": ([1, 1], [-1e-20, 1.0], 2, 4, [0, 1]),
    "a value of minus infinity is never taken": ([1, 1], [-inf, 1.0], 2, 4, [1]),
    "a value that is no number is never taken": ([1, 1], [nan, 1.0], 2, 4, [1]),
}


@pytest.mark.parametrize("name", BY_HAND)
def test_cases_found_by_hand(name):
    *case, expected = BY_HAND[name]
    assert choice(reference, *case) == expected
    assert choice(VerificationQueue._select_knapsack, *case) == expected


WRONG_TIE_RULES = {
    "the first one stays": lambda candidate, incumbent: False,
    "the last one wins": lambda candidate, incumbent: True,
    "the larger list wins": lambda candidate, incumbent: tuple(candidate) > tuple(incumbent),
    "fewer requests win": lambda candidate, incumbent: (len(candidate), candidate) < (len(incumbent), incumbent),
    "the empty selection wins": lambda candidate, incumbent: tuple(candidate) < tuple(incumbent),
}


@pytest.mark.parametrize("rule", WRONG_TIE_RULES)
def test_the_cases_found_by_hand_tell_a_wrong_rule_for_ties(rule):
    def wrong(*args):
        return reference(*args, tie_break=WRONG_TIE_RULES[rule])

    assert any(choice(wrong, *case) != expected for *case, expected in BY_HAND.values())


# ------------------------------------------------------------------ random cases
COSTS = {
    "drafts up to 4": lambda rng: rng.randint(1, 5),
    "drafts up to 8": lambda rng: rng.randint(1, 9),
    "mostly full drafts": lambda rng: 9 if rng.random() < 0.95 else rng.randint(1, 8),
    "one position": lambda rng: 1,
}
VALUES = {
    "few whole numbers": lambda rng: float(rng.randint(1, 4)),
    "whole numbers around 0": lambda rng: float(rng.randint(-3, 3)),
    "tenths": lambda rng: rng.randint(-2, 9) / 10,  # sums that are equal on paper differ in the last bit, or not
    "all equal": lambda rng: 1.1,
    "as in a run": lambda rng: rng.uniform(1.0, 4.0) * rng.uniform(0.5, 3.0),
    "mostly negative": lambda rng: rng.uniform(-5.0, 1.0),
    "equal but for the last bits": lambda rng: 1.0 + rng.randint(-2, 2) * 2.0**-52,
    "sizes far apart": lambda rng: rng.choice((1.0, 2.0, 3.0, BIG, BIG + 2.0, -BIG, 1e-9)),
    "not finite": lambda rng: rng.choice((1.0, 2.0, 0.0, inf, -inf, nan)),
}


def random_case(rng):
    """(names of the kinds, costs, values, largest number of requests, budget)."""
    cost_kind, value_kind = rng.choice(list(COSTS)), rng.choice(list(VALUES))
    size = rng.random()
    if size < 0.02:  # the limits of the runs, with up to 128 clients
        waiting, places, budget = rng.randint(1, 128), 32, 100
    elif size < 0.05:  # the same after some requests are placed
        waiting, places, budget = rng.randint(1, 100), rng.randint(1, 32), rng.randint(1, 100)
    elif size < 0.10:
        waiting, places, budget = 1, rng.randint(0, 3), rng.randint(0, 10)
    else:
        waiting, places, budget = rng.randint(0, 12), rng.randint(0, 6), rng.randint(0, 24)
    costs = [COSTS[cost_kind](rng) for _ in range(waiting)]
    if rng.random() < 0.2:  # some do not fit at all
        costs = [budget + rng.randint(1, 5) if rng.random() < 0.3 else cost for cost in costs]
    return (cost_kind, value_kind), costs, [VALUES[value_kind](rng) for _ in range(waiting)], places, budget


def test_random_cases():
    rng = random.Random(SEED)
    ties = seen_empty = above = at_the_limits = 0
    for number in range(CASES):
        kinds, *case = random_case(rng)
        costs, _, places, budget = case
        expected = choice(reference, *case)
        assert choice(VerificationQueue._select_knapsack, *case) == expected, (number, kinds, case)
        # A tie decides the case if the rule that keeps the first one gives another choice.
        ties += choice(lambda *a: reference(*a, tie_break=lambda new, old: not old), *case) != expected
        seen_empty += not expected
        above += any(cost > max(1, budget) for cost in costs)
        at_the_limits += (places, budget) == (32, 100)
    print(f"\n{CASES} cases from seed {SEED}, none differs. A tie decides {ties}, {seen_empty} have an empty choice, "
          f"{above} a request above the budget, {at_the_limits} the limits of the runs")
    assert min(ties, seen_empty, above, at_the_limits) >= CASES // 100
