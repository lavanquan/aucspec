"""The open check against ordinary decoding of an untouched engine. The stand-in model turns each wrong input, block or
place into other tokens."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from s19_tools import (KIT_DIR, MODELS, altered, altered_function, another, answers, drafted, engine, free_blocks, model_of,  # noqa: F401
                       open_answer, ordinary, prompts, stand_in)
from vllm.v1.core.sched.scheduler import Scheduler

REPAIR_1_OUT = ("        add_unseen_tokens(self.runner, output)\n", "")
REPAIR_2_OUT = ("        place_drafts(self.runner, output, absent)\n", "")


# ---- same tokens as ordinary decoding ----

def random_trial(module, count=8, steps=200, most=12, seed=3, **more):
    """Answers with other tokens than ordinary decoding, wrong inputs, compared inputs, and checks that gave another number
    of tokens than the right drafts and one more."""
    found = answers(module, **more)
    check = module.InputCheck(found)
    rng = np.random.default_rng(seed)
    asked = prompts(count, seed=seed)
    truth = [ordinary(prompt, 2700) for prompt in asked]
    written = [[] for _ in asked]
    for i, prompt in enumerate(asked):
        found.ask(i, prompt, 2700, ignore_eos=True)
        check.expect(i, prompt)
    chosen, wanted, other = {}, {}, 0
    for _ in range(steps + 1):
        for i, (tokens, _, _) in found.step(chosen).items():
            written[i] += tokens
            other += len(tokens) != wanted.get(i, 1)
        check.after_step()
        chosen = {}
        for i in np.flatnonzero(rng.random(count) < 0.5).tolist() or [0]:
            size = int(rng.integers(0, most + 1))
            right = int(rng.integers(0, size + 1))
            chosen[i], wanted[i] = drafted(truth[i], len(written[i]), size, right), right + 1
            check.expect(i, asked[i] + written[i] + chosen[i])
    wrong = sum(tokens != truth[i][:len(tokens)] for i, tokens in enumerate(written))
    assert min(map(len, written)) > steps / 4
    return wrong, check.wrong, check.compared, other


def test_the_tokens_are_those_of_ordinary_decoding_and_every_input_is_right():
    wrong, inputs, compared, other = random_trial(open_answer)
    assert (wrong, inputs, other) == (0, 0, 0)
    assert compared > 700


@pytest.mark.parametrize("left_out", [[REPAIR_1_OUT], [REPAIR_1_OUT, REPAIR_2_OUT]], ids=["1", "both"])
def test_without_repair_1_the_tokens_are_wrong_and_no_error_is_raised(left_out):
    wrong, inputs, _, other = random_trial(altered(open_answer, *left_out))
    print(f"wrong answers {wrong} of 8, wrong inputs {inputs}, checks with another number of tokens {other}")
    assert wrong > 0 and inputs > 0


def test_without_repair_2_the_inputs_are_wrong_the_drafts_are_lost_and_no_error_is_raised():
    """The engine takes the drafts that it compares from the input, i.e., from what an earlier step left in the row. It
    still gives the best token at each place, so the text stays right, but the drafts do not count."""
    wrong, inputs, compared, other = random_trial(altered(open_answer, REPAIR_2_OUT))
    print(f"wrong answers {wrong} of 8, wrong inputs {inputs} of {compared}, checks with another number of tokens {other}")
    assert inputs > 100 and other > 100


def test_a_record_that_is_no_part_of_what_the_worker_receives_gives_wrong_tokens():
    module = altered(open_answer, ("            record.unseen = ", "            OWN[id(record)] = "),
                     ('getattr(record, "unseen", None)', "OWN.get(id(record))"),
                     ("NEAR_THE_END = 40 ", "OWN: dict = {}\nNEAR_THE_END = 40 "))
    wrong, inputs, _, _ = random_trial(module)
    print(f"wrong answers {wrong} of 8, wrong inputs {inputs}")
    assert wrong > 0 and inputs > 0


def test_the_record_can_be_pickled_with_what_was_added():
    from vllm.v1.core.sched.output import CachedRequestData

    record = CachedRequestData("a", False, [1], ([2],), 3)
    record.known, record.unseen = 4, [5, 6]
    again = pickle.loads(pickle.dumps(record))
    assert (again.known, again.unseen) == (4, [5, 6])


# ---- the border of a cache block ----

TOO_HIGH = ("    def _free_request(self", """    def update_from_output(self, scheduler_output, model_runner_output):
        done = super().update_from_output(scheduler_output, model_runner_output)
        for name, drafts in scheduler_output.scheduled_spec_decode_tokens.items():
            request = self.requests.get(name)
            if request and request.num_tokens < scheduler_output.LENGTHS[name] + len(drafts) + 1:
                request.num_computed_tokens += 1
        return done

    def _free_request(self""")
LENGTHS = ("        self.released.clear()\n", """        self.released.clear()
        output.LENGTHS = {name: self.requests[name].num_tokens for name in output.num_scheduled_tokens}
""")


def border_trial(module):
    """The prompt has 100 tokens and its first answer token stands at place 100. Blocks end at 111 and 127."""
    found = answers(module)
    prompt = prompts(1, 100, seed=11)[0]
    truth = ordinary(prompt, 200)
    wrong = []
    for refused in (101, 111, 112, 113, None):
        found.ask("x", prompt, 200, ignore_eos=True)
        written = found.step({})["x"][0]
        drafts = drafted(truth, 1, 13, 13 if refused is None else refused - 101)
        tokens = found.step({"x": drafts})["x"][0]
        assert len(tokens) == (14 if refused is None else refused - 100)
        written += tokens
        while len(written) < 60:
            written += found.step({"x": drafted(truth, len(written), 4, len(written) % 5)})["x"][0]
        wrong += [refused] * (written != truth[:len(written)])
        found.close("x")
    return wrong


def test_a_refusal_around_the_border_of_a_block():
    assert border_trial(open_answer) == []


def test_a_computed_place_too_many_is_found():
    module = altered(open_answer, TOO_HIGH, LENGTHS)
    try:
        wrong = border_trial(module)
    except (AssertionError, IndexError, RuntimeError, ValueError) as exc:
        print(f"stopped with {type(exc).__name__}: {exc}")
    else:
        print("wrong after a refusal at", wrong)
        assert wrong


# ---- the end ----

def end_trial():
    """Two ends inside 8 right drafts: the end token as the second of them, and 5 tokens left of 512."""
    found = answers()
    empty = free_blocks(found)
    for seed in range(100):
        prompt = prompts(1, 100, seed=seed)[0]
        truth = ordinary(prompt, 540)
        if stand_in.END_TOKEN in truth[5:300] and stand_in.END_TOKEN not in truth[:5]:
            break
    place = truth.index(stand_in.END_TOKEN)
    found.ask("x", prompt, 512)
    written = found.step({})["x"][0]
    while len(written) < place - 1:
        written += found.step({"x": drafted(truth, len(written), min(6, place - 2 - len(written)), 6)})["x"][0]
    assert len(written) == place - 1
    stopped = found.step({"x": truth[place - 1:place + 7]})["x"]
    assert found.open == [] and free_blocks(found) == empty

    found.ask("x", prompt, 512, ignore_eos=True)
    written = found.step({})["x"][0]
    while len(written) < 507:
        written += found.step({"x": drafted(truth, len(written), min(6, 506 - len(written)), 6)})["x"][0]
    limited = found.step({"x": truth[507:515]})["x"]
    assert found.open == [] and free_blocks(found) == empty
    return stopped, (truth[place - 1:place + 1], True, "stop"), limited, (truth[507:512], True, "length")


def test_an_answer_ends_inside_a_draft():
    stopped, want_stopped, limited, want_limited = end_trial()
    assert stopped == want_stopped and len(stopped[0]) == 2
    assert limited == want_limited and len(limited[0]) == 5


def test_tokens_behind_the_end_are_found(monkeypatch):
    monkeypatch.setattr(Scheduler, "update_from_output",
                        altered_function(Scheduler.update_from_output, ("del new_token_ids[num_new:]", "pass")))
    stopped, want_stopped, limited, want_limited = end_trial()
    print(f"{len(stopped[0])} tokens instead of 2, {len(limited[0])} instead of 5")
    assert stopped != want_stopped and limited != want_limited


# ---- a client leaves ----

def leaving_trial(module):
    found = answers(module)
    empty = free_blocks(found)
    asked = prompts(5, 100, seed=5)
    truth = [ordinary(prompt, 100) for prompt in asked]
    for i, prompt in enumerate(asked):
        found.ask(i, prompt, 100, ignore_eos=True)
    written = {i: tokens for i, (tokens, _, _) in found.step({}).items()}
    for _ in range(5):
        for i, (tokens, _, _) in found.step({i: [] for i in range(4)}).items():
            written[i] += tokens
    before = free_blocks(found)
    found.close(4)  # waits since the step that read its question; its 100 tokens stand in 7 blocks
    freed = free_blocks(found) - before
    left = len(found.scheduler.open_answers), found.scheduler.get_num_unfinished_requests()
    while found.open:
        for i, (tokens, _, _) in found.step({i: [] for i in found.open}).items():
            written[i] += tokens
    return freed, left, [written[i] == truth[i] for i in range(4)], empty - free_blocks(found), len(found.scheduler.open_answers)


def test_the_blocks_of_a_client_that_leaves_are_free_and_the_others_go_on():
    assert leaving_trial(open_answer) == (7, (4, 4), [True] * 4, 0, 0)


@pytest.mark.parametrize("change", [
    ("        self.open_answers.pop(request.request_id, None)\n", ""),
    ("        self.engine.abort_request([request_id]) ", "        0 "),
], ids=["kept as open", "not told to the engine"])
def test_an_answer_that_is_kept_after_its_client_left_is_found(change):
    try:
        result = leaving_trial(altered(open_answer, change))
    except (RuntimeError, KeyError) as exc:
        print(f"stopped with {type(exc).__name__}: {exc}")
    else:
        print(result)
        assert result != (7, (4, 4), [True] * 4, 0, 0)


# ---- the memory runs out ----

KEPT_DRAFTS = ("                request.spec_token_ids = []\n                self.preempted += 1",
               "                request.append_output_token_ids(request.spec_token_ids)\n                self.preempted += 1")


def small_memory_trial(module):
    """Four answers of 100 + 300 tokens need 25 blocks each. There are 75 and the one that is never used."""
    found = answers(module, num_gpu_blocks_override=76, max_model_len=1024)
    rng = np.random.default_rng(4)
    asked = prompts(4, 100, seed=6)
    truth = [ordinary(prompt, 300) for prompt in asked]
    for i, prompt in enumerate(asked):
        found.ask(i, prompt, 300, ignore_eos=True)
    written, chosen = {i: [] for i in range(4)}, {}
    for _ in range(3000):
        for i, (tokens, _, _) in found.step(chosen).items():
            written[i] += tokens
        if not found.open:
            break
        chosen = {i: drafted(truth[i] + [50] * 9, len(written[i]), 8, int(rng.integers(0, 9)))
                  for i in found.open if rng.random() < 0.7} or {found.open[0]: []}
    return [written[i] == truth[i] for i in range(4)], found.preempted


def test_all_tokens_are_right_when_the_memory_runs_out():
    right, preempted = small_memory_trial(open_answer)
    assert right == [True] * 4 and preempted > 0


def test_drafts_that_count_as_accepted_after_a_preemption_are_found():
    module = altered(open_answer, KEPT_DRAFTS)
    right, preempted = small_memory_trial(module)
    print(right, preempted)
    assert preempted > 0 and not all(right)


def preemption_trial(module):
    """Taken out at three places, the second time with drafts that were already made. Returns what the step gave that took
    it out, the tokens of the step that read it again, and whether the text is right."""
    found = answers(module)
    prompt = prompts(1, 120, seed=7)[0]
    truth = ordinary(prompt, 200)
    found.ask("x", prompt, 200, ignore_eos=True)
    written, reading = found.step({})["x"][0], []
    for place in (20, 60, 110):
        while len(written) < place:
            written += found.step({"x": drafted(truth, len(written), 8, 5)})["x"][0]
        found.preempt("x")
        nothing = found.step({"x": drafted(truth, len(written), 8, 5)} if place == 60 else {})
        tokens = found.step({})["x"][0]
        reading.append((nothing, len(tokens)))
        written += tokens
    while len(written) < 190:
        written += found.step({"x": drafted(truth, len(written), 8, 5)})["x"][0]
    return reading, written == truth[:len(written)], found.preempted


def test_an_answer_that_was_taken_out_goes_on_with_the_right_tokens():
    assert preemption_trial(open_answer) == ([({}, 1)] * 3, True, 3)


def test_drafts_that_are_kept_through_a_preemption_are_found():
    module = altered(open_answer, KEPT_DRAFTS)
    result = preemption_trial(module)
    print(result)
    assert not result[1]


# ---- the positions of a step ----

def positions(found) -> int:
    return model_of(found).positions_seen[-1]


def equal_trial(module):
    found = answers(module)
    asked = prompts(3, 100, seed=8)
    truth = [ordinary(prompt, 100) for prompt in asked]
    for i, prompt in enumerate(asked):
        found.ask(i, prompt, 100, ignore_eos=True)
    found.step({})
    for i in range(3):
        found.give(i, truth[i][:9])        # the first one stands there already and is not computed yet
    given = {i: tokens for i, (tokens, _, _) in found.step({i: [] for i in range(3)}).items()}
    of_given = positions(found)
    found.step({i: drafted(truth[i], 10, 8, 3) for i in range(3)})
    return of_given, given == {i: truth[i][9:10] for i in range(3)}, positions(found)


def test_an_equal_step_has_the_positions_of_a_check_and_gives_one_token():
    assert equal_trial(open_answer) == (27, True, 27)


def test_one_token_too_few_is_found():
    module = altered(open_answer, ("self._put(request, request.num_computed_tokens, tokens)",
                                   "self._put(request, request.num_computed_tokens, tokens[:-1])"))
    result = equal_trial(module)
    print(result)
    assert result[0] == 24


def test_only_the_released_answers_are_in_the_step():
    found = answers()
    asked = prompts(5, 100, seed=9)
    truth = [ordinary(prompt, 100) for prompt in asked]
    for i, prompt in enumerate(asked):
        found.ask(i, prompt, 100, ignore_eos=True)
    found.step({})
    assert set(found.step({1: [], 3: []})) == {1, 3} and positions(found) == 2
    got = found.step({0: drafted(truth[0], 1, 3, 3), 4: drafted(truth[4], 1, 4, 0)})
    assert positions(found) == 4 + 5
    assert got == {0: (truth[0][1:5], False, None), 4: (truth[4][1:2], False, None)}


def waiting_trial(module):
    found = answers(module)
    for i, prompt in enumerate(prompts(2, 100, seed=10)):
        found.ask(i, prompt, 400, ignore_eos=True)
    found.step({})
    return sum(1 in found.step({0: []}) for _ in range(50))


def test_an_answer_that_waits_gets_no_token():
    assert waiting_trial(open_answer) == 0


def test_the_scheduler_of_vllm_does_not_let_an_answer_wait():
    module = altered(open_answer, ("        if not self.open_answers:\n            return", "        if True:\n            return"))
    served = waiting_trial(module)
    print(f"the waiting answer got a token in {served} of 50 steps")
    assert served == 50


def test_a_new_question_beside_checks():
    found = answers()
    asked = prompts(4, 100, seed=12)
    truth = [ordinary(prompt, 100) for prompt in asked]
    for i in range(3):
        found.ask(i, asked[i], 100, ignore_eos=True)
    found.step({})
    found.ask(3, asked[3], 100, ignore_eos=True)
    got = found.step({i: drafted(truth[i], 1, 8, right) for i, right in enumerate((0, 5, 8))})
    assert got == {0: (truth[0][1:2], False, None), 1: (truth[1][1:7], False, None), 2: (truth[2][1:10], False, None),
                   3: (truth[3][:1], False, None)}
    assert positions(found) == 3 * 9 + 100


def test_a_long_prompt_is_read_in_parts_beside_checks_and_waiting_answers():
    found = answers(max_num_batched_tokens=128, max_num_seqs=8)
    asked = [prompts(1, 100, seed=13)[0], prompts(1, 100, seed=14)[0], prompts(1, 400, seed=15)[0]]
    truth = [ordinary(prompt, 60) for prompt in asked]
    written = {0: [], 1: [], 2: []}
    found.ask(0, asked[0], 60, ignore_eos=True)
    found.ask(1, asked[1], 60, ignore_eos=True)
    for _ in range(2):  # 128 positions are too few for both prompts, and the second one is read on without being released
        for i, (tokens, _, _) in found.step({}).items():
            written[i] += tokens
    assert [len(written[i]) for i in range(3)] == [1, 1, 0]
    found.ask(2, asked[2], 60, ignore_eos=True)
    while found.open:
        for i, (tokens, _, _) in found.step({i: drafted(truth[i] + [50] * 9, len(written[i]), 5, 3)
                                             for i in found.open if written[i]}).items():
            written[i] += tokens
    assert [written[i] for i in range(3)] == truth


def test_waiting_answers_count_for_the_places_of_the_engine():
    found = answers(max_num_seqs=3)
    asked = prompts(4, 100, seed=16)
    for i, prompt in enumerate(asked):
        found.ask(i, prompt, 5, ignore_eos=True)
    assert set(found.step({})) == {0, 1, 2}
    assert set(found.step({0: []})) == {0}
    found.close(1)
    assert set(found.step({0: []})) == {0, 3}


# ---- changes of known tokens ----

def following_trial(module, g=8, rounds=40):
    """A draft model follows the text of the target. Returns the rounds with other drafts than new requests with the same
    contexts have, and the wrong inputs."""
    differs = 9
    found = answers(module, differs=differs, compare=False, gpu_memory_utilization=0.3)
    check = module.InputCheck(found)
    rng = np.random.default_rng(17)
    asked = prompts(3, 100, seed=17)
    truth = [ordinary(prompt, 700) for prompt in asked]
    have, other = [1] * 3, 0
    for i, prompt in enumerate(asked):
        found.ask(i, prompt + truth[i][:1], 700, ignore_eos=True, text=False)
        check.expect(i, prompt + truth[i][:1])
    for number in range(rounds):
        drafts = [[] for _ in asked]
        for place in range(g):
            if place or number:
                for i, prompt in enumerate(asked):
                    check.expect(i, prompt + truth[i][:have[i]] + drafts[i])
            for i, (tokens, _, _) in found.step({i: [] for i in range(3)} if place or number else {}).items():
                drafts[i] += tokens
            check.after_step()
        for i, prompt in enumerate(asked):
            other += drafts[i] != ordinary(prompt + truth[i][:have[i]], g, differs=differs)
            right = next((k for k in range(g) if drafts[i][k] != truth[i][have[i] + k]), g)
            have[i] += min(right, int(rng.integers(0, g + 1))) + 1 if number % 2 else right + 1
            have[i] += 3 * (number % 5 == 4)  # the text went on without the draft model
            found.follow(i, prompt + truth[i][:have[i]])
    return other, check.wrong


def test_the_draft_model_follows_the_text():
    assert following_trial(open_answer) == (0, 0)


@pytest.mark.parametrize("change", [
    ("        self._put(request, common, tokens[common:])\n", "        self._put(request, len(old), tokens[len(old):])\n"),
    ("min(request.num_computed_tokens, common, request.num_tokens - 1)", "min(request.num_computed_tokens, request.num_tokens - 1)"),
], ids=["nothing cut", "cut without the computed places"])
def test_a_draft_model_that_does_not_follow_is_found(change):
    try:
        other, wrong = following_trial(altered(open_answer, change))
    except (AssertionError, IndexError, ValueError) as exc:
        print(f"stopped with {type(exc).__name__}: {exc}")
    else:
        print(f"{other} rounds with other drafts, {wrong} wrong inputs")
        assert other > 0 and wrong > 0


def turning_back_trial(module):
    """With prefix cache: an answer goes back, reads wrong tokens as its own, and goes back again. Then a new question
    with the same text must find nothing wrong in the cache."""
    found = answers(module)
    prompt = prompts(1, 100, seed=18)[0]
    truth = ordinary(prompt, 200)
    found.ask("x", prompt, 200, ignore_eos=True)
    found.step({})
    right = True
    for have in (30, 25, 70, 41, 90):
        found.follow("x", prompt + truth[:have])
        right &= found.step({"x": []})["x"][0] == truth[have:have + 1]
        found.follow("x", prompt + truth[:have - 5] + [another(t) for t in truth[have - 5:have + 30]])
        found.step({"x": []})
        found.follow("x", prompt + truth[:have])
        right &= found.step({"x": truth[have:have + 6]})["x"][0] == truth[have:have + 7]
    found.follow("x", prompt + truth[:33])
    found.step({"x": []})
    found.ask("y", prompt + truth[:120], 50, ignore_eos=True)
    return right and found.step({})["y"][0] == truth[120:121]


def test_an_answer_can_turn_back_in_an_engine_with_prefix_cache():
    assert turning_back_trial(open_answer)


def test_blocks_that_stay_in_the_cache_under_old_tokens_are_found():
    module = altered(open_answer, ("            self._forget_blocks(request, old)\n", "            pass\n"))
    try:
        assert not turning_back_trial(module)
    except AssertionError as exc:
        print(f"stopped with an assertion of the engine: {exc}")


def refused_trial(module):
    """The answer y reads the tokens of x from the prefix cache, so x cannot turn back. Afterwards both go on as if nothing
    had been asked."""
    found = answers(module)
    prompt = prompts(1, 100, seed=23)[0]
    truth = ordinary(prompt, 200)
    found.ask("x", prompt, 200, ignore_eos=True)
    found.step({})
    found.follow("x", prompt + truth[:60])
    found.step({"x": []})
    found.ask("y", prompt + truth[:60], 100, ignore_eos=True)
    found.step({})
    request, manager = found._request("x"), found.scheduler.kv_cache_manager

    def state():
        return (list(request._all_token_ids), list(request._output_token_ids), request.num_computed_tokens, dict(found.scheduler.open_answers),
                list(manager.req_to_block_hashes[request.request_id]),
                [dict(one.num_cached_block) for one in manager.coordinator.single_type_managers], len(manager.block_pool.cached_block_hash_to_block))
    before = state()
    with pytest.raises(RuntimeError, match="another request uses a block"):
        found.follow("x", prompt + truth[:5] + [another(t) for t in truth[5:40]])
    same = state() == before
    right = found.step({"x": truth[61:66], "y": truth[61:66]})
    print(f"same state {same}, tokens {right}")
    return same and right["x"][0] == right["y"][0] == truth[61:67]


def test_a_refused_change_leaves_both_answers_as_they_were():
    assert refused_trial(open_answer)
    check = """        if any(block.ref_cnt > 1 for _, blocks in old for block in blocks):
            raise RuntimeError("another request uses a block that would change")
"""
    late = altered(open_answer, (check, ""), ("            self._forget_blocks(request, old)\n", check.replace("        if", "            if", 1).replace(
        "            raise", "                raise") + "            self._forget_blocks(request, old)\n"))
    assert not refused_trial(late)


def check_give_twice(module):
    found = answers(module)
    prompt = prompts(1, 100, seed=24)[0]
    truth = ordinary(prompt, 60)
    found.ask("x", prompt, 60, ignore_eos=True)
    found.step({})
    for count in (1, 5):  # one token leaves no trace in the numbers of the engine
        have = len(found._request("x")._output_token_ids)
        found.give("x", truth[have - 1:have - 1 + count])
        with pytest.raises(RuntimeError, match="no step has read yet"):
            found.give("x", truth[have:have + 2])
        assert found.step({"x": []})["x"][0] == truth[have - 1 + count:have + count]
    have = len(found._request("x")._output_token_ids)
    found.follow("x", prompt + truth[:have - 4])
    found.follow("x", prompt + truth[:have])
    with pytest.raises(RuntimeError, match="no step has read yet"):
        found.give("x", truth[have:have + 2])
    found.close("x")
    found.ask("x", prompt, 60, ignore_eos=True)  # the name is free again, also behind a give without a step
    found.step({})
    found.give("x", truth[:3])
    found.close("x")
    assert not found.given
    found.ask("x", prompt, 60, ignore_eos=True)
    found.step({})
    found.give("x", truth[:3])
    assert found.step({"x": []})["x"][0] == truth[3:4]


def test_tokens_that_no_step_has_read_are_not_replaced():
    check_give_twice(open_answer)
    whole = "if name in self.given or request.num_computed_tokens < request.num_tokens - 1:"
    for other in ("if False:", "if name in self.given:", "if request.num_computed_tokens < request.num_tokens - 1:"):
        with pytest.raises((AssertionError, pytest.fail.Exception)):
            check_give_twice(altered(open_answer, (whole, other)))
    with pytest.raises(AssertionError):
        check_give_twice(altered(open_answer, ("        self.given.discard(name)\n", "")))


def test_the_first_difference_is_found_wherever_it_is():
    found = answers()
    prompt = prompts(1, 100, seed=19)[0]
    truth = ordinary(prompt, 600)
    found.ask("x", prompt, 600, ignore_eos=True)
    found.step({})
    text = prompt + truth[:500]
    for place in (100, 101, 137, 300, 555, 559, 560, 598, 599):
        found.follow("x", text)
        found.step({"x": []})
        changed = text[:place] + [another(text[place])] + text[place + 1:]
        found.follow("x", changed)
        request = found._request("x")
        assert request._all_token_ids == changed and request._output_token_ids == changed[100:]
        assert request.num_computed_tokens == min(place, 599)


# ---- the engine arguments, the worker and wrong calls ----

def test_the_worker_class_must_be_named_for_this_kind_of_gpu():
    from vllm.engine.arg_utils import EngineArgs

    model = str(stand_in.model_folder(MODELS))
    arguments = open_answer.engine_arguments(dict(model=model))
    assert EngineArgs(**arguments).create_engine_config().speculative_config.method == "ngram"
    arguments = open_answer.engine_arguments(dict(model=model))
    arguments["worker_cls"] = "auto"
    with pytest.raises(NotImplementedError, match="Speculative decoding is not yet supported"):
        EngineArgs(**arguments).create_engine_config()


def test_the_names_of_the_extension_are_new_to_the_worker():
    import subprocess
    import sys

    program = ("import sys; sys.path.insert(0, sys.argv[1]); import stand_in, open_answer; "
               "from vllm.v1.worker.gpu_worker import Worker; "
               "print([n for n in dir(open_answer.OpenWorker) if not n.startswith('__') and hasattr(Worker, n)])")
    out = subprocess.run([sys.executable, "-c", program, str(KIT_DIR)], capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "[]"


def test_another_engine_in_the_process_keeps_its_functions():
    engine(open_answer)
    found = answers()
    plain = engine(None)
    worker = plain.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    assert not hasattr(worker.model_runner, "open_answers")
    assert "_update_states" not in vars(worker.model_runner)
    assert "_update_states" in vars(found.llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner)
    with pytest.raises(TypeError, match="engine_arguments"):
        open_answer.OpenAnswers(plain)


def test_ordinary_requests_run_in_the_engine_with_the_open_check():
    from vllm import SamplingParams

    found = answers()
    asked = prompts(3, 100, seed=20)
    outputs = found.llm.generate([{"prompt_token_ids": prompt} for prompt in asked],
                                 SamplingParams(temperature=0.0, max_tokens=80, ignore_eos=True), use_tqdm=False)
    assert [list(out.outputs[0].token_ids) for out in outputs] == [ordinary(prompt, 80) for prompt in asked]


def test_wrong_calls():
    found = answers()
    prompt = prompts(1, 100, seed=21)[0]
    found.ask("x", prompt, 100, ignore_eos=True)
    with pytest.raises(ValueError, match="is open"):
        found.ask("x", prompt, 100)
    with pytest.raises(RuntimeError, match="not read yet"):
        found.follow("x", prompt + [11])
    found.step({})
    with pytest.raises(RuntimeError, match="without a released answer"):
        found.step({})
    with pytest.raises(ValueError, match="at most 32"):
        found.step({"x": [11] * 33})
    with pytest.raises(KeyError):
        found.step({"y": []})
    with pytest.raises(ValueError, match="prompt cannot change"):
        found.follow("x", [another(t) for t in prompt] + [11])
    with pytest.raises(ValueError, match="at least one token"):
        found.follow("x", prompt)
    with pytest.raises(ValueError, match="no tokens"):
        found.give("x", [])
    assert len(found.step({"x": [11] * 32})["x"][0]) >= 1
    draft = answers(differs=9, compare=False, gpu_memory_utilization=0.3)
    draft.ask("x", prompt, 100, ignore_eos=True)
    draft.step({})
    with pytest.raises(ValueError, match="does not compare"):
        draft.step({"x": [11]})


def test_the_text_of_the_last_step():
    found = answers()
    prompt = prompts(1, 100, seed=22)[0]
    truth = ordinary(prompt, 20)
    found.ask("x", prompt, 20, ignore_eos=True)
    text = ""
    while found.open:
        have = len(text.split())
        found.step({"x": drafted(truth + [50] * 9, have, 4, 2)} if text else {})
        text += found.texts["x"]
    assert text.split() == [f"w{t - stand_in.FIRST_WORD}" if t >= stand_in.FIRST_WORD else "" for t in truth]
    assert math.isclose(len(text.split()), 20)
