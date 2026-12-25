"""models.target_verify_mode v1_native with requests that have no draft, alone, beside others and for a client that joins.

VLLMCandidateVerifier is the real one, with the real patch of the prefix cache. vLLM itself is a stand-in: it keeps the prompt blocks that
were computed, and gives log-probabilities only at the positions that it computed in this call, so a read of any other position fails.
"""

from __future__ import annotations

import sys
import zlib
from types import SimpleNamespace

import pytest

from test_native_tail_and_full_catalog import _Rows, _Tensors, isolated_modules, tc  # noqa: F401

TAIL, BLOCK, EOS = 9, 16, 49


def answer(ids):
    """The token that the stand-in target puts after a prompt. 49 is the end of an answer and never comes."""
    return zlib.crc32(repr(tuple(ids)).encode()) % 48


class StandIn:
    """What the verifier uses of vllm.LLM."""

    def __init__(self, **_):
        self.manager = sys.modules["vllm.v1.core.kv_cache_manager"].KVCacheManager()
        self.blocks, self.calls = set(), []

    def generate(self, prompts, sampling, use_tqdm):
        outputs, computed = [], []
        for prompt in prompts:
            ids = list(prompt["prompt_token_ids"])
            cached = 0
            while cached + BLOCK <= len(ids) and tuple(ids[:cached + BLOCK]) in self.blocks:
                cached += BLOCK
            _, kept = self.manager.get_computed_blocks(SimpleNamespace(sampling_params=sampling, num_tokens=len(ids), cached_tokens=cached))
            computed.append((len(ids), kept))
            # the row of position k is made from the output at position k - 1
            rows = _Rows([{answer(ids[:k]): 0.0} if k > kept else None for k in range(1, len(ids))])
            processor = sys.modules["vllm.v1.engine.logprobs"].LogprobsProcessor()
            processor.prompt_logprobs = [None]
            processor._update_prompt_logprobs(_Tensors(rows, rows, rows))
            self.blocks |= {tuple(ids[:end]) for end in range(BLOCK, len(ids) + 1, BLOCK)}
            token = answer(ids)
            outputs.append(SimpleNamespace(prompt_logprobs=processor.prompt_logprobs, outputs=[SimpleNamespace(token_ids=[token], logprobs=[{token: 0.0}])]))
        self.calls.append(computed)
        return outputs


@pytest.fixture
def verifier(tc, monkeypatch):  # noqa: F811
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    tokenizer = SimpleNamespace(eos_token_id=EOS, vocab_size=50, all_special_ids=[], get_vocab=lambda: {str(k): k for k in range(50)},
                                __len__=lambda self: 50, decode=lambda ids, **_: " ".join(map(str, ids)))
    monkeypatch.setattr(tc, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_, **__: tokenizer))
    monkeypatch.setattr(tc, "AutoConfig", SimpleNamespace(from_pretrained=lambda *_, **__: SimpleNamespace(vocab_size=50)))
    monkeypatch.setattr(tc, "_token_id_upper_bound", lambda _: 50)
    monkeypatch.setattr(tc, "LLM", StandIn)
    monkeypatch.setattr(tc, "SamplingParams", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(tc, "TokensPrompt", lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids})
    return tc.VLLMCandidateVerifier("model", verify_mode="v1_native", native_tail=TAIL)


def draft(client, tokens):
    from edge_specsim.models import DraftResult

    return DraftResult(client, list(tokens), [], "", 1.0, 0, distribution_payload="delta_proposal")


def right(context, length):
    """The next tokens of the target after a context."""
    out = []
    for _ in range(length):
        out.append(answer([*context, *out]))
    return out


def request(client, context, good, wrong, remaining=96):
    """A draft whose first good tokens are those of the target, and then wrong others."""
    tokens = right(context, good) + [48] * wrong
    return list(context), draft(client, tokens), remaining


CONTEXT = {client: [client] * 3 + list(range(20, 47)) for client in range(5)}    # 30 tokens


def summary(result):
    return (result.accepted_length, result.committed_token_ids, result.reached_eos, result.correction_token_id, result.bonus_token_id)


def test_a_request_without_a_draft_beside_others(verifier):
    """It gets the next token of the target. The others get what they get without it, for every number of accepted tokens."""
    others = [request(1, CONTEXT[1], 8, 0), request(2, CONTEXT[2], 3, 5), request(3, CONTEXT[3], 0, 8), request(4, CONTEXT[4], 2, 0)]
    results = verifier.verify_batch_sync([others[0], request(0, CONTEXT[0], 0, 0), *others[1:]])
    assert summary(results[1]) == (0, right(CONTEXT[0], 1), False, None, right(CONTEXT[0], 1)[0])
    assert [r.accepted_length for r in results] == [8, 0, 3, 0, 2]
    for r, client, count in zip(results, (1, 0, 2, 3, 4), (9, 1, 4, 1, 3), strict=True):
        assert r.committed_token_ids == right(CONTEXT[client], count)
    assert [len(r.acceptance_probabilities) for r in results] == [8, 0, 4, 1, 2]
    alone = verifier.verify_batch_sync(others)
    assert [summary(r) for r in alone] == [summary(r) for k, r in enumerate(results) if k != 1]
    assert len({r.target_latency_ms for r in results}) == 1 and results[0].target_latency_ms > 0.0     # the time of the batch, divided


@pytest.mark.parametrize("clients", [[0], [0, 1, 2, 3]])
def test_a_batch_without_any_draft(verifier, clients):
    results = verifier.verify_batch_sync([request(c, CONTEXT[c], 0, 0) for c in clients])
    assert [summary(r) for r in results] == [(0, right(CONTEXT[c], 1), False, None, right(CONTEXT[c], 1)[0]) for c in clients]


def test_a_last_token_without_a_draft(verifier):
    """With one token left the usual last request of an answer has no draft either."""
    result, = verifier.verify_batch_sync([request(0, CONTEXT[0], 0, 0, remaining=1)])
    assert result.committed_token_ids == right(CONTEXT[0], 1)


def test_the_positions_of_the_cache_after_a_first_request_without_a_draft(verifier):
    """A client joins without a draft and then drafts 8 tokens in each round. Its answer is that of the target alone, each round takes whole
    blocks from the cache and computes at least the last 9 positions, and no read hits a position that was not computed."""
    context, committed, rounds = CONTEXT[0], [], [(0, 0), (8, 0), (3, 5), (0, 8), (0, 0), (8, 0)]
    for good, wrong in rounds:
        have = [*context, *committed]
        result, = verifier.verify_batch_sync([request(0, have, good, wrong), ])
        assert (result.accepted_length, len(result.committed_token_ids)) == (good, good + 1)
        committed += result.committed_token_ids
    assert committed == right(context, len(committed)) and len(committed) == 25
    calls = [call for call, in verifier.llm.calls]
    assert [length for length, _ in calls] == [30, 39, 48, 52, 45, 54]     # context, committed tokens and draft
    assert [kept for _, kept in calls] == [0, 16, 32, 32, 32, 32]
    assert all(kept % BLOCK == 0 and length - kept >= TAIL for length, kept in calls)


def test_the_stand_in_finds_a_short_tail(tc, verifier):  # noqa: F811
    """With a tail of 9 a draft of 12 tokens reads positions that were not computed: the stand-in lets such a read fail."""
    with pytest.raises(RuntimeError, match="did not return prompt logprobs for a candidate position"):
        verifier.verify_batch_sync([request(0, CONTEXT[0], 12, 0)])
