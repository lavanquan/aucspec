"""Tests of the head, the states of the target, the ordinary draft model in the same loop, and the capture. Small random models, no GPU.

Where a test compares two ways to compute the same thing, a wrong copy is also given to the comparison, and it must fail."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import s22_common as s22  # noqa: E402,F401
import stand_in  # noqa: E402,F401  (makes vLLM importable without a GPU)
import torch  # noqa: E402

import head_model as hm  # noqa: E402
import replay_heads  # noqa: E402
import stand_in_heads  # noqa: E402
import target_states  # noqa: E402

SHAPE = hm.Shape(hidden=64, heads=4, kv_heads=2, inner=96, vocabulary=300, draft_vocabulary=150, theta=1e6, eps=1e-6)


def rejects(check, *arguments) -> None:
    with pytest.raises(AssertionError) as caught:
        check(*arguments)
    print(f"must fail, and failed: {' '.join(str(caught.value).split())[:200]}")


def numbers(seed: int, *size: int) -> torch.Tensor:
    return torch.randn(size, generator=torch.Generator().manual_seed(seed))


def words(seed: int, count: int) -> list[int]:
    return torch.randint(0, SHAPE.vocabulary, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


@pytest.fixture(scope="module")
def head() -> hm.Head:
    return hm.Head(SHAPE, hm.random_tensors(SHAPE, 3), numbers(4, SHAPE.vocabulary, SHAPE.hidden), torch.float32, "cpu")


# ---- the head ----

def test_layers():
    assert [hm.layers_read(n) for n in (28, 48, 64)] == [(2, 14, 25), (2, 24, 45), (2, 32, 61)]
    states = {i: torch.full((1, 2), float(i)) for i in range(28)}
    for version, layers in (("right", (2, 14, 25)), ("layers_lower", (1, 13, 24)), ("layers_higher", (3, 15, 26))):
        assert hm.feature_input(states, 28, version)[0, ::2].tolist() == list(layers)


def logits_of(head, states, text, starts, count, version="right") -> tuple[torch.Tensor, list[list[int]]]:
    seen: list[torch.Tensor] = []
    drafts = hm.replay(head, states, text, starts, count, version, seen.append)
    return torch.stack(seen, 1), drafts


def test_a_chain_sees_nothing_behind_its_start(head):
    text, states = words(1, 40), numbers(2, 40, 192)
    logits, drafts = logits_of(head, states, text, [2, 9, 25], 6)
    for row, start in enumerate((2, 9, 25)):
        later = states.clone()
        later[start - 1:] = 7.0                              # the state at start - 1 needs the token at start - 1 in the target: not known yet
        changed, same = logits_of(head, later, text[:start] + words(9, 40 - start), [start], 6)
        assert same[0] == drafts[row] and torch.allclose(changed[0], logits[row], atol=1e-5)
        earlier = states.clone()
        earlier[start - 2] += 1.0                            # the last state that it does see
        assert not torch.allclose(logits_of(head, earlier, text, [start], 6)[0][0], logits[row], atol=1e-2)


def test_starts_together_or_alone(head):
    text, states = words(1, 30), numbers(2, 30, 192)
    together, _ = logits_of(head, states, text, list(range(2, 31)), 5)
    for row, start in enumerate(range(2, 31)):
        assert torch.allclose(logits_of(head, states, text, [start], 5)[0][0], together[row], atol=1e-5)
    with pytest.raises(ValueError):
        hm.replay(head, states, text, [1])


def in_rounds(head, cache, text, states, stops, count):
    """The answers read in rounds. stops: for each round and row the places read then, i.e. start - 1. Returns round -> drafts and logits."""
    found, before = [], [0] * len(stops[0])
    cache.read = list(before)
    for round_ in stops:
        rows = list(range(len(round_)))
        cache.first_pass(rows, torch.cat([states[r][before[r]:round_[r]] for r in rows]), [text[r][before[r] + 1:round_[r] + 1] for r in rows])
        logits = [head.logits(cache.output)]
        found.append((cache.further_steps(count), logits[0], head.logits(cache.output)))
        before = list(round_)
    return found


def check_rounds(head, cache, wrong: int = 0) -> None:
    text, states = [words(10 + r, 60) for r in range(5)], [numbers(20 + r, 60, 192) for r in range(5)]
    stops = [[7, 12, 3, 20, 9], [8, 21, 5, 23, 10], [17, 22, 6, 32, 13], [20, 23, 15, 33, 22]]     # 1 to 13 new places
    for round_, (drafts, first, last) in zip(stops, in_rounds(head, cache, text, states, stops, 9)):
        for row, read in enumerate(round_):
            logits, chain = logits_of(head, states[row], text[row], [read + 1 + wrong], 9)
            assert drafts[row] == chain[0]
            assert torch.allclose(first[row], logits[0, 0], atol=1e-4) and torch.allclose(last[row], logits[0, -1], atol=1e-4)


def test_rounds_of_a_batch_are_the_chains_of_the_replay(head):
    """Also with drafts of earlier rounds and padding left in the cache."""
    check_rounds(head, hm.HeadCache(head, 5, 64))
    rejects(check_rounds, head, hm.HeadCache(head, 5, 64), 1)

    class Short(hm.HeadCache):                               # keeps the drafts of the last round as if they were read
        def further_steps(self, count):
            found = super().further_steps(count)
            self.read = [n + 1 for n in self.read]
            return found
    rejects(check_rounds, head, Short(head, 5, 80))


def check_work(head, cache) -> None:
    """What a round computes: keys of the new places, everything else once for each answer, and the cache is read where it lies."""
    calls: dict[str, list[int]] = {}
    looked = []

    class Counted(hm.Head):
        def __init__(self):
            self.__dict__.update(head.__dict__)

        def key_value(self, x, places):
            calls.setdefault("keys", []).append(x.shape[:-1].numel())
            return super().key_value(x, places)

        def query(self, x, places):
            calls.setdefault("queries", []).append(x.shape[:-1].numel())
            return super().query(x, places)

        def finish(self, feature, attended, version="right"):
            calls.setdefault("outputs", []).append(feature.shape[:-1].numel())
            return super().finish(feature, attended, version)
    attention = torch.nn.functional.scaled_dot_product_attention

    def noted(q, k, v, **more):
        looked.append((k.untyped_storage().data_ptr(), v.untyped_storage().data_ptr(), k.shape[1]))
        return attention(q, k, v, **more)
    cache.head = Counted()
    cache.read = [0, 9, 4, 5, 0]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.nn.functional, "scaled_dot_product_attention", noted)
        cache.first_pass([1, 2, 3], numbers(5, 17, 192), [words(1, 13), words(2, 1), words(3, 3)])
        cache.further_steps(3)
    assert calls == {"keys": [17, 3, 3], "queries": [3, 3, 3], "outputs": [3, 3, 3]}, calls
    where = cache.k.untyped_storage().data_ptr(), cache.v.untyped_storage().data_ptr(), SHAPE.kv_heads
    assert looked == [where] * 3, "keys or values were copied"
    assert cache.read == [0, 22, 5, 8, 0]


def test_a_round_has_no_padding_and_no_copies(head):
    check_work(head, hm.HeadCache(head, 5, 64))

    class Copies(hm.HeadCache):
        def _look(self, *args):
            self.keys = self.keys.clone()
            return super()._look(*args)

    class Everything(hm.HeadCache):
        def _look(self, feature, x, places, longest):
            self.head.query(torch.cat((x, x)), torch.cat((places, places)))
            return super()._look(feature, x, places, longest)
    for wrong in (Copies, Everything):
        rejects(check_work, head, wrong(head, 5, 64))


def test_only_rows_next_to_each_other(head):
    cache = hm.HeadCache(head, 4, 16)
    for rows in ([0, 2], [1, 0], [1, 1]):
        with pytest.raises(ValueError, match="next to each other"):
            cache.first_pass(rows, numbers(1, 2, 192), [[1], [2]])


def test_a_cache_without_room_or_with_other_counts_stops(head):
    cache = hm.HeadCache(head, 1, 8)
    with pytest.raises(ValueError, match="room"):
        cache.first_pass([0], numbers(1, 9, 192), [words(1, 9)])
    with pytest.raises(ValueError, match="fit"):
        cache.first_pass([0], numbers(1, 4, 192), [words(1, 3)])
    cache.first_pass([0], numbers(1, 7, 192), [words(1, 7)])
    with pytest.raises(ValueError, match="room"):
        cache.further_steps(3)


def test_files_of_a_head(tmp_path):
    folder = stand_in_heads.head_folder("7b_a", 300)
    tensors, shape, report = hm.read_head(folder)
    assert shape == SHAPE and hm.is_right(report)
    cases = {"unused": {**tensors, "embed_tokens.weight": torch.zeros(2)}, "missing": {k: v for k, v in tensors.items() if k != "fc.weight"},
             "shapes_fit": {**tensors, "norm.weight": torch.zeros(3)}, "map_fits": {**tensors, "d2t": tensors["d2t"] + 1}}
    for name, changed in cases.items():
        report = hm.inspect(changed, shape)
        assert not hm.is_right(report) and bool(report[name]) == (name in ("unused", "missing")), name
    config = json.loads((folder / "config.json").read_text())
    for change in ({"num_hidden_layers": 2}, {"rope_scaling": {"factor": 2}}, {"num_key_value_heads": 3}, {"attention_bias": True}):
        with pytest.raises(ValueError):
            hm.Shape.of({**config, **change})


# ---- the states of the target ----

@pytest.mark.parametrize("parts", [1, 2])
def test_states_are_the_inputs_of_the_layers(parts):
    from transformers import AutoModelForCausalLM

    folder = stand_in_heads.small_model("target", stand_in_heads.LAYERS, 1)
    texts = [[t % 300 for t in words(30 + i, n)] for i, n in enumerate((17, 40, 5))]
    keep = [(2, 4, 5), (1, 2, 3, 4, 5, 6), (0, 7)]
    found = target_states.text_states(folder, texts, keep, "cpu", torch.float32, parts)
    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    entered: dict[int, torch.Tensor] = {}
    for number, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(lambda _, args, kwargs, n=number: entered.update(
            {n: (args[0] if args else kwargs["hidden_states"])[0].clone()}), with_kwargs=True)
    for text, wanted, one in zip(texts, keep, found):
        with torch.inference_mode():
            logits = model(torch.tensor([text])).logits[0]
        assert sorted(one.states) == sorted(wanted)
        for layer in wanted:
            assert torch.allclose(one.states[layer], entered[layer], atol=1e-5)
            assert all(not torch.allclose(one.states[layer], other, atol=1e-3) for n, other in entered.items() if n != layer)
        assert one.best == logits.argmax(-1).tolist()
        gap = logits.max(-1).values[:-1] - logits[torch.arange(len(text) - 1), torch.tensor(text[1:])]
        assert torch.allclose(torch.tensor(one.gap), gap, atol=1e-4)


# ---- the ordinary draft model ----

def check_ordinary(drafter) -> None:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(stand_in_heads.small_model("draft", 2, 2), torch_dtype=torch.float32).eval()
    text, starts = words(50, 30), [2, 3, 11, 30]
    found = hm.chains(drafter(model), text, starts, 8)
    for start, chain in zip(starts, found):
        known = text[:start]
        with torch.inference_mode():
            for token in chain:
                assert int(model(torch.tensor([known])).logits[0, -1].argmax()) == token
                known = known + [token]


def test_the_ordinary_model_drafts_as_if_alone():
    check_ordinary(replay_heads.ModelChains)

    class Late(replay_heads.ModelChains):                    # sees one token less
        def begin(self, tokens, starts):
            return super().begin(tokens, [start - 1 for start in starts])
    rejects(check_ordinary, Late)


def test_the_ordinary_model_drafts_on_a_gpu_too(monkeypatch):
    """transformers has a step for masks that it takes only on a GPU. Here it is taken on the processor."""
    import textwrap

    from transformers.models.qwen2 import modeling_qwen2 as qwen2_model

    source = textwrap.dedent(inspect.getsource(qwen2_model.Qwen2Model._update_causal_mask))
    assert source.count('["cuda", "xpu"]') == 1
    parts = dict(vars(qwen2_model))
    exec(source.replace('["cuda", "xpu"]', '["cuda", "xpu", "cpu"]'), parts)
    monkeypatch.setattr(qwen2_model.Qwen2Model, "_update_causal_mask", parts["_update_causal_mask"])
    check_ordinary(replay_heads.ModelChains)

    class TrueOrFalse(replay_heads.ModelChains):             # the mask as it was
        def _read(self, tokens, places, seen):
            there = self.cache.get_seq_length()
            return self.model(input_ids=tokens[None], position_ids=places[None], attention_mask=seen[None, None],
                              past_key_values=self.cache, use_cache=True,
                              cache_position=torch.arange(there, there + len(tokens))).logits[0]
    with pytest.raises(ValueError, match="BoolTensor"):
        check_ordinary(TrueOrFalse)


def test_the_prompts_must_be_those_of_the_recorded_run():
    answers = [s22.Answer(0, 3, (7, 8)), s22.Answer(1, 2, (9,))]
    assert replay_heads.texts_of(answers, [[1, 2, 3], [4, 5]]) == [[1, 2, 3, 7, 8], [4, 5, 9]]
    for prompts in ([[1, 2, 3], [4]], [[1, 2, 3]]):
        with pytest.raises(RuntimeError):
            replay_heads.texts_of(answers, prompts)


# ---- the capture in the forward pass of vLLM ----

from vllm.model_executor.models import qwen2  # noqa: E402

ORIGINAL = qwen2.Qwen2Model.forward, qwen2.Qwen2ForCausalLM.forward
import capture  # noqa: E402
from vllm.model_executor.layers.layernorm import RMSNorm  # noqa: E402

LAYERS, WIDTH = 9, 32


class Mixing(torch.nn.Module):
    """In the place of the attention, which needs a GPU: every place looks at itself and at the one before."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(WIDTH, WIDTH)

    def forward(self, positions, hidden_states):
        return self.linear(hidden_states + torch.roll(hidden_states, 1, 0) + 0.01 * positions[:, None])


class Gated(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up, self.down = torch.nn.Linear(WIDTH, 48), torch.nn.Linear(48, WIDTH)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.up(x)))


class InPlace(RMSNorm):
    """The norm of vLLM with what its kernels do on a GPU: the sum and the result go into the memory of the inputs."""

    def __init__(self, width: int) -> None:
        super().__init__(width)
        self._forward_method = self.kernel

    def kernel(self, x, residual=None):
        found = self.forward_native(x.clone(), residual)
        if residual is None:
            return found
        x.copy_(found[0])
        residual.copy_(found[1])
        return x, residual


def bare(kind: type) -> torch.nn.Module:
    """A module of vLLM without its constructor, which needs an engine."""
    made = kind.__new__(kind)
    torch.nn.Module.__init__(made)
    return made


@pytest.fixture()
def model(monkeypatch):
    """Qwen2ForCausalLM of vLLM with its own forward passes, layers and norms."""
    one = type("One", (), {"is_first_rank": True, "is_last_rank": True, "world_size": 1})()
    monkeypatch.setattr(qwen2, "get_pp_group", lambda: one)
    torch.manual_seed(11)
    whole, inner = bare(qwen2.Qwen2ForCausalLM), bare(qwen2.Qwen2Model)
    layers = []
    for _ in range(LAYERS):
        layer = bare(qwen2.Qwen2DecoderLayer)
        layer.self_attn, layer.mlp = Mixing(), Gated()
        layer.input_layernorm, layer.post_attention_layernorm = InPlace(WIDTH), InPlace(WIDTH)
        layers.append(layer)
    inner.layers, inner.norm, inner.embed_tokens = torch.nn.ModuleList(layers), InPlace(WIDTH), torch.nn.Embedding(50, WIDTH)
    inner.start_layer, inner.end_layer, inner.do_not_compile = 0, LAYERS, True
    whole.model = inner
    return whole.eval()


def textbook(inner, tokens, positions) -> tuple[list[torch.Tensor], torch.Tensor]:
    """The input of every layer, with each norm and each sum written out."""
    x, entered = inner.embed_tokens(tokens), []

    def norm(module, y):
        return module.weight * y / (y.pow(2).mean(-1, keepdim=True) + module.variance_epsilon).sqrt()
    for layer in inner.layers:
        entered.append(x)
        x = x + layer.self_attn(positions, norm(layer.input_layernorm, x))
        x = x + layer.mlp(norm(layer.post_attention_layernorm, x))
    return entered, norm(inner.norm, x)


def check_capture(model, call, count: int) -> None:
    for seed, length in ((1, 12), (2, 12), (3, 5)):          # other tokens of the same length: a compiled part runs a second time
        tokens = torch.randint(0, 50, (length,), generator=torch.Generator().manual_seed(seed))
        positions = torch.arange(length)
        with torch.inference_mode():
            output = call(tokens, positions)
            entered, wanted = textbook(model.model, tokens, positions)
            assert torch.allclose(output, wanted, atol=1e-4)
            assert len(model.kept_states) == 3
            for kept, layer in zip(model.kept_states, hm.layers_read(count)):
                assert torch.allclose(kept, entered[layer], atol=1e-4), layer
                assert all(not torch.allclose(kept, x, atol=1e-2) for n, x in enumerate(entered) if n != layer)


def test_the_captured_states_are_the_inputs_of_the_three_layers(model, monkeypatch):
    assert ORIGINAL != (qwen2.Qwen2Model.forward, qwen2.Qwen2ForCausalLM.forward)
    check_capture(model, model.forward, LAYERS)
    tokens, positions = torch.arange(10), torch.arange(10)
    with torch.inference_mode():
        monkeypatch.setattr(qwen2.Qwen2Model, "forward", ORIGINAL[0])
        before = ORIGINAL[1](model, tokens, positions)
        monkeypatch.setattr(qwen2.Qwen2Model, "forward", capture.model_forward)
        assert torch.equal(model.forward(tokens, positions), before)       # what the engine gets has not changed
    monkeypatch.setattr(capture, "layers_read", lambda n: (3, n // 2 + 1, n - 2))
    rejects(check_capture, model, model.forward, LAYERS)


def compiled_by_vllm(model, monkeypatch) -> list[int]:
    """The way of vLLM: traced once by its wrapper, and from the second call on the compiled code runs without a look at the Python code.
    The graph then runs on the CPU. Returns the list that gets one entry for each run of the graph."""
    import torch._dynamo.config
    from vllm.compilation import decorators, wrapper
    from vllm.config import CompilationLevel

    runs: list[int] = []

    def backend(graph, _):
        def run(*args):
            runs.append(1)
            return graph(*args)
        return run
    compilation = type("Compilation", (), {"init_backend": lambda self, _: backend, "local_cache_dir": None, "use_cudagraph": True,
                                           "traced_files": set()})()
    config = type("Config", (), {"compilation_config": compilation})()
    monkeypatch.delenv("TORCHDYNAMO_DISABLE")               # stand_in.py sets both, since it has no graph to compile
    monkeypatch.setattr(torch._dynamo.config._config["disable"], "user_override", False)
    monkeypatch.setattr(wrapper, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(decorators, "start_monitoring_torch_compile", lambda _: None)
    inner = model.model
    inner.vllm_config, inner.do_not_compile = config, False
    wrapper.TorchCompileWrapperWithCustomDispatcher.__init__(
        inner, compilation_level=CompilationLevel.PIECEWISE)
    return runs


def test_the_captured_states_leave_a_compiled_model_too(model, monkeypatch):
    runs = compiled_by_vllm(model, monkeypatch)
    check_capture(model, model.forward, LAYERS)
    assert len(runs) == 3 and len(model.model.compiled_codes) == 1
    assert capture.__file__ in model.model.vllm_config.compilation_config.traced_files     # so the compile cache of another code is not used


def test_vllm_refuses_a_compiled_part_that_keeps_the_states_itself(model, monkeypatch):
    """Why the states leave the model as an output."""
    kept = {}

    def aside(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        output, kept["states"] = capture.model_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        return output
    monkeypatch.setattr(qwen2.Qwen2Model, "forward", aside)
    compiled_by_vllm(model, monkeypatch)
    with pytest.raises(RuntimeError, match="not allowed"), torch.inference_mode():
        model.model(torch.arange(5), torch.arange(5), None, None)


def check_collector(worker) -> None:
    """Python collects no garbage inside a round, and does so again afterwards, also behind an error."""
    import gc

    seen = []

    class Cache:
        read = [0]

        def first_pass(self, rows, states, tokens):
            seen.append(gc.isenabled())
            if tokens == [[8]]:
                raise ValueError("stopped")

        def further_steps(self, count):
            seen.append(gc.isenabled())
            return [[1] * count]
    made = worker.__new__(worker)
    made.heads_first, made.heads, made.heads_batch = True, {"a": (None, Cache())}, [("x", 2)]
    kept = type("M", (), {"kept_states": [torch.zeros(2, 4)] * 3})()
    made.model_runner = type("R", (), {"model": kept})()
    before = gc.isenabled()
    try:
        for enabled in (True, False):
            gc.enable() if enabled else gc.disable()
            assert made.heads_round("a", 2, [("x", 0, 5, [7])])["drafted"] == [[1, 1]]
            assert gc.isenabled() is enabled
            with pytest.raises(ValueError, match="stopped"):
                made.heads_round("a", 2, [("x", 0, 5, [8])])
            assert gc.isenabled() is enabled
        assert seen == [False] * 6, seen
    finally:
        gc.enable() if before else gc.disable()


def test_no_garbage_collection_inside_a_round(monkeypatch):
    check_collector(capture.HeadWorker)
    monkeypatch.setattr(capture, "gc", type("Gc", (), {"isenabled": lambda: False, "disable": lambda: None, "enable": lambda: None}))
    rejects(check_collector, capture.HeadWorker)


def test_the_worker_class():
    """vLLM adds the class as a base and refuses names that its worker has already."""
    from vllm.v1.worker.gpu_worker import Worker

    own = [name for name, _ in inspect.getmembers(capture.HeadWorker, inspect.isfunction) if not name.startswith("__")]
    assert {"heads_load", "heads_round", "heads_states"} <= set(own)
    assert not [name for name in own if hasattr(Worker, name)]
