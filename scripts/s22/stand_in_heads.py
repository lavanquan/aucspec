"""Small random models in the place of the target, the draft model and the heads: for the tests and for a dry run without a GPU.

The replay runs its own code on a Qwen2 with 8 layers of 64 numbers. The timing uses scripts/s19/stand_in.py, i.e., the scheduler and the
worker of vLLM with a made-up forward pass and a made-up clock; the states are made up from token, place and layer. Nothing of this is
ever loaded by a run on a GPU.
"""

from __future__ import annotations

import functools
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s22_common as s22  # noqa: E402

HIDDEN, LAYERS = 64, 8
STATE_LAYERS = 28              # of the target that the made-up states belong to
VOCABULARY = 300
CLOCK_MS = {"rows": 0.3, "first": 2.0, "step": 1.5}


@functools.cache
def _place() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="s22-stand-in-")  # it goes when the process ends


def small_model(name: str, layers: int, seed: int) -> Path:
    """A Qwen2 with random weights, in a folder as transformers writes it."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    folder = Path(_place().name) / name
    if not folder.exists():
        torch.manual_seed(seed)
        config = Qwen2Config(vocab_size=VOCABULARY, hidden_size=HIDDEN, intermediate_size=96, num_hidden_layers=layers, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=1024, rope_theta=1e6, rms_norm_eps=1e-6, tie_word_embeddings=False,
                             eos_token_id=2, bos_token_id=1)
        Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(folder)
    return folder


def head_folder(name: str, vocabulary: int) -> Path:
    from head_model import Shape, random_tensors
    from safetensors.torch import save_file

    folder = Path(_place().name) / f"head_{name}_{vocabulary}"
    if not folder.exists():
        folder.mkdir()
        shape = Shape(hidden=HIDDEN, heads=4, kv_heads=2, inner=96, vocabulary=vocabulary, draft_vocabulary=vocabulary // 2, theta=1e6, eps=1e-6)
        save_file(random_tensors(shape, sorted(s22.HEADS).index(name)), str(folder / "model.safetensors"))
        (folder / "config.json").write_text(json.dumps(dict(
            hidden_size=shape.hidden, num_attention_heads=shape.heads, num_key_value_heads=shape.kv_heads, intermediate_size=shape.inner,
            vocab_size=shape.vocabulary, draft_vocab_size=shape.draft_vocabulary, rope_theta=shape.theta, rms_norm_eps=shape.eps,
            num_hidden_layers=1)), encoding="utf-8")
    return folder


# ---- replay_heads.py ----

class StandInSource:
    """What replay_heads.Source gives. The recorded answers are those of the small target itself, 12 to 40 tokens long."""

    device = "cpu"

    def __init__(self, target: str) -> None:
        self.target = target
        self.folder, self.draft_folder = small_model("target", LAYERS, 1), small_model("draft", 2, 2)
        self.head_folders = {name: head_folder(name, VOCABULARY) for name in s22.heads_of(target)}

    def head_problem(self, name: str) -> str | None:
        return None

    @functools.cached_property
    def _texts(self) -> list[list[int]]:
        import torch

        generator = torch.Generator().manual_seed(5)
        return [torch.randint(3, VOCABULARY, (20 + place % 7,), generator=generator).tolist() for place in range(s22.PROMPTS)]

    def prompts(self) -> list[list[int]]:
        return self._texts

    def answers(self) -> list[s22.Answer]:
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(self.folder, torch_dtype=torch.bfloat16).eval()
        found = []
        with torch.inference_mode():
            for number, prompt in enumerate(self._texts):
                text = list(prompt)
                for _ in range(12 + 28 * number // s22.PROMPTS):
                    text.append(int(model(torch.tensor([text]), use_cache=False).logits[0, -1].argmax()))
                found.append(s22.Answer(number, len(prompt), tuple(text[len(prompt):])))
        return found


# ---- time_heads.py ----

def made_up_state(tokens: Any, places: Any, layer: int) -> Any:
    """places x width. Neighbouring layers are similar and not equal."""
    import torch

    generator = torch.Generator().manual_seed(77)
    words = torch.randn((2048, HIDDEN), generator=generator)
    directions = torch.randn((STATE_LAYERS + 1, HIDDEN), generator=generator)
    return (words[tokens.long()] + 0.01 * places[:, None].float() + 0.7 * directions[layer]).to(torch.bfloat16)


class TimingSource:
    """The prompts and states of the reference part of a pilot."""

    layers = STATE_LAYERS

    def __init__(self, target: str) -> None:
        self.target = target

    def prompts(self) -> list[list[int]]:
        import torch

        generator = torch.Generator().manual_seed(6)
        first = torch.randint(10, 2048, (46,), generator=generator).tolist()        # as the chat template: the same in all prompts
        return [first + torch.randint(10, 2048, (n - 46,), generator=generator).tolist() for n in (117, 135)]

    def states(self, prompts: list[list[int]], keep: list[int]) -> list[Any]:
        import torch
        from target_states import TextStates

        return [TextStates({i: made_up_state(torch.tensor(p), torch.arange(len(p)), i) for i in keep}, [], []) for p in prompts]


def install() -> None:
    """Before vLLM is imported. check_timing.execute then finds load_heads and load_plain in stand_in."""
    import stand_in  # first: it makes vLLM importable and puts its platform in place
    import torch
    import capture
    import check_timing
    import head_model
    import time_heads
    from safetensors.torch import save_file

    capture.now = stand_in.CLOCK
    forward = stand_in.StandInModel.__call__
    read = head_model.layers_read(STATE_LAYERS)

    def with_states(self: Any, input_ids: Any, positions: Any, **more: Any) -> Any:
        self.kept_states = [made_up_state(input_ids, positions, layer) for layer in read]
        return forward(self, input_ids, positions, **more)
    stand_in.StandInModel.__call__ = with_states

    def with_time(function: Any, cost: Any) -> Any:
        def timed(self: Any, *args: Any) -> Any:
            found = function(self, *args)
            stand_in.CLOCK.advance(cost(*args))
            return found
        return timed
    head_model.HeadCache.first_pass = with_time(head_model.HeadCache.first_pass, lambda rows, *_: CLOCK_MS["first"] + 0.01 * len(rows))
    head_model.HeadCache.further_steps = with_time(head_model.HeadCache.further_steps, lambda count: CLOCK_MS["step"] * (count - 1))
    chosen = capture.HeadWorker._chosen

    def choose(*args: Any) -> Any:
        stand_in.CLOCK.advance(CLOCK_MS["rows"])
        return chosen(*args)
    capture.HeadWorker._chosen = staticmethod(choose)

    def load_heads(args: Any) -> Any:
        class StandInHeadBench(stand_in.Parts, time_heads.HeadBench):
            def head_folders(self) -> dict[str, str]:
                return {name: str(head_folder(name, stand_in.VOCABULARY)) for name in self.head_names}

        stand_in._one_process()
        bench = StandInHeadBench(args.target)
        generator = torch.Generator().manual_seed(8)
        save_file({"model.embed_tokens.weight": torch.randn((stand_in.VOCABULARY, HIDDEN), generator=generator).to(torch.bfloat16)},
                  str(bench.folder / "model.safetensors"))
        return bench

    def load_plain(args: Any) -> Any:
        stand_in._one_process()
        return type("StandInBench", (stand_in.Parts, check_timing.OpenBench), {})(args.target, [time_heads.CONTEXT], "own")
    stand_in.load_heads, stand_in.load_plain = load_heads, load_plain
