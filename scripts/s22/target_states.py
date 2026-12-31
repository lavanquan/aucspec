"""Hidden states of a target for whole texts, layer by layer, with the layers of transformers.

The weights are loaded in parts, one after the other, so that a model that is larger than the memory of one GPU still runs on it. The
states wait in the memory of the processor between two parts.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Collection, NamedTuple, Sequence

import torch
import torch.nn.functional as F


class TextStates(NamedTuple):
    """Of one text. states: layer -> places x width, the input of this layer, as `hidden_states[layer]` in transformers."""
    states: dict[int, torch.Tensor]
    best: list[int]         # the best token behind each place
    gap: list[float]        # the best logit minus that of the token that really follows; one value less than places


class Weights:
    """The tensors of a model folder by name, in one or several safetensors files."""

    def __init__(self, folder: Path) -> None:
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            self.files = {name: folder / file for name, file in json.loads(index.read_text(encoding="utf-8"))["weight_map"].items()}
        else:
            from safetensors import safe_open

            with safe_open(folder / "model.safetensors", framework="pt") as f:
                self.files = {name: folder / "model.safetensors" for name in f.keys()}

    def load(self, prefix: str, device: Any, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """All tensors whose name begins with prefix, without it."""
        from safetensors import safe_open

        wanted: dict[Path, list[str]] = {}
        for name, path in self.files.items():
            if name.startswith(prefix):
                wanted.setdefault(path, []).append(name)
        if not wanted:
            raise ValueError(f"the model has no tensor {prefix}")
        found = {}
        for path, names in wanted.items():
            with safe_open(path, framework="pt") as f:
                for name in names:
                    found[name.removeprefix(prefix)] = f.get_tensor(name).to(device=device, dtype=dtype)
        return found


def config_of(folder: Path) -> Any:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    if config.model_type != "qwen2" or getattr(config, "use_sliding_window", False):
        raise ValueError(f"{folder} is no Qwen2 model with ordinary attention")
    config._attn_implementation = "sdpa"
    return config


def embedding_of(folder: Path) -> torch.Tensor:
    """words x width, in 16 bits, on the processor"""
    return Weights(folder).load("model.embed_tokens.", "cpu", torch.bfloat16)["weight"]


def text_states(folder: Path, texts: Sequence[Sequence[int]], keep: Sequence[Collection[int]], device: Any, dtype: torch.dtype,
                parts: int = 1) -> list[TextStates]:
    """keep: for each text the layers whose inputs are returned. parts: in how many parts the layers are loaded."""
    from transformers.models.qwen2 import modeling_qwen2 as qwen

    config, weights = config_of(folder), Weights(folder)
    layers = config.num_hidden_layers
    if any(not 0 <= i < layers for wanted in keep for i in wanted):
        raise ValueError(f"the target has the layers 0 to {layers - 1}")
    found: list[dict[int, torch.Tensor]] = [{} for _ in texts]
    with torch.inference_mode():
        table = weights.load("model.embed_tokens.", device, dtype)["weight"]
        hidden = [F.embedding(torch.tensor([list(text)], device=device), table).cpu() for text in texts]
        if not config.tie_word_embeddings:
            del table
        rotary = qwen.Qwen2RotaryEmbedding(config=config, device=device)
        for part in range(parts):
            first, end = layers * part // parts, layers * (part + 1) // parts
            loaded = []
            for number in range(first, end):
                with torch.device("meta"):
                    layer = qwen.Qwen2DecoderLayer(config, number)
                layer.load_state_dict(weights.load(f"model.layers.{number}.", device, dtype), strict=True, assign=True)
                loaded.append(layer.eval())
            for place, text in enumerate(texts):
                x = hidden[place].to(device)
                positions = torch.arange(len(text), device=device)[None]
                turns = rotary(x, positions)
                for number, layer in enumerate(loaded, first):
                    if number in keep[place]:
                        found[place][number] = x[0].cpu()
                    # no mask: the attention of torch then lets a place see the earlier ones only
                    x = layer(x, attention_mask=None, position_ids=positions, position_embeddings=turns)[0]
                hidden[place] = x.cpu()
            del loaded, layer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        norm = qwen.Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device=device, dtype=dtype)
        norm.load_state_dict(weights.load("model.norm.", device, dtype))
        words = table if config.tie_word_embeddings else weights.load("lm_head.", device, dtype)["weight"]
        results = []
        for place, text in enumerate(texts):
            logits = F.linear(norm(hidden[place].to(device)[0]), words)
            best = logits.argmax(-1)
            top = logits.gather(1, best[:, None])[:-1, 0].float()
            after = torch.tensor(list(text[1:]), device=device, dtype=torch.long)
            own = logits[:-1].gather(1, after[:, None])[:, 0].float()
            results.append(TextStates(found[place], best.tolist(), (top - own).tolist()))
    return results
