"""A draft head with one layer that reads hidden states of its target (EAGLE-3), in plain torch.

What enters. The target has L layers. Its hidden states in front of the layers 2, L // 2 and L - 3 (counted from 0, before the norm of the
layer) enter side by side. In transformers these are `hidden_states[i]` with the same i.

  feature    fc(three states)                                   only for places whose states the target has computed
  input      at place p: the feature of p and the token at p + 1. The output is the token at p + 2
  layer      q, k and v read [input_layernorm(embedding of the token), hidden_norm(feature)]; the residual is the feature before
             hidden_norm; then the usual second half with post_attention_layernorm and the gated MLP
  token      lm_head(norm(output)) gives word i of a smaller draft vocabulary; its token is i + d2t[i]
  next step  the output of the layer before `norm` takes the place of the feature, without fc, with the token just drafted

The files of a head hold no embedding. It is that of the target.

Two ways to run it:
  replay()   chains from many places of one known text, for which all states are there
  HeadCache  rounds of a batch of open answers: first_pass() reads the new places of each answer, further_steps() drafts the rest

VERSIONS names the wiring above and six others that each change one thing. They are there for comparison only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch
import torch.nn.functional as F

VERSIONS = ("right", "layers_lower", "layers_higher", "token_not_shifted", "feedback_after_norm", "map_absolute", "residual_after_norm")
SHIFT = {"layers_lower": -1, "layers_higher": 1}
CHAIN = 16


def layers_read(layers: int) -> tuple[int, int, int]:
    """The layers of a target with this many layers whose inputs the head reads."""
    return 2, layers // 2, layers - 3


def feature_input(states: Mapping[int, torch.Tensor], layers: int, version: str = "right") -> torch.Tensor:
    """places x 3 widths. states: layer -> places x width"""
    return torch.cat([states[i + SHIFT.get(version, 0)] for i in layers_read(layers)], dim=-1)


# ---- shape and weights ----

@dataclass(frozen=True)
class Shape:
    hidden: int
    heads: int
    kv_heads: int
    inner: int
    vocabulary: int
    draft_vocabulary: int
    theta: float
    eps: float

    @property
    def width(self) -> int:
        """of one attention head"""
        return self.hidden // self.heads

    @classmethod
    def of(cls, config: Mapping[str, Any]) -> "Shape":
        shape = cls(hidden=config["hidden_size"], heads=config["num_attention_heads"], kv_heads=config["num_key_value_heads"],
                    inner=config["intermediate_size"], vocabulary=config["vocab_size"], draft_vocabulary=config["draft_vocab_size"],
                    theta=float(config["rope_theta"]), eps=float(config["rms_norm_eps"]))
        if config.get("num_hidden_layers") != 1 or config.get("rope_scaling") or config.get("attention_bias") or config.get("mlp_bias"):
            raise ValueError("config.json describes another kind of head")
        if shape.width * shape.heads != shape.hidden or config.get("head_dim", shape.width) != shape.width or shape.heads % shape.kv_heads:
            raise ValueError("config.json: the widths of the attention do not fit")
        return shape

    def tensors(self) -> dict[str, tuple[int, ...]]:
        """name -> shape of every tensor of a head"""
        h, kv = self.hidden, self.kv_heads * self.width
        return {"fc.weight": (h, 3 * h), "norm.weight": (h,), "lm_head.weight": (self.draft_vocabulary, h),
                "midlayer.input_layernorm.weight": (h,), "midlayer.hidden_norm.weight": (h,),
                "midlayer.post_attention_layernorm.weight": (h,),
                "midlayer.self_attn.q_proj.weight": (h, 2 * h), "midlayer.self_attn.k_proj.weight": (kv, 2 * h),
                "midlayer.self_attn.v_proj.weight": (kv, 2 * h), "midlayer.self_attn.o_proj.weight": (h, h),
                "midlayer.mlp.gate_proj.weight": (self.inner, h), "midlayer.mlp.up_proj.weight": (self.inner, h),
                "midlayer.mlp.down_proj.weight": (h, self.inner),
                "d2t": (self.draft_vocabulary,), "t2d": (self.vocabulary,)}


def inspect(tensors: Mapping[str, torch.Tensor], shape: Shape) -> dict[str, Any]:
    """Which tensors are left over or missing, and whether shapes and token map are those of the head."""
    wanted = shape.tensors()
    shapes_fit = all(tuple(tensors[name].shape) == size for name, size in wanted.items() if name in tensors)
    map_fits = False
    if shapes_fit and {"d2t", "t2d"} <= tensors.keys():
        words = torch.arange(shape.draft_vocabulary) + tensors["d2t"].long()
        map_fits = torch.equal(words, torch.nonzero(tensors["t2d"].bool()).flatten())
    return {"unused": sorted(tensors.keys() - wanted.keys()), "missing": sorted(wanted.keys() - tensors.keys()),
            "shapes_fit": shapes_fit, "map_fits": map_fits}


def is_right(report: Mapping[str, Any]) -> bool:
    return not report["unused"] and not report["missing"] and bool(report["shapes_fit"]) and bool(report["map_fits"])


def read_head(folder: Path) -> tuple[dict[str, torch.Tensor], Shape, dict[str, Any]]:
    """Tensors on the processor, shape, and the report of inspect()."""
    from safetensors.torch import load_file

    shape = Shape.of(json.loads((folder / "config.json").read_text(encoding="utf-8")))
    tensors = load_file(folder / "model.safetensors")
    return tensors, shape, inspect(tensors, shape)


def random_tensors(shape: Shape, seed: int = 0) -> dict[str, torch.Tensor]:
    """Weights without a meaning, for tests and dry runs."""
    generator = torch.Generator().manual_seed(seed)
    found = {}
    for name, size in shape.tensors().items():
        if name in ("d2t", "t2d"):
            continue
        found[name] = (0.5 + torch.rand(size, generator=generator) if len(size) == 1
                       else torch.randn(size, generator=generator) / size[1] ** 0.5)
    words = torch.randperm(shape.vocabulary, generator=generator)[:shape.draft_vocabulary].sort().values
    found["d2t"] = words - torch.arange(shape.draft_vocabulary)
    found["t2d"] = torch.zeros(shape.vocabulary, dtype=torch.bool)
    found["t2d"][words] = True
    return found


# ---- the layer ----

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.to(torch.float32)
    return weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def turned(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary places. x: ..., width"""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Head:
    """The weights on one device, and the parts of the layer. No state is kept between calls."""

    def __init__(self, shape: Shape, tensors: Mapping[str, torch.Tensor], embedding: torch.Tensor, dtype: torch.dtype,
                 device: Any, places: int = 2048) -> None:
        """embedding: that of the target, words x width. places: longest text."""
        if tuple(embedding.shape) != (shape.vocabulary, shape.hidden):
            raise ValueError(f"the embedding is {tuple(embedding.shape)}, the head needs {(shape.vocabulary, shape.hidden)}")
        self.shape, self.dtype, self.device, self.places = shape, dtype, device, places
        self.w = {name.removeprefix("midlayer.").removeprefix("self_attn.").removeprefix("mlp.").removesuffix(".weight"):
                  value.to(device=device, dtype=dtype) for name, value in tensors.items() if name not in ("d2t", "t2d")}
        self.embedding = embedding.to(device=device, dtype=dtype)
        self.offset = tensors["d2t"].to(device).long()
        self.tokens = self.offset + torch.arange(shape.draft_vocabulary, device=device)
        speed = 1.0 / shape.theta ** (torch.arange(0, shape.width, 2, dtype=torch.float32) / shape.width)
        angle = torch.outer(torch.arange(places, dtype=torch.float32), speed)
        angle = torch.cat((angle, angle), dim=-1).to(device)
        self.cos, self.sin = angle.cos().to(dtype), angle.sin().to(dtype)

    def feature(self, states: torch.Tensor) -> torch.Tensor:
        return F.linear(states.to(self.dtype), self.w["fc"])

    def queries(self, feature: torch.Tensor, tokens: torch.Tensor, places: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """q, k, v as ... x heads x width, turned to their places"""
        shape, w = self.shape, self.w
        x = torch.cat((rms_norm(F.embedding(tokens, self.embedding), w["input_layernorm"], shape.eps),
                       rms_norm(feature, w["hidden_norm"], shape.eps)), dim=-1)
        cos, sin = self.cos[places].unsqueeze(-2), self.sin[places].unsqueeze(-2)
        q = F.linear(x, w["q_proj"]).unflatten(-1, (shape.heads, shape.width))
        k = F.linear(x, w["k_proj"]).unflatten(-1, (shape.kv_heads, shape.width))
        v = F.linear(x, w["v_proj"]).unflatten(-1, (shape.kv_heads, shape.width))
        return turned(q, cos, sin), turned(k, cos, sin), v

    def finish(self, feature: torch.Tensor, attended: torch.Tensor, version: str = "right") -> torch.Tensor:
        """The output of the layer. attended: ... x heads x width"""
        w, eps = self.w, self.shape.eps
        residual = rms_norm(feature, w["hidden_norm"], eps) if version == "residual_after_norm" else feature
        x = residual + F.linear(attended.flatten(-2), w["o_proj"])
        y = rms_norm(x, w["post_attention_layernorm"], eps)
        return x + F.linear(F.silu(F.linear(y, w["gate_proj"])) * F.linear(y, w["up_proj"]), w["down_proj"])

    def logits(self, output: torch.Tensor) -> torch.Tensor:
        return F.linear(rms_norm(output, self.w["norm"], self.shape.eps), self.w["lm_head"])

    def token(self, logits: torch.Tensor, version: str = "right") -> torch.Tensor:
        word = logits.argmax(-1)
        return self.offset[word] if version == "map_absolute" else self.tokens[word]

    def fed_back(self, output: torch.Tensor, version: str = "right") -> torch.Tensor:
        return rms_norm(output, self.w["norm"], self.shape.eps) if version == "feedback_after_norm" else output


# ---- chains from many places of one text ----

class Drafter(Protocol):
    """What chains() needs. Both the head and an ordinary model have it."""

    def begin(self, tokens: Sequence[int], starts: Sequence[int]) -> torch.Tensor:
        """The logits of the first draft of each start. A start sees only the text before it."""

    def token(self, logits: torch.Tensor) -> torch.Tensor: ...

    def go_on(self, drafted: torch.Tensor) -> torch.Tensor:
        """The logits of the next draft of each start, behind the token that it has just drafted."""


def chains(drafter: Drafter, tokens: Sequence[int], starts: Sequence[int], count: int,
           on_logits: Callable[[torch.Tensor], None] | None = None) -> list[list[int]]:
    """count drafts for each start. A start is the place of its first drafted token in the text; 2 is the first one possible."""
    if not starts:
        return []
    if min(starts) < 2 or max(starts) > len(tokens):
        raise ValueError(f"starts from 2 to {len(tokens)} are possible")
    drafted = []
    with torch.inference_mode():
        logits = drafter.begin(tokens, starts)
        while True:
            if on_logits is not None:
                on_logits(logits.clone())
            drafted.append(drafter.token(logits))
            if len(drafted) == count:
                return torch.stack(drafted, dim=1).tolist()
            logits = drafter.go_on(drafted[-1])


class HeadChains:
    """The head as a Drafter. All starts share the keys of the true text; each start sees those of the places before it and its own."""

    def __init__(self, head: Head, states: torch.Tensor, version: str = "right") -> None:
        """states: places x 3 widths, for all places of the text (more are not needed than up to the last start - 2)"""
        if version not in VERSIONS:
            raise ValueError(f"no version {version!r}")
        self.head, self.states, self.version = head, states, version

    def begin(self, tokens: Sequence[int], starts: Sequence[int]) -> torch.Tensor:
        head, late = self.head, self.version != "token_not_shifted"
        text = torch.tensor(list(tokens), device=head.device)
        self.last = torch.tensor(list(starts), device=head.device) - 2    # the last place whose states a start knows
        count = max(starts) - 1
        places = torch.arange(count, device=head.device)
        feature = head.feature(self.states[:count].to(head.device))
        q, self.k, self.v = head.queries(feature, text[late:late + count], places)
        attended = self._look(q, self.k[None], self.v[None], (places[None, :] <= places[:, None])[None], shared=True)
        output = head.finish(feature, attended, self.version)[self.last]
        self.own_k, self.own_v = [], []
        self.seen = places[None, :] <= self.last[:, None]
        self.before = text[self.last + 1]                                 # the last known token, for the version without the shift
        self.output, self.at = output, self.last
        return head.logits(output)

    def token(self, logits: torch.Tensor) -> torch.Tensor:
        return self.head.token(logits, self.version)

    def go_on(self, drafted: torch.Tensor) -> torch.Tensor:
        head = self.head
        self.at = self.at + 1
        read, self.before = (self.before if self.version == "token_not_shifted" else drafted), drafted
        feature = head.fed_back(self.output, self.version)
        q, k, v = head.queries(feature, read, self.at)
        self.own_k.append(k)
        self.own_v.append(v)
        attended = self._look_twice(q, torch.stack(self.own_k, 1), torch.stack(self.own_v, 1))
        self.output = head.finish(feature, attended, self.version)
        return head.logits(self.output)

    # Attention written out, with the softmax in float32. q: rows x heads x width, k and v: ... x places x kv heads x width

    def _wide(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat_interleave(self.head.shape.heads // self.head.shape.kv_heads, dim=-2)

    def _look(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seen: torch.Tensor, shared: bool) -> torch.Tensor:
        k, v = self._wide(k[0]), self._wide(v[0])
        scores = torch.einsum("rhd,phd->hrp", q, k) / self.head.shape.width ** 0.5
        weights = scores.masked_fill(~seen, float("-inf")).softmax(-1, dtype=torch.float32).to(q.dtype)
        return torch.einsum("hrp,phd->rhd", weights, v)

    def _look_twice(self, q: torch.Tensor, own_k: torch.Tensor, own_v: torch.Tensor) -> torch.Tensor:
        """One softmax over the places of the text and the own ones."""
        k, v, own_k, own_v = self._wide(self.k), self._wide(self.v), self._wide(own_k), self._wide(own_v)
        text = torch.einsum("rhd,phd->hrp", q, k).masked_fill(~self.seen, float("-inf"))
        own = torch.einsum("rhd,rphd->hrp", q, own_k)
        weights = (torch.cat((text, own), -1) / self.head.shape.width ** 0.5).softmax(-1, dtype=torch.float32).to(q.dtype)
        first, second = weights.split((text.shape[-1], own.shape[-1]), -1)
        return torch.einsum("hrp,phd->rhd", first, v) + torch.einsum("hrp,rphd->rhd", second, own_v)


def replay(head: Head, states: torch.Tensor, tokens: Sequence[int], starts: Sequence[int], count: int = CHAIN, version: str = "right",
           on_logits: Callable[[torch.Tensor], None] | None = None) -> list[list[int]]:
    return chains(HeadChains(head, states, version), tokens, starts, count, on_logits)


# ---- rounds of a batch of open answers ----

class HeadCache:
    """Keys and values of `rows` answers with room for `size` places each, and how many places of each answer are read.

    A place that is written but not read (padding, or drafts of an earlier round) stands behind the read ones. It is never seen, since a
    query sees only places up to its own, and it is written again before the answer comes so far."""

    def __init__(self, head: Head, rows: int, size: int) -> None:
        if size > head.places:
            raise ValueError(f"{size} places, the head has {head.places}")
        self.head, self.size = head, size
        room = (rows, head.shape.kv_heads, size, head.shape.width)
        self.k = torch.zeros(room, dtype=head.dtype, device=head.device)
        self.v = torch.zeros(room, dtype=head.dtype, device=head.device)
        self.read = [0] * rows

    def _layer(self, feature: torch.Tensor, tokens: torch.Tensor, rows: torch.Tensor, places: torch.Tensor, longest: int) -> torch.Tensor:
        """feature: rows x new x width. Writes keys and values, returns the output of the layer."""
        head = self.head
        q, k, v = head.queries(feature, tokens, places)
        self.k[rows[:, None], :, places] = k
        self.v[rows[:, None], :, places] = v
        seen = torch.arange(longest, device=head.device) <= places[:, None, :, None]
        groups = head.shape.heads // head.shape.kv_heads
        keys, values = (x[rows, :, :longest].repeat_interleave(groups, dim=1) for x in (self.k, self.v))
        attended = F.scaled_dot_product_attention(q.transpose(1, 2), keys, values, attn_mask=seen).transpose(1, 2)
        return head.finish(feature, attended)

    def first_pass(self, rows: Sequence[int], states: torch.Tensor, tokens: Sequence[Sequence[int]]) -> None:
        """Reads the new places of these answers and drafts their first token.
        tokens: for each answer the token behind each of its new places. states: new places of all answers one after the other x 3 widths"""
        head, counts = self.head, [len(row) for row in tokens]
        most, longest = max(counts), max(self.read[row] + max(counts) for row in rows)
        if min(counts) < 1 or sum(counts) != len(states):
            raise ValueError("the states and the tokens do not fit together")
        if longest > self.size:
            raise ValueError(f"{longest} places are needed, there is room for {self.size}")
        padded = torch.tensor([[*row, *[0] * (most - len(row))] for row in tokens], device=head.device)
        first = torch.tensor([self.read[row] for row in rows], device=head.device)
        length = torch.tensor(counts, device=head.device)
        there = torch.arange(most, device=head.device)
        feature = torch.zeros((len(rows), most, head.shape.hidden), dtype=head.dtype, device=head.device)
        feature[there < length[:, None]] = head.feature(states)
        self.rows = torch.tensor(list(rows), device=head.device)
        output = self._layer(feature, padded, self.rows, first[:, None] + there, longest)
        self.output = output[torch.arange(len(rows), device=head.device), length - 1]
        self.next, self.longest = first + length, longest
        self.drafted = [head.token(head.logits(self.output))]
        for row, count in zip(rows, counts):
            self.read[row] += count

    def further_steps(self, count: int) -> list[list[int]]:
        """The other count - 1 drafts, one after the other. Returns all drafts as Python lists."""
        head = self.head
        if self.longest + count - 1 > self.size:
            raise ValueError(f"{self.longest + count - 1} places are needed, there is room for {self.size}")
        for step in range(1, count):
            output = self._layer(self.output[:, None], self.drafted[-1][:, None], self.rows, self.next[:, None], self.longest + step)
            self.output, self.next = output[:, 0], self.next + 1
            self.drafted.append(head.token(head.logits(self.output)))
        return torch.stack(self.drafted, dim=1).tolist()
