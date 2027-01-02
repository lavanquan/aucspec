"""Fast EAGLE-3 HeadCache & HeadWorker extension for s24 (non-contiguous single-call + prefix-cache exactness).

Extends scripts/s22/capture.py and scripts/s22/head_model.py without modifying s22:
  1. FastHeadCache.first_pass supports arbitrary non-contiguous row indices in ONE single GPU pass
     (zero-copy slice when contiguous, fast index_select into [:min(size, longest + 16)] otherwise).
  2. FastHeadWorker.heads_round_fast reconstructs prefix-cached target hidden states from a 16-token
     block cache whenever vLLM's enable_prefix_caching=True skips the shared prompt prefix.
"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

KIT_DIR = Path(__file__).resolve().parent
for sub in ("s22", "s19"):
    p = str(KIT_DIR.parent / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from head_model import Head, HeadCache, is_right, read_head  # noqa: E402

PREFIX_BLOCK_SIZE = 16
MAX_PREFIX_TOKENS = int(os.environ.get("FAST_HEAD_MAX_PREFIX_TOKENS", "64"))
MAX_PREFIX_BLOCKS = int(os.environ.get("FAST_HEAD_MAX_PREFIX_BLOCKS", "16384"))
GPU_PREFIX_BLOCKS = 64  # Keep the hottest blocks (offsets 0 & 16) on GPU; spill rarer offset-32/48 blocks to CPU RAM.


class FastHeadCache(HeadCache):
    """Drop-in HeadCache supporting both contiguous (zero-copy) and non-contiguous rows in one pass."""

    def first_pass(self, rows: Sequence[int], states: torch.Tensor, tokens: Sequence[Sequence[int]]) -> None:
        head, counts = self.head, [len(row) for row in tokens]
        if not rows or len(counts) != len(rows) or min(counts) < 1 or sum(counts) != len(states):
            raise ValueError("the states and the tokens do not fit together")
        longest = max(self.read[row] + count for row, count in zip(rows, counts))
        if longest > self.size:
            raise ValueError(f"{longest} places are needed, there is room for {self.size}")

        flat, of, places, ends = [], [], [], []
        for row, new in zip(rows, tokens):
            flat += new
            of += [row] * len(new)
            places += range(self.read[row], self.read[row] + len(new))
            ends.append(len(flat) - 1)
        flat_t, of_t, places_t = torch.tensor([flat, of, places], dtype=torch.long, device=head.device)
        ends_t = torch.tensor(ends, dtype=torch.long, device=head.device)

        feature = head.feature(states)
        x = head.inputs(feature, flat_t)
        self.k[of_t, :, places_t], self.v[of_t, :, places_t] = head.key_value(x, places_t)

        begin = rows[0]
        if list(rows) == list(range(begin, begin + len(rows))):
            self.keys = self.k[begin:begin + len(rows)]
            self.values = self.v[begin:begin + len(rows)]
        else:
            row_idx = torch.tensor(list(rows), dtype=torch.long, device=head.device)
            cap = min(self.size, longest + 16)
            self.keys = self.k.index_select(0, row_idx)[:, :, :cap].contiguous()
            self.values = self.v.index_select(0, row_idx)[:, :, :cap].contiguous()

        self.at, self.longest = places_t[ends_t], longest
        self.output = self._look(feature[ends_t], x[ends_t], self.at, longest)
        self.drafted = [head.token(head.logits(self.output))]
        for row, count in zip(rows, counts):
            self.read[row] += count


def assemble_states_with_prefix_cache(
    states: Sequence[torch.Tensor],
    places: Mapping[str, tuple[int, int]],
    answers: Sequence[tuple[str, int, int, list[int], list[int] | None]],
    prefix_blocks: dict[tuple[int, ...], torch.Tensor],
) -> tuple[torch.Tensor, int]:
    """Builds the concatenated (sum(len(tokens)) x 3*hidden) state tensor for all answers in one pass.

    For new questions (prompt_ids is not None), vLLM with enable_prefix_caching=True may skip a
    multiple-of-16 prefix of length `cached = len(tokens) - count`. Cached 16-token state blocks
    are looked up by exact token prefix tuple and prepended to the freshly computed hidden states.
    """
    n_items = len(answers)
    parts: list[torch.Tensor | None] = [None] * n_items
    prefix_hits = 0

    device = states[0].device
    # Pass 1: process decode items and uncached new questions (cached == 0) FIRST so any shared
    # prefix blocks computed in this batch are available to cached items in the same batch.
    deferred: list[int] = []
    for idx, (request, _row, _read, tokens, prompt_ids) in enumerate(answers):
        start, count = places[request]
        need = len(tokens)
        if prompt_ids is None:
            if count < need:
                raise RuntimeError(f"decode {request}: need {need} states, forward pass had {count}")
            parts[idx] = torch.cat([one[start:start + need] for one in states], dim=-1)
        else:
            cached = need - count
            if cached == 0:
                full = torch.cat([one[start:start + need] for one in states], dim=-1)
                parts[idx] = full
                limit_b = min(need, MAX_PREFIX_TOKENS)
                for b in range(0, limit_b - PREFIX_BLOCK_SIZE + 1, PREFIX_BLOCK_SIZE):
                    key = tuple(prompt_ids[:b + PREFIX_BLOCK_SIZE])
                    if key not in prefix_blocks and len(prefix_blocks) < MAX_PREFIX_BLOCKS:
                        blk = full[b:b + PREFIX_BLOCK_SIZE].detach()
                        prefix_blocks[key] = blk.clone() if len(prefix_blocks) < GPU_PREFIX_BLOCKS else blk.cpu()
            elif cached > 0:
                deferred.append(idx)
            else:
                raise RuntimeError(f"new question {request}: forward pass had {count} > {need} tokens")

    # Pass 2: reconstruct cached new questions (cached > 0) from exact 16-token block cache
    for idx in deferred:
        request, _row, _read, tokens, prompt_ids = answers[idx]
        assert prompt_ids is not None
        start, count = places[request]
        need = len(tokens)
        cached = need - count
        if cached % PREFIX_BLOCK_SIZE != 0:
            raise RuntimeError(f"new question {request}: non-block cached={cached} (need={need}, count={count})")
        chunks = []
        for b in range(0, cached, PREFIX_BLOCK_SIZE):
            key = tuple(prompt_ids[:b + PREFIX_BLOCK_SIZE])
            if key not in prefix_blocks:
                raise RuntimeError(
                    f"new question {request}: missing cached prefix block at offset {b} (cached={cached}, stored={len(prefix_blocks)})"
                )
            blk = prefix_blocks[key]
            chunks.append(blk if blk.device == device else blk.to(device))
        fresh = torch.cat([one[start:start + count] for one in states], dim=-1)
        chunks.append(fresh)
        full = torch.cat(chunks, dim=0)
        if full.shape[0] != need:
            raise RuntimeError(f"assembled states {full.shape[0]} != need {need}")
        parts[idx] = full
        prefix_hits += 1
        # Also cache any newly computed 16-token blocks up to MAX_PREFIX_TOKENS
        limit_b = min(need, MAX_PREFIX_TOKENS)
        for b in range(cached, limit_b - PREFIX_BLOCK_SIZE + 1, PREFIX_BLOCK_SIZE):
            key = tuple(prompt_ids[:b + PREFIX_BLOCK_SIZE])
            if key not in prefix_blocks and len(prefix_blocks) < MAX_PREFIX_BLOCKS:
                blk = full[b:b + PREFIX_BLOCK_SIZE].detach()
                prefix_blocks[key] = blk.clone() if len(prefix_blocks) < GPU_PREFIX_BLOCKS else blk.cpu()

    return torch.cat([p for p in parts if p is not None], dim=0), prefix_hits


try:
    import capture  # noqa: E402
    from vllm.distributed import get_pp_group  # noqa: E402

    class FastHeadWorker(capture.HeadWorker):
        """Worker extension adding FastHeadCache and prefix-cached state reconstruction."""

        def heads_load_fast(self, folders: Mapping[str, str], embedding_folder: str, rows: int, size: int) -> dict[str, Any] | None:
            if get_pp_group().world_size != 1:
                raise RuntimeError("a target that is split into stages has no states of all layers in one place")
            runner = self.model_runner
            self.heads_first = self.rank == 0
            self._watch_batches()
            self._prefix_blocks: dict[tuple[int, ...], torch.Tensor] = {}
            if not self.heads_first:
                return None
            from target_states import embedding_of

            embedding = embedding_of(Path(embedding_folder)).to(runner.device)
            self.heads: dict[str, tuple[Head, FastHeadCache]] = {}
            reports = {}
            for name, folder in folders.items():
                tensors, shape, report = read_head(Path(folder))
                reports[name] = report
                if not is_right(report):
                    raise RuntimeError(f"head {name}: its tensors are not those of a head with one layer: {report}")
                head = Head(shape, tensors, embedding, torch.bfloat16, runner.device)
                cache = FastHeadCache(head, rows, size)
                self.heads[name] = head, cache
            return reports

        def heads_clear_prefix_blocks(self) -> int | None:
            if not getattr(self, "heads_first", False):
                return None
            n = len(getattr(self, "_prefix_blocks", {}))
            self._prefix_blocks = {}
            return n

        def heads_round_fast(
            self,
            name: str,
            drafts: int,
            answers: Sequence[tuple[str, int, int, list[int], list[int] | None]],
        ) -> dict[str, Any] | None:
            if not self.heads_first:
                return None
            _, cache = self.heads[name]
            states, places = self.model_runner.model.kept_states, self._places()
            for _request, row, read, _tokens, _prompt_ids in answers:
                cache.read[row] = read
            collecting = gc.isenabled()
            gc.disable()
            try:
                with torch.inference_mode():
                    t0 = self._finish()
                    chosen, prefix_hits = assemble_states_with_prefix_cache(states, places, answers, self._prefix_blocks)
                    t1 = self._finish()
                    cache.first_pass([row for _, row, _, _, _ in answers], chosen, [toks for _, _, _, toks, _ in answers])
                    t2 = self._finish()
                    drafted = cache.further_steps(drafts)
                    t3 = self._finish()
                    finite = bool(torch.isfinite(chosen).all())
                return {
                    "rows_ms": 1000.0 * (t1 - t0),
                    "first_ms": 1000.0 * (t2 - t1),
                    "rest_ms": 1000.0 * (t3 - t2),
                    "drafted": drafted,
                    "finite": finite,
                    "prefix_hits": prefix_hits,
                }
            finally:
                if collecting:
                    gc.enable()
except ImportError:
    # Allows unit-testing FastHeadCache and assemble_states_with_prefix_cache on CPU Macs without vLLM installed.
    FastHeadWorker = None  # type: ignore[assignment,misc]
