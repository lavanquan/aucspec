#!/usr/bin/env python3
"""Closed-loop virtual-clock benchmark for s26 (UltraChat second-workload validation on 7B).

  ultrachat_loop.py --target 7b --clients 8|32|128 --seed 5200..5205
                    --arms pilot|low|high --out-dir DIR [--dry-run]

Reuses the verified s24 EAGLE-3 FastHeadWorker + OpenTargetAdapter + OpenDraftAdapter runner
in the same process with enable_prefix_caching=True, substituting the SHA256-verified
3,000-prompt UltraChat test_sft pool (`scripts/s26/data/ultrachat_test_3k.jsonl.gz`).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

KIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = KIT_DIR.parents[1]
EXTRA_PATHS = [
    str(KIT_DIR),
    str(REPO_ROOT / "legacy" / "src"),
    *(str(KIT_DIR.parent / name) for name in ("s24", "s22", "s21", "s19", "s18")),
]
sys.path[:0] = EXTRA_PATHS
os.environ["PYTHONPATH"] = os.pathsep.join([*EXTRA_PATHS, *filter(None, [os.environ.get("PYTHONPATH")])])

import s19_common as s19  # noqa: E402
import s24_common as s24  # noqa: E402
import s26_common as s26  # noqa: E402
import ordinary_decoding as od  # noqa: E402
import placement_loop as pl  # noqa: E402
import head_loop as hl  # noqa: E402


def load_ultrachat_pool(path: Path = s26.WORKLOAD_FILE) -> list[tuple[str, str]]:
    """Loads and SHA256-verifies the 3,000-prompt UltraChat test_sft pool."""
    actual = s26.sha256_file(path)
    if actual != s26.WORKLOAD_SHA256:
        raise RuntimeError(f"UltraChat SHA256 mismatch: got {actual}, expected {s26.WORKLOAD_SHA256}")
    items: list[tuple[str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            items.append((str(row["id"]), str(row["prompt"])))
    if len(items) != 3000:
        raise RuntimeError(f"Expected 3000 UltraChat prompts, got {len(items)}")
    return items


def build_ultrachat_banks(
    pool_raw: list[tuple[str, str]],
    seed: int,
    n_clients: int,
    tokenizer: Any,
) -> Callable[[], list[pl.ClientPrompts]]:
    """Deterministically shuffles the UltraChat pool by seed and builds per-client prompt banks."""
    shuffled = list(pool_raw)
    random.Random(seed).shuffle(shuffled)

    def encode(items: list[tuple[str, str]]) -> list[tuple[str, list[int]]]:
        out = []
        for sid, prompt in items:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
            if not isinstance(ids, list):
                ids = list(ids["input_ids"])
            out.append((sid, list(ids)))
        return out

    if n_clients <= 64:
        part_tokens = encode(shuffled[:1728])

        def make_prompts() -> list[pl.ClientPrompts]:
            banks, _ = pl.make_client_prompts(part_tokens, n_clients)
            return banks

        return make_prompts

    ext_tokens = encode(shuffled[:2728])
    per_client = 16  # 128 * 16 = 2048 own + 680 shared reserve = 2728 prompts (matching s24)

    def make_prompts_128() -> list[pl.ClientPrompts]:
        reserve = pl.SharedReserve(ext_tokens[n_clients * per_client:])
        return [pl.ClientPrompts(ext_tokens[i * per_client:(i + 1) * per_client], reserve) for i in range(n_clients)]

    return make_prompts_128


def main() -> int:
    # Raise prefix block cache bounds BEFORE launching vLLM workers so shared UltraChat
    # prefixes (up to 192 tokens, <= 15,011 unique blocks across 3,000 prompts) never miss.
    os.environ.setdefault("FAST_HEAD_MAX_PREFIX_TOKENS", "256")
    os.environ.setdefault("FAST_HEAD_MAX_PREFIX_BLOCKS", "32768")

    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=s26.TARGETS, required=True)
    p.add_argument("--clients", type=int, choices=s26.LOADS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", choices=("pilot", "low", "high"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arm_names = {"pilot": s26.PILOT_ARMS, "low": s26.LOW_ARMS, "high": s26.HIGH_ARMS}[args.arms]
    head_name = s24.HEAD_FOR_TARGET[args.target]
    profile = s19.CLIENT_PROFILES["kind"]
    end_ms = 500.0 if args.dry_run else s19.LOOP_END_MS
    limit = 48 if args.dry_run else s19.LOOP_LIMIT

    if args.dry_run:
        _clk = [0.0]

        def loop_timer() -> float:
            _clk[0] += 0.005
            return _clk[0]
    else:
        loop_timer = time.perf_counter

    try:
        pool_raw = load_ultrachat_pool()
        if args.dry_run:
            target = hl._MockTargetAndHead(args.target)

            class _DryTok:
                def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
                    txt = msgs[0]["content"]
                    return [10 + (ord(c) % 40) for c in txt[:48]]

            make_prompts = build_ultrachat_banks(pool_raw, args.seed, args.clients, _DryTok())
        else:
            target = hl._LiveHeadTarget(args.target, head_name, args.clients)
            make_prompts = build_ultrachat_banks(pool_raw, args.seed, args.clients, target.tokenizer)

        results = {}
        problems = []
        watch = od.CollectionLog()
        noop_send = lambda c, r, toks, txt: None

        for arm in arm_names:
            if target.unfinished() != 0:
                raise RuntimeError(f"target has {target.unfinished()} open answers before arm {arm}")
            if not target.reset_prefix_cache():
                raise RuntimeError(f"reset_prefix_cache returned False before arm {arm}")
            target.clear_prefix_blocks()
            gc.collect()
            prompts = make_prompts()

            if arm == "none":
                log, extra = hl.head_server_loop(
                    target, head_name, 0, profile, prompts, limit, noop_send, loop_timer, watch, end_ms=end_ms
                )
            elif arm.startswith("head"):
                g = int(arm[4:])
                log, extra = hl.head_server_loop(
                    target, head_name, g, profile, prompts, limit, noop_send, loop_timer, watch, end_ms=end_ms
                )
            elif arm.startswith("clients"):
                g = int(arm[7:])
                if args.dry_run:
                    class _MockClientDraft:
                        def preempted(self): return 0
                        def unfinished(self): return 0
                        def close(self, keys): pass
                        def draft_round(self, items, drafts, timer):
                            return {k: [100 + m for m in range(drafts)] for k, _ in items}, 0.1, 0.2, 0.2, drafts
                    mock_draft = _MockClientDraft()
                    log = pl.drafted_loop(
                        target, mock_draft, "clients", g, profile, prompts, limit,
                        noop_send, loop_timer, watch, end_ms=end_ms,
                    )
                    if log.open_ids:
                        target.close(log.open_ids)
                        mock_draft.close(log.open_ids)
                    extra = {"rounds": len(log.rounds), "placement": "clients"}
                else:
                    if not hasattr(target, "_client_draft_adapter"):
                        from edge_specsim.target_client import _hf_token
                        import open_answer
                        from vllm import LLM
                        dfound = s19.sc.find_weights((s19.sc.DRAFT_MODEL,), os.environ.get("HF_HUB_CACHE"))
                        if isinstance(dfound, list):
                            raise RuntimeError("; ".join(dfound))
                        d_args = open_answer.engine_arguments(dict(
                            model=str(dfound[1]), dtype="bfloat16", tensor_parallel_size=1,
                            gpu_memory_utilization=0.15, max_num_seqs=max(64, args.clients + 8),
                            max_num_batched_tokens=max(16384, args.clients * 256),
                            max_model_len=2048, enable_prefix_caching=False,
                            generation_config="vllm",
                        ), compare=False)
                        d_args["worker_extension_cls"] = "fast_head.FastHeadWorker"
                        target._client_draft_llm = LLM(**d_args, hf_token=_hf_token())
                        target._client_draft_adapter = pl.OpenDraftAdapter(open_answer.OpenAnswers(target._client_draft_llm))
                    log = pl.drafted_loop(
                        target, target._client_draft_adapter, "clients", g, profile, prompts, limit,
                        noop_send, time.perf_counter, watch, end_ms=end_ms,
                    )
                    if log.open_ids:
                        target.close(log.open_ids)
                        target._client_draft_adapter.close(log.open_ids)
                    extra = {"rounds": len(log.rounds), "placement": "clients"}
            else:
                raise ValueError(f"unknown arm {arm}")

            if target.unfinished() != 0:
                raise RuntimeError(f"target has {target.unfinished()} open answers left after arm {arm}")

            summary = hl.write_arm_tokens(args.out_dir, arm, log, args.clients, end_ms, args.dry_run)
            summary.update(extra)
            summary["preempted"] = target.preempted()
            results[arm] = summary
            if log.problems:
                problems.extend(f"{arm}: {m} (x{cnt})" for m, cnt in list(log.problems.items())[:5])

        meta = {
            "workload": "ultrachat_test_3k",
            "workload_sha256": s26.WORKLOAD_SHA256,
            "target": args.target,
            "head": head_name,
            "clients": args.clients,
            "seed": args.seed,
            "arms": results,
            "dry_run": args.dry_run,
        }
        (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        status_line = "OK\n" if not problems else "PROBLEM\n" + "\n".join(problems) + "\n"
        (args.out_dir / "check.txt").write_text(status_line, encoding="utf-8")
        return 0 if not problems else 3
    except Exception:
        (args.out_dir / "check.txt").write_text("PROBLEM\n" + traceback.format_exc(), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
