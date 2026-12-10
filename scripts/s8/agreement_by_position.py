"""Positional agreement of the draft with the target's greedy continuation.

For each prompt of the catalog (load_samples with the run config, so order and
sample_id are those of the runs):

1. context = VLLMCandidateVerifier.build_context_token_ids (chat template);
2. the target's greedy continuation, one batched vLLM generate call with
   temperature 0 and --max-tokens, token ids and EOS kept;
3. one teacher-forced forward pass of the draft (loaded by DraftWorker, as in
   the runs) over context + continuation, and its argmax at every position
   of the continuation.

Writes, in --out-dir:
  gsm8k_<split>_agreement_by_position.csv.gz  one row per prompt and position:
      split, sample_id, catalog_index, context_tokens, pos, target_token_id,
      draft_token_id, match, target_is_eos, continuation_tokens
      (pos 0 is the first token of the continuation; match is 1 when the
      draft's argmax equals the target token)
  meta.json  commit, models, dtypes, library versions, max_tokens, number of
      prompts, sha256 of the ordered prompt texts (s8_common.prompt_catalog_sha256)

Prints no statistic. Needs one GCD for the target (device 0) and one for the
draft (--draft-device).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s8_common as kc  # noqa: E402

COLUMNS = ["split", "sample_id", "catalog_index", "context_tokens", "pos", "target_token_id",
           "draft_token_id", "match", "target_is_eos", "continuation_tokens"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/capacity_frontier_v2_screen.yaml")
    ap.add_argument("--split", required=True, choices=sorted(kc.AGREEMENT_PROMPTS))
    ap.add_argument("--num-prompts", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=kc.AGREEMENT_MAX_TOKENS)
    ap.add_argument("--draft-device", default="cuda:1")
    ap.add_argument("--tag", default="", help="run label used by the launcher; not used here")
    ap.add_argument("--out-dir", default="results/agreement")
    return ap


def _versions() -> dict[str, str | None]:
    out = {}
    for name in ("torch", "transformers", "vllm", "datasets", "triton"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=str(kc.REPO_ROOT), capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else f"unavailable: {r.stderr.strip()}"


def load_catalog(dataset_cfg: dict, split: str, count: int) -> list:
    sys.path.insert(0, str(kc.REPO_ROOT / "legacy" / "src"))
    from edge_specsim.dataset import load_samples

    samples = load_samples(dict(dataset_cfg, split=split, num_questions=count))
    if len(samples) != count:
        raise SystemExit(f"split {split} gave {len(samples)} prompts, {count} asked")
    for index, sample in enumerate(samples):
        if kc.catalog_index(sample.sample_id) != index:
            raise SystemExit(f"sample_id {sample.sample_id} at catalog position {index}")
    return samples


def draft_argmax(model, device: str, context: list[int], continuation: list[int]) -> list[int]:
    """Draft argmax at each continuation position, teacher forced on the target's tokens."""
    import torch

    if not continuation:
        return []
    ids = torch.tensor([context + continuation[:-1]], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False, return_dict=True).logits[0]
    start = len(context) - 1
    return [int(t) for t in torch.argmax(logits[start:start + len(continuation)], dim=-1).tolist()]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.num_prompts <= 0 or args.max_tokens <= 0:
        raise SystemExit("--num-prompts and --max-tokens must be positive")
    import yaml

    cfg = yaml.safe_load((kc.REPO_ROOT / args.config).read_text(encoding="utf-8"))
    models = cfg["models"]
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = kc.REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"gsm8k_{args.split}_agreement_by_position.csv.gz"
    if out_csv.exists():
        raise SystemExit(f"{out_csv} exists; not overwritten")

    samples = load_catalog(cfg["dataset"], args.split, args.num_prompts)

    sys.path.insert(0, str(kc.REPO_ROOT / "legacy" / "src"))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from edge_specsim.draft_worker import DraftWorker
    from edge_specsim.target_client import VLLMCandidateVerifier, _hf_token

    tokenizer = AutoTokenizer.from_pretrained(models["target"], token=_hf_token())
    # the runs' own context builder; it uses only the tokenizer of the verifier
    builder = SimpleNamespace(tokenizer=tokenizer)
    contexts = [VLLMCandidateVerifier.build_context_token_ids(builder, s.prompt, []) for s in samples]

    llm = LLM(
        model=models["target"],
        tensor_parallel_size=1,
        gpu_memory_utilization=float(models.get("target_gpu_memory_utilization", 0.88)),
        max_model_len=int(models.get("target_max_model_len", 8192)),
        dtype=str(models.get("target_dtype", "auto")),
        enforce_eager=bool(models.get("target_enforce_eager", False)),
        generation_config="vllm",
        enable_prefix_caching=bool(models.get("target_enable_prefix_caching", True)),
        hf_token=_hf_token(),
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens,
                              detokenize=False, skip_special_tokens=False)
    outputs = llm.generate([TokensPrompt(prompt_token_ids=c) for c in contexts], sampling, use_tqdm=False)
    if len(outputs) != len(contexts):
        raise SystemExit(f"vLLM returned {len(outputs)} outputs for {len(contexts)} prompts")
    continuations = []
    for context, output in zip(contexts, outputs):
        if list(output.prompt_token_ids) != list(context):
            raise SystemExit("vLLM outputs are not in prompt order")
        continuations.append([int(t) for t in output.outputs[0].token_ids])

    worker = DraftWorker(0, models["draft"], args.draft_device)
    eos = tokenizer.eos_token_id
    tmp = out_csv.with_name(out_csv.name + ".partial")
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for index, (sample, context, cont) in enumerate(zip(samples, contexts, continuations)):
            drafted = draft_argmax(worker.model, args.draft_device, context, cont)
            for pos, (t, d) in enumerate(zip(cont, drafted)):
                writer.writerow([args.split, sample.sample_id, index, len(context), pos, t, d,
                                 int(t == d), int(eos is not None and t == eos), len(cont)])
    os.replace(tmp, out_csv)

    meta = {
        "commit": _git("rev-parse", "HEAD"),
        "tree_clean": _git("status", "--short") == "",
        "config": args.config,
        "split": args.split,
        "num_prompts": len(samples),
        "shuffle_seed": cfg["dataset"].get("seed", 42),
        "prompt_catalog_sha256": kc.prompt_catalog_sha256([s.prompt for s in samples]),
        "target_model": models["target"],
        "draft_model": models["draft"],
        "target_dtype": str(models.get("target_dtype", "auto")),
        "draft_dtype": str(worker.model.dtype),
        "draft_device": args.draft_device,
        "max_tokens": args.max_tokens,
        "eos_token_id": eos,
        "vllm_use_v1": os.environ.get("VLLM_USE_V1"),
        "library_versions": _versions(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out_csv.relative_to(kc.REPO_ROOT) if out_csv.is_relative_to(kc.REPO_ROOT) else out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
