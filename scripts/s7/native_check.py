"""Validate and profile verify_mode=v1_native against prefix_fanout, in situ (same VLLMCandidateVerifier code path).

usage: native_check.py MODE OUTDIR [--trace TRACE.json]
  MODE=prefix_fanout (run with the V0 env) builds the trace if missing, verifies it and profiles.
  MODE=v1_native (run with VLLM_USE_V1=1, VLLM_ENABLE_V1_MULTIPROCESSING=0) verifies the same trace and profiles.
Trace: GSM8K prompts, target-greedy continuations, drafts = the next gamma greedy tokens with one position
corrupted with prob 0.5, so acceptance varies. Committed tokens must be identical across modes (greedy).
Profile: batches of B distinct clients (warm prefix cache), gamma in {1,2,4}, median of 5 timed calls.
"""
import sys, os, json, time, random, statistics, csv, yaml
sys.path.insert(0, "legacy/src")
from edge_specsim.target_client import VLLMCandidateVerifier
from edge_specsim.models import DraftProposal
from edge_specsim.dataset import load_samples

MODE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TRACE = os.path.join(OUT, "trace.json")
cfg = yaml.safe_load(open("configs/capacity_frontier_v2_screen.yaml"))
mc = cfg["models"]
ver = VLLMCandidateVerifier(model_name=sys.argv[3] if len(sys.argv) > 3 else mc["target"],
                            gpu_memory_utilization=float(mc.get("target_gpu_memory_utilization", 0.7)),
                            max_model_len=int(mc.get("target_max_model_len", 4096)),
                            enforce_eager=bool(mc.get("target_enforce_eager", False)),
                            enable_prefix_caching=True, sampling_temperature=0.0, seed=0, verify_mode=MODE)


def draft(cid, toks):
    return DraftProposal(client_id=cid, token_ids=list(toks), draft_logprobs=[0.0] * len(toks), text="",
                         latency_ms=0.0, worker_id=-1, distribution_payload="delta_proposal")


if not os.path.exists(TRACE):
    assert MODE == "prefix_fanout", "build the trace with the reference (fan-out) mode first"
    ds = dict(cfg["dataset"]); ds["num_questions"] = 64
    samples = load_samples(ds)
    rng = random.Random(7); items = []
    for i, smp in enumerate(samples[:64]):
        cont = ver.generate_target_only_greedy(smp.prompt, 64)
        for h in (0, 16, 40):
            if h + 5 > len(cont):
                continue
            g = rng.choice([1, 2, 3, 4]); toks = list(cont[h:h + g])
            if rng.random() < 0.5:
                j = rng.randrange(g); toks[j] = (toks[j] + 1 + rng.randrange(1000)) % ver.vocab_size
            items.append(dict(client=i, prompt=smp.prompt, history=cont[:h], draft=toks))
    json.dump(dict(items=items, cont={i: None for i in range(len(samples))}), open(TRACE, "w"))
items = json.load(open(TRACE))["items"]

# ---- correctness: committed tokens on the fixed trace ----
res = []
for k in range(0, len(items), 8):
    chunk = items[k:k + 8]
    reqs = [(ver.build_context_token_ids(it["prompt"], it["history"]), draft(it["client"], it["draft"]), 96) for it in chunk]
    for it, r in zip(chunk, ver.verify_batch_sync(reqs)):
        res.append(dict(accepted=r.accepted_length, committed=r.committed_token_ids))
json.dump(res, open(os.path.join(OUT, f"verify_{MODE}.json"), "w"))
ref = os.path.join(OUT, "verify_prefix_fanout.json")
if MODE != "prefix_fanout" and os.path.exists(ref):
    R = json.load(open(ref))
    bad = sum(1 for a, b in zip(R, res) if a["committed"] != b["committed"])
    print(f"CHECK {MODE} vs prefix_fanout: {bad}/{len(res)} requests differ in committed tokens; "
          f"accepted equal {sum(a['accepted'] == b['accepted'] for a, b in zip(R, res))}/{len(res)}", flush=True)

# ---- in-situ profile ----
byc = {}
for it in items:
    byc.setdefault(it["client"], it)
clients = list(byc.values())
rows, rng = [], random.Random(11)
for B in (1, 2, 4, 8, 16, 24, 32, 48, 64):
    for g in (1, 2, 4):
        sel = clients[:B]
        ctx = [ver.build_context_token_ids(it["prompt"], it["history"]) for it in sel]
        ver.verify_batch_sync([(c, draft(it["client"], []), 96) for c, it in zip(ctx, sel)])  # warm the prefix cache
        ts = []
        for rep in range(6):
            reqs = [(c, draft(it["client"], [rng.randrange(1000, 20000) for _ in range(g)]), 96) for c, it in zip(ctx, sel)]
            t0 = time.perf_counter(); ver.verify_batch_sync(reqs); dt = (time.perf_counter() - t0) * 1e3
            if rep:
                ts.append(dt)
        rows.append(dict(mode=MODE, B=B, gamma=g, Gamma=B * (g + 1), ctx_mean=round(statistics.mean(map(len, ctx)), 1),
                         ms_median=round(statistics.median(ts), 2), ms_min=round(min(ts), 2)))
        print("PROFILE", rows[-1], flush=True)
with open(os.path.join(OUT, f"profile_{MODE}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("DONE", MODE)
