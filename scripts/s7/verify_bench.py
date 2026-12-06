"""Native vs fan-out verification cost on one GCD (Qwen2.5-7B-Instruct, BF16), PyTorch/HF with a KV cache.

native : N sequences, each with a cached context of L tokens, verify gamma+1 query tokens in ONE forward (true multi-token verification)
fanout : the same work submitted as N*(gamma+1) separate sequences with one query token each (what prefix_fanout does)
Gamma = N*(gamma+1) verified positions in both. Timed region: the verification forward only (KV prefill excluded).
Output: CSV rows (mode, L, gamma, N, Gamma, ms_median, ms_p10, ms_p90).
"""
import sys, time, csv, itertools, torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL = sys.argv[1]; OUT = sys.argv[2]
torch.manual_seed(0)
dev = "cuda"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
V = model.config.vocab_size


@torch.no_grad()
def prefill(B, L):
    ids = torch.randint(0, V, (1, L), device=dev)
    out = model(input_ids=ids, use_cache=True)
    kv = out.past_key_values
    cache = DynamicCache()
    for layer, (k, v) in enumerate(kv.to_legacy_cache() if hasattr(kv, "to_legacy_cache") else kv):
        cache.update(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous(), layer)
    return cache


@torch.no_grad()
def timed(B, L, q, reps=7):
    ts = []
    for r in range(reps + 2):
        cache = prefill(B, L)
        ids = torch.randint(0, V, (B, q), device=dev)
        pos = torch.arange(L, L + q, device=dev).unsqueeze(0).expand(B, -1)
        attn = torch.ones(B, L + q, device=dev, dtype=torch.long)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        model(input_ids=ids, past_key_values=cache, position_ids=pos, attention_mask=attn, use_cache=True, logits_to_keep=q)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
        del cache
        if r >= 2:
            ts.append(dt)
    ts.sort()
    return ts[len(ts) // 2], ts[max(0, len(ts) // 10)], ts[min(len(ts) - 1, (9 * len(ts)) // 10)]


rows = []
GAMMAS = (1, 2, 4)
NS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 80)
for L in (128, 512, 1024):
    for g, n in itertools.product(GAMMAS, NS):
        G = n * (g + 1)
        if G > 400:
            continue
        for mode, (B, q) in (("native", (n, g + 1)), ("fanout", (G, 1))):
            try:
                med, p10, p90 = timed(B, L, q)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); med = p10 = p90 = float("nan")
            rows.append(dict(mode=mode, L=L, gamma=g, N=n, Gamma=G, ms_median=round(med, 2), ms_p10=round(p10, 2), ms_p90=round(p90, 2)))
            print(rows[-1], flush=True)
            torch.cuda.empty_cache()
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("saved", OUT)
