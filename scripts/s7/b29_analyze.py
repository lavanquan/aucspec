"""B21: held-out seeds 4-6 for frozen LIFT, quadratic weight w sweep, load-damping lambda sweep. Read-only."""
import sys, glob, re, io, contextlib, pathlib, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, "legacy/src")
import run_capacity_frontier as rcf
D = "results/s6_b29_bf025/raw/"
FULL = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]
X = json.load(open("experiments_backup/tables/frontier_dense_v2.json"))
base = {int(k): v for k, v in X["dpp_final_zd08"].items()}
G = {}
for f in sorted(glob.glob(D + "*.csv")):
    if not pathlib.Path(f[:-4] + "_artifacts/rounds.parquet").exists():
        continue
    m = re.match(r".*_b29_(\w+?)_n(\d+)_x([\d.]+)_s(\d+)\.csv", f)
    if m:
        G.setdefault((m.group(1), int(m.group(2)), float(m.group(3))), []).append(f)


def cell(fs, n, x):
    with contextlib.redirect_stdout(io.StringIO()):
        ms = [rcf.measure_candidate(pathlib.Path(f), n, x, i + 1, 120.0) for i, f in enumerate(fs)]
        r = rcf.classify_feasibility_final(ms, x, n, confidence_delta=0.05)
    return dict(K=len(ms), f=round(r.min_lcb, 3), st=r.status, gbar=round(np.mean([m.mean_gamma for m in ms]), 2),
                Y=round(np.mean([m.goodput_tps for m in ms]), 1))


rows = []
for (tag, n, x), fs in sorted(G.items()):
    rows.append(dict(tag=tag, N=n, x=x, base_f=round(base.get(n, np.nan), 3), **cell(fs, n, x)))
df = pd.DataFrame(rows); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(df.to_string(index=False)); df.to_csv("experiments_backup/tables/b29_bf025.csv", index=False)
ho = df[df.tag == "bf025"].set_index("N")
if len(ho) == 12:
    def ica(d, xl=2.5, xu=16.0, nref=64):
        lo = 0.0; pn = 0
        for n in FULL:
            lo += (n - pn) * max(min(d[n], xu) - xl, 0); pn = n
        return lo / (nref * (xu - xl))
    print("ICA seeds1-3 (f) %.3f | held-out seeds4-6 (f) %.3f | held-out min(f,q) %.3f" % (
        ica(base), ica(ho.f.to_dict()), ica({n: min(ho.f[n], ho.x[n]) for n in FULL})))
