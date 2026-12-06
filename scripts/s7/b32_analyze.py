"""B32: WISP-S on the fan-out main grid vs LIFT (grid). Read-only."""
import sys, glob, re, io, contextlib, pathlib, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, "legacy/src")
import run_capacity_frontier as rcf
src = open("experiments_backup/scripts/frontier_dense.py").read().split("rows = []; X = {}")[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
FULL = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]
D = "/scratch/pawsey1257/quanla/wt_native/results/s6_b32_wisp_fanout/raw/"
rows, f_w, q_w = [], {}, {}
for n in FULL:
    fs = sorted(f for f in glob.glob(f"{D}*_b32_wisp_n{n}_x*_s*.csv") if pathlib.Path(f[:-4] + "_artifacts/rounds.parquet").exists())
    x = float(re.search(r"_x([\d.]+)_s", fs[0]).group(1))
    with contextlib.redirect_stdout(io.StringIO()):
        ms = [rcf.measure_candidate(pathlib.Path(f), n, x, i + 1, 120.0) for i, f in enumerate(fs)]
        r = rcf.classify_feasibility_final(ms, x, n, confidence_delta=0.05)
    G = []
    for f in fs:
        q = pd.read_parquet(f[:-4] + "_artifacts/rounds.parquet"); q = q[q.in_measurement_window == True]
        G.append(q.drop_duplicates("verification_batch_id").verification_batch_token_cost.mean())
    lf = sorted(set(P["dpp_final_zd08"][n]))
    with contextlib.redirect_stdout(io.StringIO()):
        ml = [rcf.measure_candidate(pathlib.Path(f), n, float(re.search(r"_x([\d.]+)_s", f).group(1)), i + 1, 120.0) for i, f in enumerate(lf)]
    d = [a.min_rate_tps - b.min_rate_tps for a, b in zip(ml, ms)]
    f_w[n] = r.min_lcb; q_w[n] = x
    rows.append(dict(N=n, x=x, K=len(ms), f=round(r.min_lcb, 3), st=r.status, Y=round(np.mean([m.goodput_tps for m in ms]), 1),
                     gbar=round(np.mean([m.mean_gamma for m in ms]), 2), Gbar=round(np.mean(G), 1),
                     lift_minus_wisp=[round(v, 2) for v in d], mean_diff=round(np.mean(d), 2)))
df = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(df.to_string(index=False)); df.to_csv("experiments_backup/tables/b32_wisp_fanout.csv", index=False)


def ica(dd, xl=2.5, xu=16.0, nref=64):
    lo = 0.0; pn = 0
    for n in FULL:
        lo += (n - pn) * max(min(dd[n], xu) - xl, 0); pn = n
    return lo / (nref * (xu - xl))


print("WISP-S ICA f-rule %.3f | credited min(f,q) %.3f" % (ica(f_w), ica({n: min(f_w[n], q_w[n]) for n in FULL})))
