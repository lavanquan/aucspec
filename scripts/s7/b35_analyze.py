"""B25: native-verifier grid (LIFT, Static-4 aged, GoodSpeed-S, WISP-S at N=16/64/128). Read-only."""
import sys, glob, re, io, contextlib, pathlib, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, "legacy/src")
import run_capacity_frontier as rcf
D = "/scratch/pawsey1257/quanla/wt_native/results/s7_b35_native_baselines/raw/"
G = {}
for f in sorted(glob.glob(D + "*.csv")):
    m = re.match(r".*_b35_(\w+?)_n(\d+)_x([\d.]+)_s(\d+)\.csv", f)
    if m:
        ok = pathlib.Path(f[:-4] + "_artifacts/rounds.parquet").exists()
        G.setdefault((m.group(1), int(m.group(2)), float(m.group(3))), []).append((int(m.group(4)), f, ok))
rows, per = [], {}
for (pol, n, x), lst in sorted(G.items()):
    good = [(s, f) for s, f, ok in sorted(lst) if ok]
    with contextlib.redirect_stdout(io.StringIO()):
        ms = [rcf.measure_candidate(pathlib.Path(f), n, x, i + 1, 120.0) for i, (s, f) in enumerate(good)]
        r = rcf.classify_feasibility_final(ms, x, n, confidence_delta=0.05) if len(ms) > 1 else None
    per[(pol, n)] = {s: m.min_rate_tps for (s, _), m in zip(good, ms)}
    rows.append(dict(pol=pol, N=n, x=x, K=len(ms), missing=len(lst) - len(good), f=round(r.min_lcb, 3) if r else np.nan,
                     status=r.status if r else "-", Y=round(np.mean([m.goodput_tps for m in ms]), 1),
                     gbar=round(np.mean([m.mean_gamma for m in ms]), 2), per_seed=[round(per[(pol, n)][s], 2) for s in sorted(per[(pol, n)])]))
df = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(df.to_string(index=False)); df.to_csv("experiments_backup/tables/b35_native_baselines.csv", index=False)
print("\npaired LIFT - baseline, per-seed min_i rate (seeds 1,2,3):")
for n in sorted({k[1] for k in per}):
    for b in ("fg4", "gs100", "wisp"):
        if ("lift", n) in per and (b, n) in per:
            d = [per[("lift", n)][s] - per[(b, n)][s] for s in (1, 2, 3) if s in per[("lift", n)] and s in per[(b, n)]]
            print(f"N={n:3d} LIFT-{b:5s}: {[round(v, 2) for v in d]}  mean {np.mean(d):+.2f}")
import yaml, collections
cnt = collections.Counter()
for f in glob.glob(D + "*.yaml"):
    c = yaml.safe_load(open(f)); g = lambda p: (lambda d: [d := (d.get(k) if isinstance(d, dict) else None) for k in p.split(".")][-1])(c)
    cnt[(re.sub(r"_n\d+_x.*", "", f.split("/")[-1]), g("models.target_verify_mode"), g("controller.policy"), g("verification_batching.scheduler"),
         g("controller.fixed_gamma"), g("controller.fixed_slo_mode"), g("controller.turbospec_exploration"), g("verification_batching.verify_token_budget"),
         g("verification_batching.max_batch_size"), g("verification_batching.theta_f_fixed_ms"), g("simulation.population_n_max"), g("simulation.questions_per_client"))] += 1
print("\nYAML audit: tag | verify | policy | sched | fixed_gamma | slo_mode | ts_explore | G | Bmax | theta_f | n_max | qpc (count)")
for k, v in sorted(cnt.items(), key=str): print(" ", " | ".join(map(str, k)), f"({v})")
