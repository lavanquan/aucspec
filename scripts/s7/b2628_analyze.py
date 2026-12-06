"""B26 (shared-budget sweep), B27 (Static-2 native), B28 (LIFT nu=0.25 native) vs B25. Read-only."""
import sys, glob, re, io, contextlib, pathlib, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, "legacy/src")
import run_capacity_frontier as rcf
R = "/scratch/pawsey1257/quanla/wt_native/results/"
G = {}
for f in sorted(glob.glob(R + "s7_b25_native_grid/raw/*.csv") + glob.glob(R + "s7_b26_native_budget/raw/*.csv")):
    m = re.match(r".*_(b2[5-8])_(\w+?)_n(\d+)_x([\d.]+)_s(\d+)\.csv", f)
    if m:
        ok = pathlib.Path(f[:-4] + "_artifacts/rounds.parquet").exists()
        G.setdefault((m.group(1) + "_" + m.group(2), int(m.group(3)), float(m.group(4))), []).append((int(m.group(5)), f, ok))
rows, per = [], {}
for (lab, n, x), lst in sorted(G.items()):
    good = [(s, f) for s, f, ok in sorted(lst) if ok]
    with contextlib.redirect_stdout(io.StringIO()):
        ms = [rcf.measure_candidate(pathlib.Path(f), n, x, i + 1, 120.0) for i, (s, f) in enumerate(good)]
        r = rcf.classify_feasibility_final(ms, x, n, confidence_delta=0.05) if len(ms) > 1 else None
    per[(lab, n)] = {s: mm.min_rate_tps for (s, _), mm in zip(good, ms)}
    rows.append(dict(label=lab, N=n, x=x, K=len(ms), missing=len(lst) - len(good), f=round(r.min_lcb, 3) if r else np.nan,
                     status=r.status if r else "-", Y=round(np.mean([mm.goodput_tps for mm in ms]), 1), gbar=round(np.mean([mm.mean_gamma for mm in ms]), 2)))
df = pd.DataFrame(rows); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
print(df.to_string(index=False)); df.to_csv("experiments_backup/tables/b25_b28_native.csv", index=False)


def paired(a, b, n):
    if (a, n) in per and (b, n) in per:
        d = [per[(a, n)][s] - per[(b, n)][s] for s in (1, 2, 3) if s in per[(a, n)] and s in per[(b, n)]]
        return f"{[round(v, 2) for v in d]} mean {np.mean(d):+.2f}"
    return "-"


print("\n(1) shared budget at N=128: LIFT minus baseline per seed")
for Gb, pre in ((100, "b25_"), (200, "b26_"), (400, "b26_")):
    suf = "" if Gb == 100 else f"G{Gb}"
    names = {"lift": f"{pre}lift{suf}", "fg4": f"{pre}fg4{suf}", "gs": f"{pre}gs100" if Gb == 100 else f"{pre}gs{suf}", "wisp": f"{pre}wisp{suf}"}
    for b in ("fg4", "gs", "wisp"):
        print(f"  G={Gb} LIFT-{b}: {paired(names['lift'], names[b], 128)}")
print("\n(2) Static-2 native: LIFT - Static-2, Static-4 - Static-2")
for n in (64, 128):
    print(f"  N={n} LIFT-S2 {paired('b25_lift', 'b27_fg2', n)} | S4-S2 {paired('b25_fg4', 'b27_fg2', n)}")
print("\n(3) LIFT nu=0.25: minus LIFT nu=0, minus Static-4")
for n in (16, 64, 128):
    print(f"  N={n} bf-nu0 {paired('b28_liftbf025', 'b25_lift', n)} | bf-S4 {paired('b28_liftbf025', 'b25_fg4', n)}")
