"""Why LIFT < Static-4 under the native verifier (b25). Read-only, seed-pooled."""
import glob, numpy as np, pandas as pd
pd.set_option("display.width", 220)
D = "/scratch/pawsey1257/quanla/wt_native/results/s7_b25_native_grid/raw/"
for n, x in ((16, 12.0), (64, 9.0), (128, 5.0)):
    print(f"=================== N={n} x={x}")
    for pol in ("lift", "fg4"):
        R = []
        for f in sorted(glob.glob(f"{D}*_b25_{pol}_n{n}_x{x}_s*.csv")):
            r = pd.read_parquet(f[:-4] + "_artifacts/rounds.parquet"); r["seed"] = f[-5]; R.append(r)
        r = pd.concat(R); m = r[r.in_measurement_window == True].copy()
        t0 = m.experiment_warmup_end_ms.iloc[0]
        m["third"] = ((m.draft_start_ms - t0) // 40000).clip(0, 2).astype(int)
        b = m.drop_duplicates(["seed", "verification_batch_id"])
        rate = m.groupby(["seed", "client_id"]).useful_tokens.sum() / 120.0
        m = m.join(rate.rename("rate"), on=["seed", "client_id"])
        lo = m.groupby("seed").apply(lambda d: d[d.rate == d.rate.min()].client_id.iloc[0])
        print(f"-- {pol}: gamma mean {m.gamma.mean():.2f}; share gamma<4 by third {[round((m[m.third == k].gamma < 4).mean(), 3) for k in range(3)]}; "
              f"gamma hist {m.gamma.value_counts(normalize=True).sort_index().round(3).to_dict()}")
        print(f"   batch size {b.verification_batch_size.mean():.2f}, Gamma {b.verification_batch_token_cost.mean():.1f}, svc {b.verification_batch_measured_service_ms.mean():.1f} ms, "
              f"wait {(m.batch_start_ms - m.server_arrival_ms).mean():.1f} ms, round {m.virtual_round_latency_ms.mean():.1f} ms, useful/round {m.useful_tokens.mean():.2f}")
        if pol == "lift":
            cut = m[m.gamma < 4]
            print(f"   rounds with gamma<4: z_queue==0 share {(cut.z_queue <= 1e-9).mean():.2f} (all rounds {(m.z_queue <= 1e-9).mean():.2f}); "
                  f"device_queue>0 share {(cut.device_queue > 1e-9).mean():.2f} (all {(m.device_queue > 1e-9).mean():.2f}); "
                  f"mean alpha_ucb cut {cut.alpha_ucb.mean():.3f} vs all {m.alpha_ucb.mean():.3f}; server_queue cut {cut.server_queue.mean():.1f} vs all {m.server_queue.mean():.1f}")
            sl = m[m.client_id.isin(set(lo.values))]
            print(f"   slowest clients {sorted(set(lo.values))}: gamma {sl.gamma.mean():.2f}, alpha_hat {sl.alpha_hat.mean():.3f}, round {sl.virtual_round_latency_ms.mean():.1f} ms, "
                  f"draft {sl.draft_latency_ms.mean():.1f}, wait {(sl.batch_start_ms - sl.server_arrival_ms).mean():.1f}, svc {sl.verification_batch_measured_service_ms.mean():.1f}, useful/round {sl.useful_tokens.mean():.2f}")
        else:
            sl = m[m.client_id.isin(set(lo.values))]
            print(f"   slowest clients {sorted(set(lo.values))}: gamma {sl.gamma.mean():.2f}, alpha_hat {sl.alpha_hat.mean():.3f}, round {sl.virtual_round_latency_ms.mean():.1f} ms, "
                  f"draft {sl.draft_latency_ms.mean():.1f}, wait {(sl.batch_start_ms - sl.server_arrival_ms).mean():.1f}, svc {sl.verification_batch_measured_service_ms.mean():.1f}, useful/round {sl.useful_tokens.mean():.2f}")
        print(f"   per-client rate p5 {np.percentile(rate, 5):.2f} median {rate.median():.2f} max {rate.max():.2f} spread(max-min) {(rate.max() - rate.min()):.2f}")
