"""B35: five more baselines under native one-pass verification, same setup as B25
(G=100, B_max=32, N16 q12 / N64 q9 / N128 q5 with 10 q/client, seeds 1-3). Per-policy flags copied from the fan-out main grid
(b12_vtc4, b11_slo, w2_tsx, w1_fg4fcfs, w1_tgt). All settings go via --set (saved in each run's YAML)."""
import os
D = "/scratch/pawsey1257/quanla"; OUT = f"{D}/s7_b35"; os.makedirs(OUT, exist_ok=True)
BB = "--set verification_batching.verify_token_budget=100 --set verification_batching.max_batch_size=32"
P = {
    "vtc": f"--policies fixed_gamma --set controller.fixed_gamma=4 --set verification_batching.scheduler=vtc {BB} --tag b35_vtc4",
    "ada": f"--policies fixed_slo --set controller.fixed_slo_mode=rate_floor --set controller.turbospec_exploration=true --set verification_batching.scheduler=fcfs {BB} --tag b35_slo",
    "tsx": f"--policies turbospec --set controller.turbospec_exploration=true --set verification_batching.scheduler=fcfs {BB} --tag b35_tsx",
    "fcfs": f"--policies fixed_gamma --set controller.fixed_gamma=4 --set verification_batching.scheduler=fcfs {BB} --tag b35_fg4fcfs",
    "tgt": f"--policies target_only --set verification_batching.scheduler=fcfs {BB} --tag b35_tgt",
}
C = {16: "--set simulation.questions_per_client=80 --set simulation.population_n_max=16 --cells 12.0:16",
     64: "--cells 9.0:64",
     128: "--set simulation.questions_per_client=10 --set simulation.population_n_max=128 --cells 5.0:128"}
L = lambda p, n: f"{P[p]} {C[n]} --seeds 1,2,3"
slots = {"1A": [("vtc", 64), ("vtc", 16)], "1B": [("vtc", 128), ("tgt", 16)],
         "2A": [("fcfs", 64), ("fcfs", 16)], "2B": [("fcfs", 128), ("tgt", 128)],
         "3A": [("ada", 64), ("ada", 16)], "3B": [("ada", 128), ("tgt", 64)],
         "4A": [("tsx", 64), ("tsx", 16)], "4B": [("tsx", 128)]}
for k, v in slots.items():
    open(f"{OUT}/b35_{k}.txt", "w").write("\n".join(L(p, n) for p, n in v) + "\n")
open(f"{OUT}/submit_b35.sh", "w").write(f"""#!/bin/bash
# B35: VTC-S, AdaSpec-S, TurboSpec-S, FCFS-SD, Target-only under the native verifier (b25 setup). 4 full-node jobs, 2 slots each.
cd {D}
for j in 1 2 3 4; do
  sbatch --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --time=5:00:00 --job-name=b35_$j \
    --output={OUT}/b35_${{j}}_%j.log {D}/seq_slots_wt_native.sh results/s7_b35_native_baselines {OUT}/b35_${{j}}A.txt {OUT}/b35_${{j}}B.txt
done
""")
os.chmod(f"{OUT}/submit_b35.sh", 0o755)
print("ok")
