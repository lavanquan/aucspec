"""B34: WISP-S rerun with the fixed version (UCB early stop; settings in the config, not the environment).
(a) fan-out main grid 12 N x seeds 1-3 (wisp_service_ms 257 = 42 + 2.15*100);
(b) native N=16/64/128 (q=12/9/5), G=100, B_max=32 (wisp_service_ms 148 = 20 + 3.86*32 + 0.03*100);
(c) native N=128, G=200 (180) and G=400 (341), B_max=128. Selection log on for the N=64 cells."""
import os
D = "/scratch/pawsey1257/quanla"; OUT = f"{D}/s6_b34"; os.makedirs(OUT, exist_ok=True)


def W(G, B, svc, dbg=None):
    s = (f"--policies wisp --set verification_batching.scheduler=wisp --set verification_batching.verify_token_budget={G} "
         f"--set verification_batching.max_batch_size={B} --set verification_batching.wisp_service_ms={svc}")
    return s + (f" --set verification_batching.wisp_debug_csv={dbg}" if dbg else "")


Q16 = "--set simulation.questions_per_client=80 --set simulation.population_n_max=16"
Q24 = "--set simulation.questions_per_client=50 --set simulation.population_n_max=24"
Q128 = "--set simulation.questions_per_client=10 --set simulation.population_n_max=128"
X = {1: 20.0, 2: 11.3, 4: 11.2, 8: 10.6, 12: 10.3, 16: 9.7, 24: 7.9, 32: 7.6, 40: 6.3, 48: 5.8, 56: 5.4, 64: 5.1}
q = lambda n: Q16 if n <= 16 else (Q24 if n <= 24 else "")
fan = [(n, f"{W(100, 32, 257, f'{OUT}/edf_fanout_n64.csv' if n == 64 else None)} {q(n)} --tag b34_wisp --cells {X[n]}:{n} --seeds 1,2,3")
       for n in sorted(X, reverse=True)]
slots = [[] for _ in range(8)]; load = [0.0] * 8
for n, l in fan:
    i = load.index(min(load)); slots[i].append(l); load[i] += 1.0 + n / 64.0
AB = "AB"
for i, s in enumerate(slots):
    open(f"{OUT}/b34_fan_{i // 2 + 1}{AB[i % 2]}.txt", "w").write("\n".join(s) + "\n")
nat = [
    f"{W(100, 32, 148)} {Q16} --tag b34_wisp --cells 12.0:16 --seeds 1,2,3",
    f"{W(100, 32, 148, f'{OUT}/edf_native_n64.csv')} --tag b34_wisp --cells 9.0:64 --seeds 1,2,3",
    f"{W(100, 32, 148)} {Q128} --tag b34_wisp --cells 5.0:128 --seeds 1,2,3",
    f"{W(200, 128, 180)} {Q128} --tag b34_wispG200 --cells 5.0:128 --seeds 1,2,3",
    f"{W(400, 128, 341)} {Q128} --tag b34_wispG400 --cells 5.0:128 --seeds 1,2,3",
]
open(f"{OUT}/b34_nat_1A.txt", "w").write(nat[0] + "\n" + nat[1] + "\n")
open(f"{OUT}/b34_nat_1B.txt", "w").write(nat[2] + "\n")
open(f"{OUT}/b34_nat_2A.txt", "w").write(nat[3] + "\n")
open(f"{OUT}/b34_nat_2B.txt", "w").write(nat[4] + "\n")
open(f"{OUT}/submit_b34.sh", "w").write(f"""#!/bin/bash
# B34: WISP-S (fixed: UCB early stop; settings in the config). 4 fan-out jobs + 2 native jobs.
cd {D}
for j in 1 2 3 4; do
  sbatch --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --time=4:00:00 --job-name=b34_fan_$j \\
    --output={OUT}/b34_fan_${{j}}_%j.log {D}/seq_slots_wt_native_fanout.sh results/s6_b34_wisp_fanout {OUT}/b34_fan_${{j}}A.txt {OUT}/b34_fan_${{j}}B.txt
done
for j in 1 2; do
  sbatch --parsable --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --time=5:00:00 --job-name=b34_nat_$j \\
    --output={OUT}/b34_nat_${{j}}_%j.log {D}/seq_slots_wt_native.sh results/s7_b34_wisp_native {OUT}/b34_nat_${{j}}A.txt {OUT}/b34_nat_${{j}}B.txt
done
""")
os.chmod(f"{OUT}/submit_b34.sh", 0o755)
print("fan-out slot loads", [round(v, 2) for v in load])
