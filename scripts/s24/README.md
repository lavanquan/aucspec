# s24 Run Kit: Clean Closed-Loop EAGLE-3 Head Server (M1 v2 + M2 N=128)

Runs the public EAGLE-3 draft heads (`7b_a`, `14b_a`, `32b_a`) inside the closed-loop vLLM 0.9.1 server:
- Single `heads_round_fast` call per round even when active client rows are non-contiguous (`fast_head.py`).
- Target `enable_prefix_caching=True` with exact 16-token prefix hidden-state reconstruction in `FastHeadWorker`.
- Three stages (8 jobs, 53 runs):
  1. `s24_first` (1 job, 4 GPUs, 45 min): pilot on `7b N=128`, `14b N=64`, `32b N=128` (seed 5201).
  2. `s24_m1` (5 jobs, 8 GPUs each, 90 min, gated on `s24_first`): `7b` & `14b` x `N=8,16,32,64` x 5 seeds (40 runs).
  3. `s24_m2` (2 jobs, 8 GPUs each, 90 min, gated on `s24_first`): `7b` & `32b` x `N=128` x 5 seeds (10 runs).

## Quick commands
```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s24
export SBATCH_NO_REQUEUE=1
cd "$AUCSPEC_REPO"
bash scripts/s24/submit_s24.sh
# After all 8 jobs finish:
bash scripts/s24/package_s24.sh
pawseyAccountBalance
```
