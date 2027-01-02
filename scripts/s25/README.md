# s25 Run Kit: Isolated 32B N=128 + Cell D Stateless Verifier up to g=16

Final compact stage (7 jobs, 11 runs):
1. `s25_first` (1 job, 1 GPU, 40 min): Cell D pilot (`7B N=64`, stateless verifier, `none`, `server4/8/12`, `clients8/12/16`, seed 5200).
2. `s25_m3` (1 job, 5 GPUs, 75 min, gated on `s25_first`): Cell D (`7B N=64`, seeds 5201..5205).
3. `s25_32b` (5 isolated 2-GPU jobs, 50 min each): clean `32B N=128` (1 run per 2-GPU job, seeds 5201..5205, using `scripts/s24/head_loop.py`).

## Quick commands
```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s25
export SBATCH_NO_REQUEUE=1
cd "$AUCSPEC_REPO"
bash scripts/s25/submit_s25.sh
# After all 7 jobs finish:
bash scripts/s25/package_s25.sh
pawseyAccountBalance
```
