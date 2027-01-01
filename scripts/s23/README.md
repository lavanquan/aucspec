# s23 runs: launch kit (closed-loop EAGLE-3 head server)

Branch `s23-eagle3-loop` adds `scripts/s23/` only; nothing outside it is changed.
It runs ordinary decoding (`none`), emulated fast-client 1.5B drafting (`clients8`, `clients12`),
and server-side EAGLE-3 head drafting (`head2`..`head6`) inside the same vLLM 0.9.1 target
engine (using `scripts/s22/capture.py` and the Apache-2.0 heads already downloaded by `scripts/s22/fetch_heads.sh`).

## 1. Setup on a login node

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s23 <commit>
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s23
export SBATCH_NO_REQUEUE=1
cd "$AUCSPEC_REPO"
git rev-parse HEAD
git status --short
bash scripts/s22/fetch_heads.sh
```

## 2. Submit (6 jobs: 1 pilot + 5 gated main jobs)

```bash
bash scripts/s23/submit_s23.sh
```

- `s23_first` (1 job, 2 GPUs, 45 min): pilot on 7B and 14B (`N=8`, seed 5201).
- `s23_loop` (5 jobs, 8 GPUs each, 90 min): 7B and 14B (`N=8..64`, 5 seeds 5201..5205), gated on `s23_first`.

## 3. Pack and send

```bash
bash scripts/s23/package_s23.sh
pawseyAccountBalance
```
