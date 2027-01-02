# s26: UltraChat Second-Workload Closed-Loop Validation (7B, N=8, 32, 128)

Tests whether the high-concurrency client-drafting advantage observed on GSM8K closes on open-ended chat (`UltraChat test_sft`, 3,000 SHA256-verified prompts in `scripts/s26/data/ultrachat_test_3k.jsonl.gz`) where client 1.5B acceptance yield drops to 3.0-4.0 tokens/round.

- `s26_first`: 1 job, 1 GPU (`0:35:00`) — pilot `7b N=128 seed 5200` (`none`, `head2`, `head4`, `clients4`, `clients8`).
- `s26_main`: 2 jobs, 8 GPUs + 7 GPUs (`0:50:00`, gated on `s26_first`) — `7b N=8, 32, 128` across 5 seeds (`5201..5205`), testing `none`, tuned EAGLE-3 head (`head3..5` at `N=8,32`, `head2..4` at `N=128`), and tuned client drafting (`clients4, clients8, clients12`).

## Run on Setonix

```bash
export AUCSPEC_REPO="$PWD"
bash scripts/s26/submit_s26.sh
# After all 3 jobs finish:
bash scripts/s26/package_s26.sh
```
