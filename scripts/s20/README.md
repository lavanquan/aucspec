# s20 Setonix Run Kit (ACM SIGMETRICS 2027 Revision)

This kit adds the symmetric server draft-length grid (`server2`, `server12`) and the unified `open check` controller and global-switching benchmark on Setonix, while leaving all `s19` stage lists and results unchanged.

## Terms

- **Open check (`open`):** persistent-key-value verification engine from `scripts/s19/open_answer.py`.
- **Service unit (SU):** Setonix GPU billing unit (128 SUs per 2-GCD MI250X GPU-hour).
- **Virtual clock:** simulated serving time advanced by measured GPU batch times, emulated client/network delays, and measured controller CPU selection time (`work_*_ms`).

## Code changes included in this git revision

1. `legacy/src/edge_specsim/verification_queue.py`: exact uniform-cost fast sorting inside `VerificationQueue._select_knapsack`, guarded by the existing floating-point rounding margin so results remain identical to the 2D knapsack dynamic program.
2. `legacy/src/edge_specsim/verification_batcher.py` and `legacy/src/edge_specsim/simulator.py`: opt-in `bill_controller_work` (default `False`) to add measured controller CPU work onto the virtual clock, and opt-in `isolate_gc` (default `False`) to run `gc.disable()` during timed GPU calls with periodic unbilled collection.
3. `legacy/src/edge_specsim/lag_rule.py`: opt-in `adaptive_t_out` (default `False`) using `max(2000.0, 4.0 * mean_batch_ms + 2.0 * max_client_own_ms)` to prevent live-client evictions during long batches.
4. `scripts/s19/s19_common.py` and `scripts/s19/placement_loop.py`: added `--arms server_grid` running `server2` and `server12` without modifying `pair` or `all`.

## Run order on Setonix

Create a clean worktree on Setonix (leaving `wt_s19*` unchanged), set `AUCSPEC_REPO`, and run in this order:

```bash
export AUCSPEC_REPO=$PWD

# 1. Preflight check
bash scripts/s8/python_env_s8.sh scripts/s20/preflight_s20.py --stage s20_server_grid_7b14b
bash scripts/s8/python_env_s8.sh scripts/s20/preflight_s20.py --stage s20_server_grid_32b

# 2. Priority 1a: symmetric server2/server12 grid (~1,920 SUs total)
bash scripts/s20/submit_s20.sh s20_server_grid_7b14b
bash scripts/s20/submit_s20.sh s20_server_grid_32b

# 3. Budget checkpoint BEFORE submitting controller jobs
pawseyAccountBalance

# 4. Priority 1b and 1c: open-check controller and 510 s switching trace (~11,520 SUs)
bash scripts/s20/submit_s20.sh s20_opencheck_ctrl
bash scripts/s20/submit_s20.sh s20_opencheck_switch

# 5. Package finished stages
bash scripts/s20/package_s20.sh s20_server_grid_7b14b
bash scripts/s20/package_s20.sh s20_server_grid_32b
bash scripts/s20/package_s20.sh s20_opencheck_ctrl
bash scripts/s20/package_s20.sh s20_opencheck_switch
```
