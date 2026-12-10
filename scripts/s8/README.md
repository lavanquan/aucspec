# s8 runs: launch kit

Launch-only kit for a set of native and fan-out runs on Setonix. Every run is one
`scripts/v2_smoke.py` argument line (or one `agreement_by_position.py` line) in `lists/`, launched
in two 4-GCD slots per 8-GCD job, in the style of `scripts/s7/seq_slots_wt_native.sh`.

## 1. What this branch adds

Added files only, all under `scripts/s8/` and `legacy/tests/`, plus two changes to existing files
whose new behaviour is off unless a new config key is set. Every existing config and caller runs
as before.

| File | Change | Default |
|---|---|---|
| `legacy/src/edge_specsim/target_client.py` | `VLLMCandidateVerifier(..., native_tail=8)` passes the tail to the v1_native patch (until now always 8); the patch records its tail and raises if a later verifier in the same process asks for another one | 8, as before; the 7 existing callers pass no tail |
| `legacy/src/edge_specsim/simulator.py` | key `models.target_native_tail`: the tail of the run. With v1_native and a depth set whose largest depth g needs `tail >= g + 1`, a short tail raises at start-up when the key is set and only warns when it is not | key absent: tail 8 and a warning, the run goes on as today |
| `legacy/src/edge_specsim/simulator.py` | key `simulation.require_full_catalog`: raise at start-up if `load_samples` returns fewer prompts than `population_n_max x questions_per_client` (a short split otherwise ends a client's questions silently) | false: no check |

Every kit run sets both keys. The kit itself:

| File | Purpose |
|---|---|
| `stages.txt` | Jobs of each stage: mode, time limit, gate, list files |
| `lists/<stage>_<job>A.txt`, `..B.txt` | One run per line; the tag says what the run is, e.g. `native_static_depth8_n64_tail16_s1` |
| `seq_slots_s8.sh` | Launcher: `seq_slots_s8.sh MODE OUTDIR listA [listB]`. Reads the COMMON string and exports of `scripts/s7/seq_slots_wt_native.sh` (native) or `scripts/s7/seq_slots_wt_native_fanout.sh` (fanout) at run time |
| `submit_s8.sh` | `submit_s8.sh STAGE [go]`: preflight, then one `sbatch` per job of the stage |
| `python_env_s8.sh` | Runs `python3` in the environment of `scripts/run_v2_smoke.sh` (read from that file) |
| `preflight.py` | Builds every run's YAML without launching and checks it (section 3) |
| `agreement_by_position.py` | Target greedy continuation and draft argmax at every position, per prompt |
| `package_runs.py` | Reduces and seals the output of a stage into tarballs (section 5) |
| `reference/arm_lines_2026-12-09.txt` | The launch arguments of 9 December, used only by preflight |
| `s8_common.py`, `tests/` | Shared definitions; CPU tests |

## 2. Setup (once)

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin && git worktree add /scratch/pawsey1257/quanla/wt_s8 origin/s8-runs
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8
cd $AUCSPEC_REPO
```

Every new run uses the GSM8K **train** split, which must be in `HF_DATASETS_CACHE` (the job
environment is offline). If preflight reports that it cannot load the train split, fetch it once
on a login node with network:

```bash
bash scripts/s8/python_env_s8.sh -c 'import os; os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["HF_DATASETS_OFFLINE"] = "0"; from datasets import load_dataset; print(len(load_dataset("openai/gsm8k", "main", split="train")))'
```

It should print 7473.

## 3. Preflight (login node, no GPU)

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py
```

It must end with `PREFLIGHT OK (81 runs)`. For every line it builds the run YAML exactly as
`v2_smoke.py` would (the launch is stubbed), builds the YAML of the matching 9 December line with
the COMMON of that day, and diffs them: only the catalog, window, depth set, tail, N, x, seed and
output paths may differ. The launcher's exports are compared with those of that day too. It also
checks the layout (train split, full catalog, 116 questions per
client with `population_n_max` 64 up to N = 64, 58 with 128 above, the same x per load for every
arm) and that the catalog fits in the split. `submit_s8.sh` runs it again for its stage and submits
nothing if it fails.

## 4. Stages, in this order

Each command is run from `$AUCSPEC_REPO` with `AUCSPEC_REPO` exported. Output goes to
`results/s8/<stage>/`. Wall times are estimates.

| # | Stage | Submit | Jobs, expected wall time | Package when all its jobs have ended |
|---|---|---|---|---|
| 1 | `smoke` | `bash scripts/s8/submit_s8.sh smoke` | 1 job, about 0.5 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py smoke` |
| 2 | `agreement` | `bash scripts/s8/submit_s8.sh agreement` | 1 job, about 1 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py agreement` |
| 3 | `tailcheck` | `bash scripts/s8/submit_s8.sh tailcheck` | 1 job, about 1.5 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py tailcheck` |

**STOP after stage 3.** Send the three stages back (section 5) and launch nothing more until a go
message names the next stage. Each later stage needs its own go message, and `submit_s8.sh`
refuses it without the word `go`.

| # | Stage | Submit, only after its go message | Jobs, expected wall time | Package |
|---|---|---|---|---|
| 4 | `loadsweep` | `bash scripts/s8/submit_s8.sh loadsweep go` | 1 job, about 6 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py loadsweep` |
| 5 | `fanout_batchlog` | `bash scripts/s8/submit_s8.sh fanout_batchlog go` | 1 job, about 3 to 5 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py fanout_batchlog` |
| 6 | `depthpair` | `bash scripts/s8/submit_s8.sh depthpair go` | 1 job, about 4 to 5 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py depthpair` |
| 7 | `depthgrid` | `bash scripts/s8/submit_s8.sh depthgrid go` | 3 jobs (N = 16, 64, 128), about 6, 8 and 11 h | `bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py depthgrid` |

Stage 5 may not be needed at all; it runs only if its go message comes. `loadsweep` is packaged in
two tarballs, `s8_loadsweep_repeat` (one run) and `s8_loadsweep_main`.

If a client population CSV with columns `client_id, rtt, dfix, tau_d` (ms) is at hand, add
`--population <file>` to the package command; the per-client parameters of each run are then
compared with it, and clients beyond the file are counted as not in it.

### What a job prints

The job output `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line per run,
`<tag> exit=<code>`, and `=== SEQ_SLOTS_S8_DONE ===`. Everything a run prints goes to
`results/s8/<stage>/runs/<tag>.log`. Exit codes other than the run's own: 97 the run's output
exists already (the run is skipped, nothing is overwritten), 98 the run left no
`smoke_summary.json`, 99 a list line without a usable `--tag`.

### Rerunning a failed run

The two slots of a job run side by side on purpose: some runs are compared with the run beside them,
and every run was planned with a busy companion slot. A rerun therefore reruns its companion too.

1. Find the companion: the run of the other list of the same job that ran beside it (the
   `start_epoch` and `end_epoch` in `runs/<tag>.meta` overlap). The fixed pairs are:

   | Stage | Run | Companion |
   |---|---|---|
   | `tailcheck` | the tail-8 run | the tail-16 run |
   | `loadsweep` | `native_static_depth4_n16_tail8_s1_repeat` | `native_static_depth4_n56_tail8_s1` |
   | `fanout_batchlog` | depth 0 at a given N | depth 4 at the same N |
   | `depthpair` | depth 4, seed k | depth 8, seed k |

2. Move both runs aside, out of `runs/`, keeping the files, into a new folder named after the job of
   the failed attempt (the `job=` line of `runs/<tag>.meta`; the two runs of a pair share it). Each
   attempt then has its own folder, so a second rerun of the same pair never meets the first one:
   `D=results/s8/<stage>/set_aside/<jobid> && mkdir -p "$D" && mv results/s8/<stage>/runs/<tag>* "$D"/`
   (once for each of the two tags).
3. Submit the stage again. Every finished run is skipped at once with 97, so the two moved runs start
   together, one in each slot. Rerun one pair per submission.
4. Mention every rerun, and its `set_aside/<jobid>` folder, when sending the tarballs.

## 5. What to send back, per stage

* The tarballs of `results/s8/packages/` and their `.sha256` files, unopened. Each holds, per run,
  the reduced rounds file, `sanity.txt` (layout only: exit code, commit, clean tree, job, slot,
  companion run, tail, split, prompt catalog hash, population fingerprint, run-out counts; the
  clean-tree field leaves out only the kit's own output under `results/s8/`, and reads `unknown`
  if git could not report), the run log, YAML, `run_config.json`, `summary.json` and
  `smoke_summary.json`.
* The job output files `results/s8/<stage>/jobs/*.out` (exit codes only).

Please keep the raw rounds CSVs (`results/s8/<stage>/runs/`). Please do not quote numbers from any
file or log in chat.

## 6. Files requested by message

Files requested by message are sent the same way as the tarballs.

## Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
cd legacy && PYTHONPATH=src:. uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q tests/test_native_tail_and_full_catalog.py
```

`S8_NATIVE_LAUNCHER`, `S8_FANOUT_LAUNCHER` and `S8_SLOT_STAGGER` are test-only variables: the
launcher refuses to start if one of them is set without `S8_TEST=1`. `S8_PARTITION` and `S8_ACCOUNT`
change the `sbatch` partition and account of `submit_s8.sh` (default `gpu` and `pawsey1257-gpu`).
