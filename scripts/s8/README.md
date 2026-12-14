# s8 runs: launch kit

This file has two parts. **Part 1** is for the five stages of this branch, `s8-runs-5`. Part 2 is the README of the
branch `s8-runs-2` and is kept for its stages and for the steps after a failed run.

## Part 1: rerun of the WISP-S rows

**Run only the five `wisp_...` stages from this worktree.** Run all other stages from the worktrees they were
sent with.

162 runs in seven jobs. The settings are those of the rows of the paper: GSM8K test split, 96 new tokens, 30 s warmup
and 120 s window, seeds 1 to 3, and the same x and the same questions per client at each N. At seven loads
WISP-S also runs at a second target rate x, which stands in the tag (for example `_x6.12`).

### 1. Setup (once): a worktree of its own, in a new shell

Jobs of the other worktrees read their files while they run. Leave those worktrees as they are.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8e origin/s8-runs-5
```

**In every new shell, before any other command of this part:**

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8e
cd "$AUCSPEC_REPO"
```

Then check all lists. This starts no job:

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py     # must end with: PREFLIGHT OK (213 runs)
```

If preflight gives another number, `AUCSPEC_REPO` still names another worktree.

### 2. Submit

In this order. If GPU time is short, leave out whole stages from the end: first `wisp_native_budget`, then
`wisp_native_rest`. Please do not stop a stage halfway. Submit each stage once. A second job with the same stage and job
number waits until the first has ended, and then skips the runs that exist.

| Stage | Submit | Jobs, expected wall time |
|---|---|---|
| `wisp_fanout_high_load` | `bash scripts/s8/submit_s8.sh wisp_fanout_high_load go` | 2 jobs, 42 runs, about 4 h each |
| `wisp_native_n128` | `bash scripts/s8/submit_s8.sh wisp_native_n128 go` | 1 job, 21 runs, about 9 h |
| `wisp_fanout_grid` | `bash scripts/s8/submit_s8.sh wisp_fanout_grid go` | 2 jobs, 75 runs, about 5 h each |
| `wisp_native_rest` | `bash scripts/s8/submit_s8.sh wisp_native_rest go` | 1 job, 12 runs, about 4 h |
| `wisp_native_budget` | `bash scripts/s8/submit_s8.sh wisp_native_budget go` | 1 job, 12 runs, about 6 h |

When a job has ended, its file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=0` for
each run and `=== SEQ_SLOTS_S8_DONE ===`. If a run fails, see section 6 of part 2 and wait for an answer before
rerunning anything.

### 3. Package, one command per stage

When all jobs of a stage have ended. `<population file>` is the full path of `population_128_clients.csv`, as for the
earlier stages.

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_fanout_high_load --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_native_n128 --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_fanout_grid --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_native_rest --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_native_budget --population <population file>
```

Each run gives one line `<tag> packaged exit=0`. The word `problems` at the end of a line means that a file of the run
is missing or incomplete.

### 4. What to send back, for each stage

* `results/s8/packages/s8_<stage>_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/<stage>/jobs/*.out`.

Please send a stage as soon as it is packaged, keep the raw files in `results/s8/<stage>/runs/`, and do not quote
numbers from any file or log in chat.

### 5. The runs

| Arm in the tag | Policy and scheduler |
|---|---|
| `wisp_stop` | WISP-S: the batch ends at the first request that breaks the budget, the request limit or the earliest deadline |
| `wisp_nostop` | WISP-S without that stop: the batch is filled to the budget |
| `lift` | `capacity_dpp` with the aged knapsack |
| `static_depth4` | depth 4 with the aged knapsack |
| `fcfs_depth4` | depth 4 in arrival order |

| Stage | Verifier | N | Positions per batch | Arms |
|---|---|---|---|---|
| `wisp_fanout_high_load` | fan-out | 64 (job 1), 48 (job 2) | 100 | all five, the WISP-S arms at two targets |
| `wisp_native_n128` | native | 128 | 100 | all five, the WISP-S arms at two targets |
| `wisp_fanout_grid` | fan-out | 56, 32, 16, 8, 2 (job 1), 40, 24, 12, 4, 1 (job 2) | 100 | the two WISP-S arms. At a second target: the arm with the stop at N = 24 to 56, the arm without it at N = 56 |
| `wisp_native_rest` | native | 64, 16 | 100 | the two WISP-S arms |
| `wisp_native_budget` | native | 128 | 400, 200 (`_g400`, `_g200` in the tag) | the two WISP-S arms |

The fan-out lines of `lift`, `static_depth4` and `fcfs_depth4` join the arguments of the native runs of these arms with
the fan-out launcher, because the original fan-out lists are not in this repository. The arms are spread over
the two slots and change sides from seed to seed.

All settings of these stages are in `scripts/s8/reference/arm_lines_paper_rows.txt` (the arguments of each arm) and in the
`PAPER_` constants of `scripts/s8/s8_common.py`. `paper_lists.py` writes the list files from them.
`compare_run_config.py RUN_CONFIG TAG --stage STAGE` prints every setting in which the `run_config.json` of an older run
differs from the list line with that tag. The stage is needed because a tag is unique within a stage only: for example,
`fanout_static_depth4_n64_s1` is also a run of `fanout_batchlog`, with other settings. Runs and packages are kept apart by
the stage in their path.

The scheduler of WISP-S changed in this branch: see the commits "Correct the wisp scheduler" and "Use accepted over drafted
tokens for the expected tokens of scheduler wisp". Its constants are in each list line, and the variable `WISP_SERVICE_MS`
of the launchers is not read any more. Each WISP-S run also writes `wisp_decisions.csv`, one row per served request, and the
package holds it.

## Part 2: the stages of `s8-runs-2`, with their own worktree

This part is the README of `s8-runs-2` as it was sent, with "this branch" meaning that one and without one outdated
sentence in section 6. It starts no new run.

This branch is the kit of the branch `s8-runs` with three new stages. The stages `smoke`, `agreement`,
`tailcheck`, `loadsweep` and `fanout_batchlog` are unchanged: run and package them from the first
worktree, with the README there. The stages `depthpair` and `depthgrid` of `s8-runs` are replaced and are
gone from this branch. Please do not launch them from the first worktree either.

**Run only `tailscan` now.** The stages `depthpair_tight` and `depthloads_tight` each wait for a message
that names them.

### 1. Setup (once): a second worktree, in a new shell

Jobs of the first worktree read its files while they run. Leave it as it is: no pull, no checkout there.
Use the new shell for this worktree only, and the old shell for the first one.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8b origin/s8-runs-2
```

**In every new shell, before any other command of this part:**

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8b
cd "$AUCSPEC_REPO"
```

The first jobs of the earlier stages stopped with `set AUCSPEC_REPO to the kit worktree`, because the
variable did not reach them. Now `submit_s8.sh` stops if `AUCSPEC_REPO` is missing or names another
worktree, and prints the line to run. A job always uses the worktree it was submitted from.

### 2. Run `tailscan`

One job, six runs, about 2.5 to 3 h.

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py     # must end with: PREFLIGHT OK (51 runs)
bash scripts/s8/submit_s8.sh tailscan go
```

If preflight says 81 runs, `AUCSPEC_REPO` still names the first worktree.

When the job has ended, the file `results/s8/tailscan/jobs/tailscan_1_<jobid>.out` holds six lines
`<tag> exit=0` and `=== SEQ_SLOTS_S8_DONE ===`. Then:

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py tailscan --population <population file>
```

`--population` takes the CSV of all 128 clients used for the earlier stages (give its full path). All
output is in `results/s8/` of this second worktree. Nothing is written into the first one.

### 3. What to send back

* `results/s8/packages/s8_tailscan_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/tailscan/jobs/*.out`.

Please keep the raw rounds CSVs (`results/s8/tailscan/runs/`), and please do not quote numbers from any
file or log in chat.

### 4. Later stages, only after their message

| Stage | Submit | Jobs, expected wall time |
|---|---|---|
| `depthpair_tight` | `bash scripts/s8/submit_s8.sh depthpair_tight go` | 1 job, about 4 to 5 h |
| `depthloads_tight` | `bash scripts/s8/submit_s8.sh depthloads_tight go` | 2 jobs (N = 16 and N = 128), about 1.5 h and 4.5 h |

Package and send them back as `tailscan`, with the stage name changed.

### 5. The runs

All runs: native verifier, static depth, 100 tokens and at most 32 requests per batch, GSM8K train split,
30 s warmup and 120 s window. The depth set of a static arm of depth g is 0 to g, because a run needs a
tail of at least the largest depth of its set plus one. The tail and the depth are in the tag.

`tailscan`: depth 4, N = 64, seed 1. A tag that ends in `_repeat` is the second run of the same setting.

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth4_n64_tail5_s1` | `native_static_depth4_n64_tail8_s1` |
| 2 | `native_static_depth4_n64_tail9_s1` | `native_static_depth4_n64_tail5_s1_repeat` |
| 3 | `native_static_depth4_n64_tail8_s1_repeat` | `native_static_depth4_n64_tail9_s1_repeat` |

`depthpair_tight` (N = 64) and `depthloads_tight` (job 1 at N = 16, job 2 at N = 128): depth 4 at tail 5
beside depth 8 at tail 9, seeds 1 to 3. Depth 4 is in slot A for seeds 1 and 3 and in slot B for seed 2.

### 6. If a run fails

**Please send the job output file and wait for an answer before rerunning anything.** The two runs of one
row of a table (or of one seed) run side by side on purpose. When a run stops early, the later runs of its
slot start earlier and have another neighbour, so more than one row may need a rerun. The answer names the
runs to repeat. Then:

1. Move these runs out of `runs/`, keeping the files. `<jobid>` is the number in the name of the job output
   file of the failed attempt. Run this once for each run, with the exact tag: `<tag>*` would also take the
   run `<tag>_repeat`.

   ```bash
   D=results/s8/<stage>/set_aside/<jobid> && mkdir -p "$D" && mv results/s8/<stage>/runs/<tag>{,.log,.meta} "$D"/
   ```

   If the job was stopped before the run ended, there is no `.meta` file. `mv` says so and moves the rest.
2. When all jobs of the stage have ended, submit the stage again. Every run that is still in `runs/` is
   skipped at once (exit 97).
3. Package the stage into a new folder, because the first tarball is not overwritten. Keep the first one.

   ```bash
   bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py <stage> --population <population file> --dest results/s8/packages_repeat
   ```

   Send `results/s8/packages_repeat/s8_<stage>_all.tar.gz`, its `.sha256` file and the new job output files,
   and mention the `set_aside/<jobid>` folder.

Exit codes other than the run's own: 97 the output exists already, 98 the run left no
`smoke_summary.json`, 99 a list line without a usable tag.

### Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
```
