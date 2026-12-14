# s8 runs: launch kit, native runs at N = 128: depth 4, depth 8 and lift

This branch is the kit of the branch `s8-runs-2` with one new stage, `operating_point_n128`. It is the only
stage to run from this worktree. All other stages belong to the two worktrees that exist already, with the
README there: `smoke`, `agreement`, `tailcheck`, `loadsweep` and `fanout_batchlog` to the first worktree
(`s8-runs`), `tailscan` and `depthpair_tight` to the second one (`s8-runs-2`). Please do not run them here.

The stage `depthloads_tight` of `s8-runs-2` is gone from this branch and is no longer needed. Please do not
launch it from the second worktree either.

## 1. Setup (once): a third worktree, in a new shell

Jobs of the other worktrees read their files while they run. Leave both as they are: no pull, no checkout
there. Use the new shell for this worktree only.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8c origin/s8-runs-3
```

**In every new shell, before any other command of this README:**

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8c
cd "$AUCSPEC_REPO"
```

`submit_s8.sh` stops if `AUCSPEC_REPO` is missing or names another worktree, and prints the line to run. A
job always uses the worktree it was submitted from.

## 2. Run `operating_point_n128`

One job, twelve runs, about 6.6 h. Submit it once. A second job waits until the first has ended.

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --stage operating_point_n128   # must end with: PREFLIGHT OK (12 runs)
bash scripts/s8/submit_s8.sh operating_point_n128 go
```

If preflight says `unknown stage`, `AUCSPEC_REPO` still names one of the other worktrees.

When the job has ended, its output file
`results/s8/operating_point_n128/jobs/operating_point_n128_1_<jobid>.out` holds twelve lines `<tag> exit=0`
and `=== SEQ_SLOTS_S8_DONE ===`. Then:

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py operating_point_n128 --population <population file>
```

`--population` takes the CSV of all 128 clients used for the earlier stages (give its full path). All
output is in `results/s8/` of this third worktree. Nothing is written into the other two.

## 3. What to send back

* `results/s8/packages/s8_operating_point_n128_all.tar.gz` and its `.sha256` file, unopened.
* The job output file `results/s8/operating_point_n128/jobs/*.out`.

Please keep the raw rounds CSVs (`results/s8/operating_point_n128/runs/`), and please do not quote numbers
from any file or log in chat.

## 4. The runs

All runs: native verifier, N = 128, 100 tokens per batch, GSM8K train split, 30 s warmup and 120 s window,
seeds 1 to 3. The last number of a tag is the seed.

| Arm | Depth set | Tail |
|---|---|---|
| static depth 4, once with each value of `max_batch_size` | 0 to 4 | 5 |
| static depth 8 | 0 to 8 | 9 |
| lift: `capacity_dpp` with V = 1100, `z_relative` and `z_load_damping` 0.8, as on 9 December | 0 to 8 | 9 |

A word between the tail and the seed stands for one setting:

| Word in the tag | Setting | Without the word |
|---|---|---|
| `max128` | `verification_batching.max_batch_size=128` | 32, as in the earlier stages |
| `zw50` | `controller.capacity_dpp.z_weight=50` | 50 in the static arms, 500 in the lift runs of 9 December |

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth4_n128_tail5_s1` | `native_static_depth4_n128_tail5_max128_s1` |
| 2 | `native_lift_n128_tail9_max128_zw50_s1` | `native_static_depth8_n128_tail9_max128_s1` |
| 3 | `native_static_depth8_n128_tail9_max128_s2` | `native_lift_n128_tail9_max128_zw50_s2` |
| 4 | `native_static_depth4_n128_tail5_max128_s2` | `native_static_depth4_n128_tail5_s2` |
| 5 | `native_static_depth4_n128_tail5_s3` | `native_static_depth4_n128_tail5_max128_s3` |
| 6 | `native_lift_n128_tail9_max128_zw50_s3` | `native_static_depth8_n128_tail9_max128_s3` |

`preflight.py` accepts the setting of a word only in a run whose tag has this word, and only with the value
given here. `sanity.txt` of each run now also gives its policy, depth set, request limit (`max_requests`) and
`z_weight`, read from the YAML of the run.

## 5. If a run fails

**Please send the job output file and wait for an answer before rerunning anything.** The two runs of one
row of the last table run side by side on purpose. When a run stops early, the later runs of its slot
start earlier and have another neighbour, so more than one row may need a rerun. The answer names the runs
to repeat. Then:

1. Move these runs out of `runs/`, keeping the files. `<jobid>` is the number in the name of the job output
   file of the failed attempt. Run this once for each run, with the exact tag.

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

## Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
```
