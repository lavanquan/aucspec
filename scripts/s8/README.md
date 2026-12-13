# s8 runs: launch kit, native runs with tails 5, 8 and 9

This branch is the kit of the branch `s8-runs` with three new stages. The stages `smoke`, `agreement`,
`tailcheck`, `loadsweep` and `fanout_batchlog` are unchanged: run and package them from the first
worktree, with the README there. The stages `depthpair` and `depthgrid` of `s8-runs` are replaced and are
gone from this branch. Please do not launch them from the first worktree either.

**Run only `tailscan` now.** The stages `depthpair_tight` and `depthloads_tight` each wait for a message
that names them.

## 1. Setup (once): a second worktree, in a new shell

Jobs of the first worktree read its files while they run. Leave it as it is: no pull, no checkout there.
Use the new shell for this worktree only, and the old shell for the first one.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8b origin/s8-runs-2
```

**In every new shell, before any other command of this README:**

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8b
cd "$AUCSPEC_REPO"
```

The first jobs of the earlier stages stopped with `set AUCSPEC_REPO to the kit worktree`, because the
variable did not reach them. Now `submit_s8.sh` stops if `AUCSPEC_REPO` is missing or names another
worktree, and prints the line to run. A job always uses the worktree it was submitted from.

## 2. Run `tailscan`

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

## 3. What to send back

* `results/s8/packages/s8_tailscan_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/tailscan/jobs/*.out`.

Please keep the raw rounds CSVs (`results/s8/tailscan/runs/`), and please do not quote numbers from any
file or log in chat.

## 4. Later stages, only after their message

| Stage | Submit | Jobs, expected wall time |
|---|---|---|
| `depthpair_tight` | `bash scripts/s8/submit_s8.sh depthpair_tight go` | 1 job, about 4 to 5 h |
| `depthloads_tight` | `bash scripts/s8/submit_s8.sh depthloads_tight go` | 2 jobs (N = 16 and N = 128), about 1.5 h and 4.5 h |

Package and send them back as `tailscan`, with the stage name changed.

## 5. The runs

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

## 6. If a run fails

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
   skipped at once (exit 97). A new job beside a running one would take runs that have not started yet.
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
