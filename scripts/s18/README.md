# s18 runs: launch kit

This branch, `s18-ordinary-decoding`, has two new parts. Nothing in the earlier kits is changed, except for one new argument of the
verifier (`tensor_parallel_size`, 1 by default).

- `ordinary_decoding.py`: the 7B target alone answers a fixed number of clients in a closed loop. 2 short test runs, then 35 runs in 5 jobs.
- `step_timing.py`: times of engine steps and of native checks for a target of 7B, 14B and 32B.

**Please do not read, quote or post any rate from these runs.** The job output shows only `<tag> exit=<code>`, and `check.txt` of a run says
`OK` or `PROBLEM`.

## 1. Setup (once): a worktree of its own, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse HEAD               # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s18/preflight.py     # last line: PREFLIGHT OK
```

If the last line is another one, please stop and send the output. The preflight also prints the folder with the 32B weights, or `32B absent`.
In every later shell, first repeat the two lines with `export` and `cd "$AUCSPEC_REPO"`. Please do not change or update this worktree before
all its stages are packed.

## 2. Submit

| Step | Command | Jobs | Time limit |
|---|---|---|---|
| 1 | `bash scripts/s18/submit_s18.sh s18_first` | 1 job, 8 GPUs | 1 h |
| 2 | `bash scripts/s18/submit_s18.sh s18_ordinary`, when the job of step 1 has ended | 5 jobs, 8 GPUs each | 20 min each |
| 3 | `bash scripts/s18/submit_s18.sh s18_32b`, only with complete 32B weights | 1 job, 3 GPUs | 45 min |

- Step 2 checks the two test runs of step 1 itself. If it refuses, please pack `s18_first`, send it, and submit nothing else.
- The 5 jobs of step 2 may run at the same time, in any order. `bash scripts/s18/submit_s18.sh s18_ordinary 1` submits only the first one.
- Every command runs the preflight first and submits nothing if a check fails or if the worktree is changed.
- The stage `s18_timing` repeats the timings of step 1. Please submit it only if we ask for it.

**32B weights.** If the preflight said `32B absent`, this command downloads them once (65.5 GB, public, no token), on a login or data node:

```bash
bash scripts/s18/fetch_32b.sh     # last line: 32B complete in <folder>
```

If `sbatch` refuses a job with 3 GPUs, the same job with 8:

```bash
mkdir -p results/s18/s18_32b/jobs
sbatch --partition=gpu --account=pawsey1257-gpu --gres=gpu:8 --time=0:45:00 --job-name=s18_32b_1 \
  --output=results/s18/s18_32b/jobs/s18_32b_1_%j.out \
  scripts/s18/run_slots.sh results/s18/s18_32b scripts/s18/lists/timing_32b.txt
```

If the 32B target does not load, its `check.txt` says so. That is a result: please pack it, and do not try again.

## 3. When a job has ended

Its output is `results/s18/<stage>/jobs/<stage>_<job>_<jobid>.out`: one line `<tag> exit=<code>` for each run, and
`=== S18_SLOTS_DONE ===` at the end.

| Code | Meaning |
|---|---|
| 0 | the run is good |
| 3 | a check of the run found a problem; the reason stands in its `check.txt` |
| 96 | not started, because two runs of this job had failed before |
| 97 | the folder of the run was there already; nothing was touched |
| 99 | the line of the list cannot be read |
| 124 | the run reached its time limit |
| other | the script stopped; the reason stands in `<tag>.log` |

**If the last line is absent or a run has another code than 0, please send the job output and do not submit the job again.** We answer with
what to do.

The times of a run are in `<tag>.meta`. If a job is stopped, that file has the start and no end. Please pack it as it is.

## 4. Pack and send, only after all jobs of a stage have ended

First check that `squeue --me` shows no job of the stage any more. A package made earlier lacks runs. Then:

```bash
bash scripts/s18/package_s18.sh <stage>     # s18_first, s18_ordinary or s18_32b
```

If a package was made too early, delete it and its `.sha256` file before you make the new one:

```bash
rm results/s18/packages/s18_<stage>.tar.gz results/s18/packages/s18_<stage>.tar.gz.sha256
```

Please send for each stage:

- `results/s18/packages/s18_<stage>.tar.gz` and its `.sha256` file,
- the job output files of the stage.

Please pack also if some runs failed. The script never overwrites a package. The run folders stay on the cluster.

## Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s18/tests
```

The folder `lists` is written by `python3 scripts/s18/s18_common.py --write-lists`.
