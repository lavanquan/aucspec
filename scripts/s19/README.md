# s19 runs: launch kit

This branch, `s19-check-timing`, adds the folder `scripts/s19`. Nothing in the earlier kits is changed.

- `check_timing.py`: times and correct tokens of a check of drafted tokens, for one target.
- `draft_timing.py`: times of the draft model on the GPU that holds the target.
- `placement_loop.py`: closed loop of the three placements (`none`, `server`, `clients`) on one GPU (or two GPUs for 32B).

**Please do not read, quote or post any time or rate from these runs.** The job output shows only `<tag> exit=<code>`. The first line of the
`check.txt` of a run says `OK`, `PROBLEM`, or `PROBLEM CHECK` with the name of a check whose tokens were not right.

## 1. Setup (once): a worktree of its own, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree, e.g. wt_s19> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse HEAD               # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s19/preflight.py     # last line: PREFLIGHT OK
```

If the last line is another one, please stop and send the output. A line `32B absent` is no problem for stages that do not use 32B. In every later
shell, first repeat the two lines with `export` and `cd "$AUCSPEC_REPO"`. Please do not change or update this worktree before all its
stages are packed. The worktree of the s18 runs and its output are not touched.

## 2. Submit

| Command | Jobs | Time limit |
|---|---|---|
| `bash scripts/s19/submit_s19.sh s19_check` | 1 job, 4 GPUs | 50 min |
| `bash scripts/s19/submit_s19.sh s19_check7` | 1 job, 1 GPU | 50 min |
| `bash scripts/s19/submit_s19.sh s19_check14`, only if we ask for it | 1 job, 1 GPU | 50 min |
| `bash scripts/s19/submit_s19.sh s19_pilot` | 1 job, 2 GPUs | 75 min |
| `bash scripts/s19/submit_s19.sh s19_loop` | 5 jobs, 8 GPUs each | 75 min |
| `bash scripts/s19/submit_s19.sh s19_today` | 2 jobs, 5 GPUs each | 30 min |
| `bash scripts/s19/submit_s19.sh s19_ordinary` | 1 job, 5 GPUs | 50 min |
| `bash scripts/s19/submit_s19.sh s19_context` | 2 jobs, 2 GPUs (job 1) and 3 GPUs (job 2) | 45 min (job 1), 50 min (job 2) |
| `bash scripts/s19/submit_s19.sh s19_32b_pilot`, only if D0 says yes | 1 job, 2 GPUs | 75 min |
| `bash scripts/s19/submit_s19.sh s19_32b`, only if D0 says yes | 5 jobs, 8 GPUs each | 75 min |

- The command runs the preflight first and submits nothing if a check fails or if the worktree is changed.
- Loop stages require a committed `scripts/s19/accepted_check.txt`; `s19_loop` also requires `s19_pilot` to be OK, K5 for 14B in `accepted_check.txt`, and a committed `scripts/s19/prediction.txt`.
- If `s19_check` (or `s19_check7` / `s19_check14` / `s19_context`) ran in an earlier worktree, set `export S19_CHECK_RESULTS=<earlier_wt>/results/s19` (colon-separated if split across two worktrees) so preflight can verify those runs without copying them.
- `bash scripts/s19/submit_s19.sh --dry-run STAGE` prints the `sbatch` commands and submits nothing.
- If a target does not load, its `check.txt` says so. That is a result: please pack it, and do not try again.

## 3. When the job has ended

Its output is `results/s19/<stage>/jobs/<stage>_<job>_<jobid>.out`: one line `<tag> exit=<code>` for each run, and
`=== S19_SLOTS_DONE ===` at the end.

| Code | Meaning |
|---|---|
| 0 | the run is good |
| 3 | a check of the run found a problem; the reason stands in its `check.txt` |
| 97 | the folder of the run was there already; nothing was touched |
| 99 | the line of the list cannot be read |
| 124 | the run reached its time limit |
| other | the script stopped; the reason stands in `<tag>.log` |

**Whatever the codes are, please pack the stage and send it, and do not submit the job again.** We answer with what to do.

The times of a run are in `<tag>.meta`. If a job is stopped, that file has the start and no end. Please pack it as it is.

## 4. Pack and send, only after the job has ended

First check that `squeue --me` shows no job of the stage any more. Then:

```bash
bash scripts/s19/package_s19.sh STAGE     # last line: PACKAGE OK
```

It writes the package, reads it again and prints one line for each run: `OK`; `PROBLEM`, if the run itself says that it did not work;
`NOT ENDED`; or `DAMAGED`, if something is wrong with the package. If the last line is `PACKAGE FAILED`, please send the package and these
lines all the same. `bash scripts/s19/package_s19.sh --check STAGE` checks a package that is there.

Please send:

- `results/s19/packages/s19_<STAGE>.tar.gz` and its `.sha256` file,
- the lines that the command printed.

The script never overwrites a package. The run folders stay on the cluster. If a package was made too early, delete it and its `.sha256`
file before you make the new one:

```bash
rm results/s19/packages/s19_<STAGE>.tar.gz results/s19/packages/s19_<STAGE>.tar.gz.sha256
```

## Dry run (no GPU, not needed for the runs)

A stage with stand-ins for GPU, models and clock, in a few minutes:

```bash
bash scripts/s19/run_slots.sh --dry-run s19_check scripts/s19/lists/check.txt     # last line: DRY RUN OK
bash scripts/s19/run_slots.sh --dry-run s19_pilot scripts/s19/lists/pilot.txt     # last line: DRY RUN OK
```

Its output is in `results/s19/dry` and can never pass as a package of real runs.

## Tests (CPU)

They need the packages of the job environment, vLLM 0.9.1 among them, and `pytest`:

```bash
python3 -m pytest -q scripts/s19/tests
```

The folder `lists` is written by `python3 scripts/s19/s19_common.py --write-lists`.
