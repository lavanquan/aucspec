# s21 runs: launch kit

This branch, `s21-target-process`, adds the folder `scripts/s21` and a few options to the scripts of `scripts/s19`, which do the runs.
Without these options the earlier commands do what they did.

- `check_timing.py --target-process own`, `placement_loop.py --target-process own`: the target model runs in one worker process, the
  scheduler and the draft model stay in the main program.
- `draft_timing.py`: `--target`, `--own-process none|target|draft`, `--eager-target`, `--one-thread`, `--draft-share`, `--more-until`,
  `--name`.

## 1. Setup, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new folder> <commit of the message>
export AUCSPEC_REPO=<new folder>
export SBATCH_NO_REQUEUE=1
cd "$AUCSPEC_REPO"
git rev-parse HEAD                     # prints the commit of the message
bash scripts/s8/python_env_s8.sh scripts/s21/preflight_s21.py     # last line PREFLIGHT OK
```

If the last line is another one, please stop and send the output. A line `32B absent` is no problem here. In every later shell, first
repeat the two lines with `export` and `cd "$AUCSPEC_REPO"`. Please do not change this worktree before everything is packed.

## 2. Submit

```bash
bash scripts/s21/submit_s21.sh         # 10 jobs
```

| Stage | Jobs | Time limit | Starts |
|---|---|---|---|
| `s21_first` | 1 job, 4 GPUs | 75 min | at once |
| `s21_steps` | 3 jobs, 8 GPUs each | 40 min | at once |
| `s21_loop` | 5 jobs, 8 GPUs each | 85 min | after `s21_first` |
| `s21_ordinary` | 1 job, 5 GPUs | 60 min | after `s21_first` |

- It runs the preflight again. If a check fails, if the worktree is changed, if a job of a stage is in the queue or if there is output
  already, nothing is submitted.
- If `sbatch` refuses one of the jobs, the script cancels those that it submitted in this call and says why. What to do then:
  1. Wait until `squeue --me` shows none of the cancelled jobs.
  2. If the script printed lines that begin with `mv results/s21/`, give these commands as they stand. They set the output of the
     cancelled jobs aside and delete nothing. If there is no such line, there is nothing to set aside.
  3. Remove the reason, for example a limit on the number of submitted jobs, and give the same submit command again.

  The submit command prints the `mv` lines again if they were forgotten. If it says `please keep`, please do not move or submit
  anything and send the output.
- The jobs of the last two stages first look at the runs of `s21_first`. If one of them is not good, each of these jobs ends early with
  lines that begin with `GATE CLOSED:`. Nothing has to be done about it.
- If this look gives no answer, for example because the file system is slow, the job tries again, three times in all, for at most ten
  minutes. If the last line of a job begins with `GATE WITHOUT ANSWER:`, nothing ran in this job, and `s21_first` may still be good.
  Please send this output at once and do not submit the job again by yourself.
- `bash scripts/s21/submit_s21.sh --dry-run` prints the `sbatch` commands and submits nothing.

## 3. Pack and send, when `squeue --me` shows none of the jobs any more, whatever their output says

```bash
bash scripts/s21/package_s21.sh        # last line PACKAGE OK
```

It prints one line for each run with its exit code and the first line of its `check.txt`, then the runs that failed, did not end or are
missing, then the packages. The line before the last one counts the runs. The last line is `PACKAGE OK` if everything that is there was
packed and can be read again, also if runs failed. Please send these lines and the files

- `results/s21/packages/<stage>.tar.gz` and `results/s21/packages/<stage>.tar.gz.sha256`, one pair for each stage with output.

Please do not submit a job again, and do not read, quote or post any time or rate from these runs. A package is never overwritten. If one
was made too early, delete the folder `results/s21/packages` and pack again.

## Files

`results/s21/<stage>/jobs/<stage>_<job>_<jobid>.out` is the output of a job: one line `<tag> exit=<code>` for each run. Each run has
`results/s21/<stage>/runs/<tag>/`, `<tag>.log` and `<tag>.meta`. The line `node=` of the meta file names the node; two jobs of a stage may
run on the same one.

| Code | Meaning |
|---|---|
| 0 | the run is good |
| 3 | a check of the run found a problem; the reason stands in its `check.txt` |
| 97 | the folder of the run was there already; nothing was touched |
| 99 | the line of the list cannot be read |
| 124, 137 | the run reached its time limit |
| none | the job ended before the run did |
| other | the script stopped; the reason stands in `<tag>.log` |

The `meta.json` of a run names its processes:

```json
"processes": {"asked": "target", "main_pid": 101, "target_pid": 102, "draft_pid": 101,
              "main_threads": 1, "target_threads": 1, "draft_threads": 1}
```

`asked` is the model that was asked to have a process of its own: `none`, `target` or `draft`. The numbers of the draft model are `null`
in a run without one. The runs of `s21_steps` also have `line` and `name`; their folder is `draft_<name>`.

## Dry run (no GPU, not needed for the runs)

The stages with stand-ins for GPU, models and clock. A dry run starts no worker process.

```bash
bash scripts/s19/run_slots.sh --dry-run s21_first scripts/s21/lists/first.txt
bash scripts/s19/run_slots.sh --dry-run s21_steps scripts/s21/lists/steps_1.txt scripts/s21/lists/steps_2.txt scripts/s21/lists/steps_3.txt
bash scripts/s21/run_gated.sh --dry-run s21_loop scripts/s21/lists/loop_1.txt     # and the other lists; needs the first one
bash scripts/s21/run_gated.sh --dry-run s21_ordinary scripts/s21/lists/ordinary.txt
bash scripts/s21/package_s21.sh --dry-run
```

The last line of the first four is `DRY RUN OK`. The output is in `results/s21/dry`. The gate refuses such a run in the place of a real one.

## Tests (CPU)

They need the packages of the job environment, vLLM 0.9.1 among them, and `pytest`:

```bash
python3 -m pytest -q scripts/s19/tests
python3 -m pytest -q scripts/s21/tests
```

The folder `lists` is written by `python3 scripts/s21/s21_common.py --write-lists`.
