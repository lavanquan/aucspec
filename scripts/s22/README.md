# s22 runs: launch kit

This branch, `s22-head-replay`, adds the folder `scripts/s22`. Nothing outside it is changed.

The runs replay recorded answers of the 7B, 14B and 32B targets through public draft heads (EAGLE-3), and time one round of a server that
drafts with such a head: the check of the target with its hidden states, and the drafts of the head.

## 1. Setup, in a new shell on a login node

```bash
cd <main clone>
git fetch origin
git worktree add <new folder> <commit of the message>
export AUCSPEC_REPO=<new folder>
export SBATCH_NO_REQUEUE=1
cd "$AUCSPEC_REPO"
git rev-parse HEAD                     # prints the commit of the message
bash scripts/s22/fetch_heads.sh        # 4.8 GB, last line HEADS COMPLETE
```

In every later shell, first repeat the two lines with `export` and `cd "$AUCSPEC_REPO"`. Please do not change this worktree before
everything is packed. Other runs may be in the queue at the same time.

## 2. Submit

```bash
bash scripts/s22/submit_s22.sh         # 4 jobs
```

| Stage | Jobs | Time limit | Starts |
|---|---|---|---|
| `s22_first` | 1 job, 6 GPUs | 60 min | at once |
| `s22_times` | 3 jobs, 4 GPUs each | 55 min | after `s22_first` |

- It runs a preflight first. After every failure the last lines say what is wrong and which command comes next. The script deletes and
  moves nothing itself.
- The jobs of `s22_times` first look at the two pilots of `s22_first`. If one of them is not good, each job ends early with lines that begin
  with `GATE CLOSED:`. Then please go on with section 3.
- If this look gives no answer, for example because the file system is slow, the job tries again, three times in all. If the last line of a
  job begins with `GATE WITHOUT ANSWER:`, nothing ran in this job. That line names the command to give.
- A single run, for example one that a broken node has stopped, is submitted with its name:
  `bash scripts/s22/submit_s22.sh times_7b_job2`. If there is output of it, the script prints the commands that set it aside. Please do this
  only if we ask for it.
- `bash scripts/s22/submit_s22.sh --dry-run` prints the `sbatch` commands and submits nothing.

## 3. Pack and send, when `squeue --me` shows none of the jobs any more, whatever their output says

```bash
bash scripts/s22/package_s22.sh        # last line PACKAGE OK
```

It prints one line for each run, then the runs that failed, did not end or are missing, then the files to send:
`results/s22/packages/<stage>.tar.gz` and `<stage>.tar.gz.sha256`. The package of `s22_first` holds saved states of about 200 MB. The last
line is `PACKAGE OK` if everything that is there was packed and can be read again, also if runs failed. Please do not read, quote or post
any number from these runs.

## Files

`results/s22/<stage>/jobs/` holds the outputs of the jobs, `results/s22/<stage>/runs/<tag>/`, `<tag>.log` and `<tag>.meta` those of the runs.
The names of the runs are `replay_<target>`, `pilot_<target>` and `times_<target>_job<job>`. The head of each program describes its files.

| Code | Meaning |
|---|---|
| 0 | the run is good |
| 3 | a check of the run found a problem; the reason stands in its `check.txt` |
| 97 | the folder of the run was there already; nothing was touched |
| 99 | the line of the list cannot be read |
| 124, 137 | the run reached its time limit |
| none | the job ended before the run did |
| other | the script stopped; the reason stands in `<tag>.log` |

| File | Content |
|---|---|
| `head_model.py` | the head: replay from many places of a known text, and rounds of a batch |
| `target_states.py` | hidden states of a target, layer by layer |
| `replay_heads.py`, `replay_rows.py` | the replay and its files |
| `capture.py` | the worker of vLLM that keeps the states and runs the heads |
| `time_heads.py`, `pilot_rows.py` | the timing and its files |
| `stand_in_heads.py` | small random models for tests and dry runs |
| `answers/` | the recorded answers: number of the prompt, its length, token ids |

The five heads are open to everyone under Apache 2.0. `heads.txt` names repository, revision, size and sha256 of each. Only
`config.json` and `model.safetensors` are loaded. The kit follows the shapes of the tensors.

## Dry run (no GPU, not needed for the runs)

```bash
bash scripts/s22/run_slots.sh --dry-run s22_first scripts/s22/lists/first.txt
bash scripts/s22/run_gated.sh --dry-run s22_times scripts/s22/lists/times_1.txt scripts/s22/lists/times_2.txt scripts/s22/lists/times_3.txt
bash scripts/s22/package_s22.sh --dry-run
```

The last line of the first two is `DRY RUN OK`. The output is in `results/s22/dry`.

## Tests (CPU)

They need the packages of the job environment, vLLM 0.9.1 among them, and `pytest`: `python3 -m pytest -q scripts/s22/tests`. The folder
`lists` is written by `python3 scripts/s22/s22_common.py --write-lists`.
