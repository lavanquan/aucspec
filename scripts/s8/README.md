# s8 runs: launch kit, second model pair and slower devices

**Run only these three stages from this branch:**

* `pair2_agreement` and `pair2_batchtime`: a second pair of models, Llama-3.1-8B-Instruct (target) with
  Llama-3.2-1B-Instruct (draft), read from the folders `Meta-Llama-3.1-8B-Instruct` and `Llama-3.2-1B-Instruct` in
  `/software/projects/pawsey1257/quanla/specplan-models/huggingface/`.
* `slower_devices`: the first pair, `Qwen/Qwen2.5-7B-Instruct` with `Qwen/Qwen2.5-1.5B-Instruct`, with the standard
  emulated devices and with devices that draft at half their speed.

The other stages in `stages.txt` are those of the branch `s8-runs-2`, unchanged: run and package them from their own
worktrees, with the README there.

The three stages do not depend on each other or on any other run. They can be submitted at once, also while other jobs
run.

## 1. Setup (once): a worktree of its own, in a new shell

Jobs read the files of their worktree while they run. Leave the other worktrees as they are: no pull, no checkout there.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8d origin/s8-runs-4
```

**In every new shell, before any other command of this README:**

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8d
cd "$AUCSPEC_REPO"
```

`submit_s8.sh` stops if `AUCSPEC_REPO` is missing or names another worktree, and prints the line to run. A job always
uses the worktree it was submitted from.

## 2. Run

```bash
bash scripts/s8/submit_s8.sh pair2_agreement go     # 1 job, 1 run, about 15 min
bash scripts/s8/submit_s8.sh pair2_batchtime go     # 1 job, 8 runs, about 3 h
bash scripts/s8/submit_s8.sh slower_devices go      # 1 job, 18 runs, about 5.5 h
```

Submit each stage once. A second job of the same stage waits until the first has ended.

Each command first checks its stage, and submits nothing if the check fails. It must print `PREFLIGHT OK (1 runs)`,
`PREFLIGHT OK (8 runs)` and `PREFLIGHT OK (18 runs)`.

**If it says that the weights of a model were not found, or that files are missing:** please stop and do not download or
change anything. The message names the model and the folder that was searched. Send it, together with the name or path
under which the models of the stage lie on the cluster. The answer is a new commit.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_1_<jobid>.out` holds one line `<tag> exit=0` per run and
`=== SEQ_SLOTS_S8_DONE ===`. Then:

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py pair2_agreement
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py pair2_batchtime --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py slower_devices --population <population file>
```

`--population` takes the CSV of all 128 clients used for the earlier stages (129 lines; give its full path), also for the
runs with slower devices. All output is in `results/s8/` of this worktree.

## 3. What to send back, for each stage

* `results/s8/packages/s8_<stage>_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/<stage>/jobs/*.out`.

Each stage can be sent as soon as it is ready. Please keep the raw rounds CSVs (`results/s8/<stage>/runs/`), and please
do not quote numbers from any file or log in chat.

## 4. The runs

`pair2_agreement`: one run, `agreement_train_pair2`. At each position of the target's greedy answer, whether the draft
gives the same token. 7424 prompts of the GSM8K train split, 192 tokens each.

`pair2_batchtime`: native verifier, static depth, at most 20 requests per batch and a token budget of 20 times the depth
plus one, GSM8K train split, 30 s warmup and 120 s window. The depth set of depth g is 0 to g and the tail is g + 1.

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth4_n8_tail5_pair2_s1` | `native_static_depth4_n8_tail5_pair2_s2` |
| 2 | `native_static_depth4_n48_tail5_pair2_s1` | `native_static_depth4_n48_tail5_pair2_s2` |
| 3 | `native_static_depth4_n96_tail5_pair2_s1` | `native_static_depth8_n96_tail9_pair2_s2` |
| 4 | `native_static_depth8_n96_tail9_pair2_s1` | `native_static_depth4_n96_tail5_pair2_s2` |

The word `pair2` in a tag stands for exact settings (`VARIANTS` in `s8_common.py`): the two models, the 20 requests and
the token budget. The check refuses any other value, and refuses the word in any other stage. The configuration is
`scripts/s8/configs/pair2.yaml`, the one of the earlier stages with the two models changed to the paths of their folders.

`slower_devices`: native verifier, static depth, a token budget of 100 and at most 128 requests per batch, GSM8K train
split, the same window, depth sets and tails as above, seeds 1 to 3. The configuration and the models are those of the
earlier stages.

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth8_n16_tail9_max128_slow2_s1` | `native_static_depth4_n16_tail5_max128_slow2_s1` |
| 2 | `native_static_depth8_n16_tail9_max128_s1` | `native_static_depth4_n16_tail5_max128_s1` |
| 3 | `native_static_depth4_n16_tail5_max128_s2` | `native_static_depth8_n16_tail9_max128_s2` |
| 4 | `native_static_depth4_n16_tail5_max128_slow2_s2` | `native_static_depth8_n16_tail9_max128_slow2_s2` |
| 5 | `native_static_depth8_n16_tail9_max128_slow2_s3` | `native_static_depth4_n16_tail5_max128_slow2_s3` |
| 6 | `native_static_depth8_n16_tail9_max128_s3` | `native_static_depth4_n16_tail5_max128_s3` |
| 7 | `native_static_depth4_n128_tail5_max128_slow2_s1` | `native_static_depth8_n128_tail9_max128_slow2_s1` |
| 8 | `native_static_depth8_n128_tail9_max128_slow2_s2` | `native_static_depth4_n128_tail5_max128_slow2_s2` |
| 9 | `native_static_depth4_n128_tail5_max128_slow2_s3` | `native_static_depth8_n128_tail9_max128_slow2_s3` |

The word `max128` stands for the 128 requests. The word `slow2` stands for clients that draft at 10 to 30 tokens/s in
place of 20 to 60: every client drafts at half its usual speed, and its links, its fixed times and its questions stay
the same. The drafting time is emulated, so these runs need no other setup.

## 5. If a run fails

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

   Leave out `--population <population file>` for `pair2_agreement`.
   Send `results/s8/packages_repeat/s8_<stage>_all.tar.gz`, its `.sha256` file and the new job output files,
   and mention the `set_aside/<jobid>` folder.

Exit codes other than the run's own: 97 the output exists already, 98 the run left no
`smoke_summary.json`, 99 a list line without a usable tag.

## Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
```
