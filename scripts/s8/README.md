# s8 runs: launch kit

This branch, `s17-natural`, has runs in which an answer ends where the model ends it: at its end token, or at the limit of its stage. In all
earlier stages an answer stops at 96 tokens. This commit fills `NATURAL_SETTINGS` and writes the lists of the two main stages, 180 runs in
10 jobs: `s17_natural` and `s17_light`. **Please run them from the commit that the message names, and only after a go message.** The
sections below are for the pilot commit (`s17_pilot` and `s17_answers`) and earlier branches. Please leave their worktrees as they are.
Please submit nothing but `s17_natural` and `s17_light` from this worktree.

## Main runs with natural answers

Each job has two slots of four GPUs. Each stage has jobs, folders and a package of its own, so the stages do not touch each other or the
jobs of another branch. All 10 jobs may run at the same time, in any order.

### 1. Setup (once): a worktree of its own, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse --short=7 HEAD     # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --split-rows train=7473,test=1319,cnn_dailymail/test=11490     # last line: PREFLIGHT OK (1468 runs)
```

If the last command prints another last line, please stop and send the output. In every later shell, first repeat the lines with `export`
and `cd "$AUCSPEC_REPO"`.

### 2. Submit

```bash
bash scripts/s8/submit_s8.sh s17_natural go    # PREFLIGHT OK (90 runs), then 5 jobs, about 3.8 h each
bash scripts/s8/submit_s8.sh s17_light go      # PREFLIGHT OK (90 runs), then 5 jobs, about 2.0 h each
```

Each stage is submitted only from a committed state: if a tracked file is changed, or there is a new file outside `results/`, the command
names it and submits nothing. Submit each stage once. If a check fails, please send the output.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=<code>` per run and the
last line `=== SEQ_SLOTS_S8_DONE ===`. If that last line is absent, see "5. If a job dies" below. Please do not change or update this
worktree before its stages are packed: all runs of a stage must have the same commit.

### 3. Check and pack one stage, only after all jobs of this stage have ended

```bash
st=<stage>
P=results/s8/packages
mkdir -p "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${st}_overlap.txt"; echo "overlap exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py "$st" --dest "$P"
```

The check should print `overlap exit=0`, and every run `<tag> packaged exit=0`. Please run the packing also if the check prints
another code. A line that ends in ` problems` is no reason to run anything again: that run is in the package, with the reason in its
`sanity.txt`. The packing then ends with exit code 1. If it says `tarball exists, not overwritten`, the stage was packed before: please
pack it again with `--dest results/s8/packages_repeat` and send both packages. A line that begins with `!!` names a run that could only be
packed in part. The other runs are packed all the same: please send the package, and keep the raw files.

### 4. What to send back, for each stage

From the folder `P`, unopened: `s8_<stage>_all.tar.gz`, `s8_<stage>_all.tar.gz.sha256` and `s8_<stage>_overlap.txt`. Also the job output
files `results/s8/<stage>/jobs/*.out`. A stage can be sent alone as soon as it is packed. Please keep the raw files in
`results/s8/<stage>/runs/`, and please do not quote numbers from any file or log in chat.

### 5. The runs

All runs: fan-out verifier, limit of 512 new tokens (`natural`), a token budget of 100, at most 32 requests per batch, depth set 0 to 4,
`wait_for_all_drafts` on, warmup of 30 s and window of 120 s. All 18 runs of a seed run in the same job, with clients and questions drawn
by the seed (`drawn`).

| Stage | Jobs | Seeds | Clients | Arms |
|---|---|---|---|---|
| `s17_natural` | 5 | 5201 to 5205 | 40, 64 | LIFT-RA, LIFT-RA+, FCFS 4, fixed 2, fixed 3, WISP, GoodSpeed, Target-LIFT, windowed fairness |
| `s17_light` | 5 | 5201 to 5205 | 8, 16 | the same nine arms |

## Pilot of the natural answers

This section is for the earlier pilot commit (`s17_pilot` and `s17_answers`), with a worktree of its own. There, "this commit" means that
one, and its setup check prints `PREFLIGHT OK (1288 runs)`.

Each job has two slots of four GPUs. Both jobs may run at the same time, in any order, beside the jobs of other branches.

### 1. Setup (once): a worktree of its own, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse --short=7 HEAD     # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --split-rows train=7473,test=1319,cnn_dailymail/test=11490     # last line: PREFLIGHT OK (1288 runs)
```

Above the last line, two lines name `s17_natural` and `s17_light` as not checked. That is expected. If the last line is another one, please
stop and send the output. In every later shell, first repeat the lines with `export` and `cd "$AUCSPEC_REPO"`.

### 2. Submit

```bash
bash scripts/s8/submit_s8.sh s17_pilot go      # PREFLIGHT OK (2 runs), then 1 job, about 0.4 h
bash scripts/s8/submit_s8.sh s17_answers go    # PREFLIGHT OK (2 runs), then 1 job, about 0.5 h, at most 1.5 h
```

Each stage is submitted only from a committed state: if a tracked file is changed, or there is a new file outside `results/`, the command
names it and submits nothing. Submit each stage once. If a check fails, please send the output.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=<code>` per run and the
last line `=== SEQ_SLOTS_S8_DONE ===`. If that last line is absent, or a run ended with another code than 0, please do not submit the job
again before an answer. Please do not change or update this worktree before its stages are packed.

### 3. Check and pack, after the job of the stage has ended

```bash
P=results/s8/packages
mkdir -p "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py --stage s17_pilot results/s8/s17_pilot/runs > "$P/s8_s17_pilot_overlap.txt"; echo "overlap exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py s17_pilot --dest "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py s17_answers --dest "$P"
pawseyAccountBalance
```

The check should print `overlap exit=0`, and every run `<tag> packaged exit=0`. Please run the packing also if the check prints
another code. A line that ends in ` problems` is no reason to run anything again: that run is in the package, with the reason in its
`sanity.txt`. The packing then ends with exit code 1. If it says `tarball exists, not overwritten`, the stage was packed before: please
pack it again with `--dest results/s8/packages_repeat` and send both packages. A line that begins with `!!` names a run that could only be
packed in part. The other runs are packed all the same: please send the package, and keep the raw files.

### 4. What to send back

From the folder `P`, unopened: for both stages `s8_<stage>_all.tar.gz` and `s8_<stage>_all.tar.gz.sha256`, and `s8_s17_pilot_overlap.txt`.
Also the job output files `results/s8/<stage>/jobs/*.out` and the output of `pawseyAccountBalance`. Please keep the raw files in
`results/s8/<stage>/runs/`, and please do not quote numbers from any file or log in chat.

### 5. The runs

| Stage | Jobs | Seeds | Clients | Runs |
|---|---|---|---|---|
| `s17_pilot` | 1 | 5200 | 40 | the lag rule and a fixed depth of 2, side by side. Fan-out verifier, a warmup of 30 s, a window of 120 s, and the other settings of the stages below |
| `s17_answers` | 1 | none | none | the answers of the target model alone, up to 1024 tokens, and the agreement of the draft model at each position: 7424 questions of the train split and 1280 of the test split |

| Word in a tag | Meaning |
|---|---|
| `natural` | an answer ends at the end token of the model, or at the limit: 512 tokens in `s17_pilot`, 1024 in `s17_answers` |
| `drawn` | round trips, fixed delays, drafting speeds and questions drawn by the seed |

**The batch choice is faster than in the earlier branches, and its choices are the same.** It no longer visits states that no selection can
reach. `legacy/tests/test_batch_choice_same_as_reference.py` compares it with the former function.

The program also writes how long the server's own computations took in each round, in columns whose names begin with `work_`. They are a log
only: no simulated time and no choice reads them. `sanity.txt` counts the answers, how each ended, and their lengths, and names a problem
if one ended anywhere else than at the end token or at the limit of its stage.

## README of the second group of `s15-full`

This section and the next one are for that group, which has an earlier commit and a worktree of its own. There, "this commit" means that
one, and the count of its setup check holds in its own worktree only. In this commit its five stages are closed.

This branch, `s15-full`, has two groups of stages. This commit adds the second one, five stages with 223 runs in 20 jobs: `s15_steady`,
`s15_rtt200`, `s15_trace`, `s15_cnn` and `s15_mixed`. **Please run them from the commit that the message names, and only after a go
message.** The later sections are for the three stages of the first group, which have an earlier commit and a worktree of their
own. Please leave that worktree, and those of earlier branches, as they are. In this commit the stages of `s13` and of the first
group are closed: `submit_s8.sh` refuses them, so that nothing runs twice.

## Five stages from one commit

Each job has two slots of four GPUs. Each stage has jobs, folders and a package of its own, so the stages do not touch each other or the
jobs of another branch. All jobs may run at the same time, in any order.

### 1. Setup (once): a worktree of its own, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse --short=7 HEAD     # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --split-rows train=7473,test=1319,cnn_dailymail/test=11490     # last line: PREFLIGHT OK (1284 runs)
```

If the last command prints another last line, please stop and send the output. In every later shell, first repeat the lines with `export`
and `cd "$AUCSPEC_REPO"`.

### 2. Submit

```bash
bash scripts/s8/submit_s8.sh s15_steady go    # PREFLIGHT OK (115 runs), then 5 jobs, about 3.7 h each
bash scripts/s8/submit_s8.sh s15_rtt200 go    # PREFLIGHT OK (30 runs), then 2 jobs, about 3 h and 2 h
bash scripts/s8/submit_s8.sh s15_trace go     # PREFLIGHT OK (30 runs), then 5 jobs, about 3.4 h each
bash scripts/s8/submit_s8.sh s15_cnn go       # PREFLIGHT OK (18 runs), then 3 jobs, about 0.9 h each
bash scripts/s8/submit_s8.sh s15_mixed go     # PREFLIGHT OK (30 runs), then 5 jobs, about 2.8 h each
```

Each stage is submitted only from a committed state: if a tracked file is changed, or there is a new file outside `results/`, the command
names it and submits nothing. Submit each stage once. If a check fails, please send the output. `s15_cnn` reads the articles that
the stage `s13_cnn_fanout` used, from the same cache.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=<code>` per run and the
last line `=== SEQ_SLOTS_S8_DONE ===`. If that last line is absent, see section 5. Please do not change or update this worktree before
its stages are packed: all runs of a stage must have the same commit.

### 3. Check and pack one stage, only after all jobs of this stage have ended

`<population file>` is the full path of `population_128_clients.csv`, as for the earlier stages.

```bash
st=<stage>
P=results/s8/packages
mkdir -p "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${st}_overlap.txt"; echo "overlap exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py "$st" --dest "$P" --population <population file>
```

The check should print `overlap exit=0`, and every run `<tag> packaged exit=0`. Please run the packing also if the check prints
another code. A line that ends in ` problems` is no reason to run anything again: that run is in the package, with the reason in its
`sanity.txt`. The packing then ends with exit code 1. If it says `tarball exists, not overwritten`, the stage was packed before: please
pack it again with `--dest results/s8/packages_repeat` and send both packages. A line that begins with `!!` names a run that could only be
packed in part. The other runs are packed all the same: please send the package, and keep the raw files.

### 4. What to send back, for each stage

From the folder `P` of section 3, unopened: `s8_<stage>_all.tar.gz`, `s8_<stage>_all.tar.gz.sha256` and `s8_<stage>_overlap.txt`. Also
the job output files `results/s8/<stage>/jobs/*.out`. A stage can be sent alone as soon as it is packed. Please keep
the raw files in `results/s8/<stage>/runs/`, and please do not quote numbers from any file or log in chat.

### 5. If a job dies

This is for a job that has ended and whose `.out` file has no line `=== SEQ_SLOTS_S8_DONE ===`. **Please do not submit it again before
an answer.** The steps are those of the section "If a job dies" further below, in the README of `s12-pilot`; its sections 3 and 4 are
the sections 3 and 4 here.

### 6. The runs

All runs: fan-out verifier, 96 new tokens, a token budget of 100, at most 32 requests per batch, depth set 0 to 4, `wait_for_all_drafts`
on, and a warmup of 30 s. All arms of a seed run in the same job.

| Stage | Jobs | Seeds | Clients | Window | Arms |
|---|---|---|---|---|---|
| `s15_steady` | 5 | 5011 to 5015 | 8, 16, 40, 64 | 120 s | the lag rule with the added parts, windowed fairness at two scales, Target-LIFT, WISP-S, a fixed depth of 3 |
| `s15_rtt200` | 2 | 5021 to 5025 | 32 | 120 s | the lag rule with the added parts, windowed fairness, Target-LIFT, WISP-S, a fixed depth of 3, FCFS at depth 4 |
| `s15_trace` | 5 | 5031 to 5035 | 16, 48, 64, 24 in turn | 480 s | the same six |
| `s15_cnn` | 3 | 5041 to 5043 | 64 | 120 s | the same six |
| `s15_mixed` | 5 | 5051 to 5055 | 64 | 270 s | the same six |

| Word in a tag | Meaning |
|---|---|
| `add-k0.3half-first-stallfix-ratio` | the lag rule with four added parts, each named in the word. `SWITCHES` in `s8_common.py` has their settings |
| `add-k0.3half-first-shared-stallfix-ratio` | the four parts and `shared`: a client that joins starts with the acceptance measured over all clients |
| `beside` | no setting: the run has the settings of a run of the first group, in the job of the other arms |
| `betatuned` and a number | windowed fairness at this scale, with a window of 60 s; `betatuned` alone is a scale of 6e5 |
| `drawn` | round trips, fixed delays, drafting speeds and questions drawn by the seed, as in the first group |
| `cnn` | prompts of CNN/DailyMail |
| `dyn510`, `joinwarm3s`, `liftjoin` | clients join and leave during the run; the rule for clients that join, of windowed fairness and of Target-LIFT |
| `rtt200` | every client has a round trip of 200 ms |
| `mixed` | the first half of the clients drafts twice as fast, the second half at half the speed |
| `train`, `long300` | the long question list of 116 per client from the train split; a run of 300 s |

**One run for two arms.** With 64 clients the two scales of windowed fairness are equal, and the run is made once. `arm_names` in
`sanity.txt` then has both names.

## README of the first group of stages

This section and the next one are for the first group, which has an earlier commit of the branch `s15-full` and a worktree of its own.
There, "this commit" means that one, and the count of its setup check holds in its own worktree only. In the later commit its three stages
are closed.

It has three stages with 130 runs in 12 jobs: `s15_own`, `s15_mixed_own` and `s15_native_trace`. **Please run them
from the commit that the message names, and only after a go message.**

## Three stages from one commit

Each job has two slots of four GPUs. Each stage has jobs, folders and a package of its own, so the stages do not touch each other or the
jobs of another branch. All jobs may run at the same time, in any order.

### 1. Setup (once): a worktree of its own, in a new shell

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse --short=7 HEAD     # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --split-rows train=7473,test=1319,cnn_dailymail/test=11490     # last line: PREFLIGHT OK (1061 runs)
```

If the last command prints another last line, please stop and send the output. In every later shell, first repeat the lines with `export`
and `cd "$AUCSPEC_REPO"`.

### 2. Submit

```bash
bash scripts/s8/submit_s8.sh s15_own go            # PREFLIGHT OK (100 runs), then 5 jobs, about 3.4 h each
bash scripts/s8/submit_s8.sh s15_mixed_own go      # PREFLIGHT OK (20 runs), then 2 jobs, about 4.7 h each
bash scripts/s8/submit_s8.sh s15_native_trace go   # PREFLIGHT OK (10 runs), then 5 jobs, about 3.1 h each
```

Each stage is submitted only from a committed state: if a tracked file is changed, or there is a new file outside `results/`, the command
names it and submits nothing. Submit each stage once. If a check fails, please send the output.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=<code>` per run and the
last line `=== SEQ_SLOTS_S8_DONE ===`. If that last line is absent, see section 5. Please do not change or update this worktree before
its stages are packed: all runs of a stage must have the same commit.

### 3. Check and pack one stage, only after all jobs of this stage have ended

`<population file>` is the full path of `population_128_clients.csv`, as for the earlier stages.

```bash
st=<stage>
P=results/s8/packages
mkdir -p "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${st}_overlap.txt"; echo "overlap exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py "$st" --dest "$P" --population <population file>
```

The check should print `overlap exit=0`, and every run `<tag> packaged exit=0`. Please run the packing also if the check prints
another code. A line that ends in ` problems` is no reason to run anything again: that run is in the package, with the reason in its
`sanity.txt`. The packing then ends with exit code 1. If it says `tarball exists, not overwritten`, the stage was packed before: please
pack it again with `--dest results/s8/packages_repeat` and send both packages. A line that begins with `!!` names a run that could only be
packed in part. The other runs are packed all the same: please send the package, and keep the raw files.

### 4. What to send back, for each stage

From the folder `P` of section 3, unopened: `s8_<stage>_all.tar.gz`, `s8_<stage>_all.tar.gz.sha256` and `s8_<stage>_overlap.txt`. Also
the job output files `results/s8/<stage>/jobs/*.out`. A stage can be sent alone as soon as it is packed. Please keep
the raw files in `results/s8/<stage>/runs/`, and please do not quote numbers from any file or log in chat.

### 5. If a job dies

This is for a job that has ended and whose `.out` file has no line `=== SEQ_SLOTS_S8_DONE ===`. **Please do not submit it again before
an answer.** The steps are those of the section "If a job dies" further below, in the README of `s12-pilot`; its sections 3 and 4 are
the sections 3 and 4 here.

### 6. The runs

All runs: 96 new tokens, a token budget of 100, at most 32 requests per batch, `wait_for_all_drafts` on, and a warmup of 30 s. All arms of
a seed run in the same job.

| Stage | Jobs | Seeds | Clients | Verifier, depth set, window | Arms |
|---|---|---|---|---|---|
| `s15_own` | 5 | 5011 to 5015 | 8, 16, 40, 64 | fan-out, 0 to 4, 120 s | the lag rule with and without the added parts, FCFS at depth 4; from 16 clients on also 0.15 and 0.6 in place of 0.3; at 40 and 64 also `holdnever` |
| `s15_mixed_own` | 2 | 5051 to 5060 | 64 | fan-out, 0 to 4, 270 s | the lag rule with and without the added parts |
| `s15_native_trace` | 5 | 5071 to 5075 | 16, 64, 128, 32 in turn | native, 0 to 8, 480 s | the lag rule with and without the added parts |

| Word in a tag | Meaning |
|---|---|
| `add-k0.3half-first-stallfix-ratio` | the lag rule with four added parts, each named in the word. `SWITCHES` in `s8_common.py` has their settings |
| `add-k0.15half-first-stallfix-ratio`, `add-k0.6half-first-stallfix-ratio` | the same with another constant in the first part |
| `add-k0.3half-first-shared-stallfix-natratio` | the added parts under the native verifier, with the times of its batches, and `shared`: a client that joins starts with the acceptance measured over all clients |
| `holdnever` | the test that holds back a client that is ahead is off |
| `drawn` | round trips, fixed delays, drafting speeds and questions drawn by the seed |
| `mixed` | the first half of the clients drafts twice as fast, the second half at half the speed |
| `train`, `long300` | the long question list of 116 per client from the train split; a run of 300 s |
| `gmax8` | the depth set 0 to 8 |
| `natdyn510`, `cyc` | clients join and leave during the run; a client starts its questions again after the last one |

**Clients and questions of a seed.** In the runs with the word `drawn`, all arms of a seed have the same clients and the same questions, and
another seed has others. The line of such a run names the config file `scripts/s8/configs/drawn_<seed>.yaml`. The packager compares the
clients of the run with those of the seed. The sample ids are the same for all seeds, although the questions are not:
`prompt_catalog_sha256` in `sanity.txt` is the hash of all questions of a run in order, and it tells whether two runs had the same ones. All
other runs have the clients of the population file and the usual questions.

### 7. For a change of the kit

The settings of the rivals are in `ONE_SETTING` and `TUNED_SCALE` of `s8_common.py`. After a change of an arm or a setting there, run
`balanced_lists.py` and commit: it writes the lists and the config files `drawn_<seed>.yaml`. The stage `s15_native_steady` is closed: its lists are checked, and `submit_s8.sh` refuses it.

## README of the branch `s13-wait`

The next section is for the branch `s13-wait`, with a worktree of its own. There, "this branch" and "this commit" mean `s13-wait`. On the
branch `s15-full` all of these stages are closed, with the two of the earlier commit: `s13_fanout_smoke`, `s13_cnn_smoke`,
`s13_stall`, `s13_trace`, `s13_rtt200`, `s13_cnn_fanout`, `s13_mixed`, `s13_steady`, `s13_shorten_smoke` and `s13_light`.
`submit_s8.sh` refuses them.

This branch, `s13-wait`, has eight stages with 178 runs in 21 jobs: `s13_stall`, `s13_trace`, `s13_rtt200`, `s13_cnn_fanout`, `s13_mixed`,
`s13_steady`, `s13_shorten_smoke` and `s13_light`. **Each is sent on its own: run only the stages that the message names, from the commit that it
names, and only after a go message.** Only two of them may be started from this commit, see section 2. Two more stages, both with short
runs, belong to an earlier commit with a worktree and a README of its own; please leave that worktree as it is. The count of its
setup check holds in its own worktree only.

## Eight stages, each on its own

Each job has two slots of four GPUs. Each stage has jobs, folders and a package of its own, so the stages do not touch each other or the
jobs of another branch. All jobs may run at the same time.

### 1. Setup (once for each commit): a worktree of its own, in a new shell

A stage from the commit of an earlier message uses the worktree of that message. Leave the other worktrees as they are.

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> <commit named in the message>
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse --short=7 HEAD     # must print the commit named in the message
git status --short               # must print nothing
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --split-rows train=7473,test=1319,cnn_dailymail/test=11490     # last line: PREFLIGHT OK (911 runs)
```

If the last command prints a line that begins with `not checked:`, the program lacks a new part: please stop and send the output. In
every later shell, first repeat the lines with `export` and `cd "$AUCSPEC_REPO"`.

The jobs of `s13_cnn_fanout` read articles of CNN/DailyMail from the cache, without a network. `submit_s8.sh` checks first that they are
there. If it prints `Failed to load dataset`, nothing was submitted, and the split has to be fetched once, from a node with a network:

```bash
bash scripts/s8/python_env_s8.sh -c 'import os; os.environ["HF_HUB_OFFLINE"]="0"; from datasets import load_dataset; load_dataset("abisee/cnn_dailymail","3.0.0",split="test")'
```

If the short stages ran, the split is there already. The command prepares all splits, about 0.8 GB to download and 1.3 GB on disk. It is
not tested on the cluster.

### 2. Submit the stages that the message names

Only `s13_shorten_smoke` and `s13_light` are started from this commit. The other six stages are in the tree, but please do not submit them from here: each is
started from the commit that its own message names.

```bash
bash scripts/s8/submit_s8.sh s13_shorten_smoke go   # PREFLIGHT OK (2 runs), then 1 job, about 15 min
bash scripts/s8/submit_s8.sh s13_light go           # PREFLIGHT OK (10 runs), then 1 job, about 1.3 h
```

They are submitted only from a committed state: if a tracked file is changed, or there is a new file outside `results/`, the command
names it and submits nothing. Submit each stage once. If a check fails, please send the output.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=<code>` per run and the
last line `=== SEQ_SLOTS_S8_DONE ===`. If that last line is absent, see section 5. Please do not change or update this worktree before
its stages are packed: all runs of a stage must have the same commit.

### 3. Check and pack one stage, only after all jobs of this stage have ended

`<population file>` is the full path of `population_128_clients.csv`, as for the earlier stages.

```bash
st=<stage>
P=results/s8/packages
mkdir -p "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${st}_overlap.txt"; echo "overlap exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py "$st" --dest "$P" --population <population file>
```

The check should print `overlap exit=0`, and every run `<tag> packaged exit=0`. Please run the packing also if the check prints
another code. A line that ends in ` problems` is no reason to run anything again: that run is in the package, with the reason in its
`sanity.txt`. The packing then ends with exit code 1. If it says `tarball exists, not overwritten`, the stage was packed before: please
pack it again with `--dest results/s8/packages_repeat` and send both packages. A line that begins with `!!` names a run that could only be
packed in part. The other runs are packed all the same: please send the package, and keep the raw files.

### 4. What to send back, for each stage

From the folder `P` of section 3, unopened: `s8_<stage>_all.tar.gz`, `s8_<stage>_all.tar.gz.sha256` and `s8_<stage>_overlap.txt`. Also
the job output files `results/s8/<stage>/jobs/*.out`. A stage can be sent alone as soon as it is packed. Please keep
the raw files in `results/s8/<stage>/runs/`, and please do not quote numbers from any file or log in chat.

### 5. If a job dies

This is for a job that has ended and whose `.out` file has no line `=== SEQ_SLOTS_S8_DONE ===`. **Please do not submit it again before
an answer.** The steps are those of the section "If a job dies" further below, in the README of `s12-pilot`; its sections 3 and 4 are
the sections 3 and 4 here.

### 6. The runs

All runs: fan-out verifier, 96 new tokens, a token budget of 100, at most 32 requests per batch, depth set 0 to 4,
`wait_for_all_drafts` on. The window is 120 s after a warmup of 30 s; 480 s with `dyn510`, 270 s with `long300`, 420 s
with `long450`. In `s13_shorten_smoke` it is 60 s after a warmup of 15 s.

| Stage | Jobs | Seeds | Tags, without the seed |
|---|---|---|---|
| `s13_trace` | 5 | 3911 to 3915 | `fanout_lag_n64_sync_cap20_add-k0.3half-first-shared-stallfix-ratio_dyn510`, `fanout_lag_n64_sync_cap20_add-k0.3half-stallfix-ratio_dyn510`, `fanout_lag_n64_sync_cap20_dyn510`, `fanout_beta1_n64_sync_betatuned_joinwarm3s_dyn510` |
| `s13_rtt200` | 2 | 3921 to 3925 | `fanout_lag_n32_sync_cap20_add-k0.3half-first-stallfix-ratio_rtt200`, `fanout_lag_n32_sync_cap20_rtt200`, `fanout_fcfs_depth4_n32_sync_rtt200`, `fanout_beta1_n32_sync_betatuned3.5e5_rtt200` |
| `s13_cnn_fanout`, N = 48 | 5 | 4001 to 4005 | `fanout_lag_n48_sync_cap20_cnn`, `fanout_lag_n48_sync_cap20_add-k0.3half-first-stallfix-ratio_cnn`, `fanout_fcfs_depth0_n48_sync_cnn`, `fanout_lift_n48_sync_cnn_gsm8kset_x5.8`, `fanout_lift_n48_sync_cnn_x4` |
| `s13_cnn_fanout`, N = 64 | the same | 4001 to 4005 | `fanout_lag_n64_sync_cap20_cnn`, `fanout_lag_n64_sync_cap20_add-k0.3half-first-stallfix-ratio_cnn`, `fanout_fcfs_depth0_n64_sync_cnn`, `fanout_lift_n64_sync_cnn_gsm8kset_x5.1`, `fanout_lift_n64_sync_cnn_x3` |
| `s13_mixed` | 1 | 3931 to 3935 | `fanout_lag_n64_sync_cap20_add-k0.3half-first-stallfix-ratio_mixed_train_long300`, `fanout_lag_n64_sync_cap20_mixed_train_long300` |
| `s13_steady`, N = 24 | 5 | 3941 to 3945 | `fanout_lag_n24_sync_cap20_add-k0.3half-first-stallfix-ratio`, `fanout_lag_n24_sync_cap20`, `fanout_beta1_n24_sync_betatuned1e6`, `fanout_lift_n24_sync_x22.5` |
| `s13_steady`, N = 32 | the same | 3941 to 3945 | `fanout_lag_n32_sync_cap20_add-k0.3half-first-stallfix-ratio`, `fanout_lag_n32_sync_cap20`, `fanout_beta1_n32_sync_betatuned1e6`, `fanout_lift_n32_sync_x13.36` |
| `s13_steady`, N = 40 | the same | 3941 to 3945 | `fanout_lag_n40_sync_cap20_add-k0.3half-first-stallfix-ratio_train_long450`, `fanout_lag_n40_sync_cap20_train_long450`, `fanout_beta1_n40_sync_betatuned_train_long450`, `fanout_lift_n40_sync_train_x12.6` |
| `s13_stall` | 1 | 3951 to 3953 | `fanout_lag_n40_sync_cap20_stall20never`, `fanout_lag_n40_sync_cap20_stallfix_stall20never` |
| `s13_shorten_smoke` | 1 | 3961 to 3962 | `fanout_lag_n64_sync_cap20_add-k0.3half-first-shared-stallfix-ratio-shorten_dynsmoke` |
| `s13_light` | 1 | 3971 to 3975 | `fanout_lag_n16_sync_cap20`, `fanout_static_depth4_n16_sync` |

| Word in a tag | Meaning |
|---|---|
| `add-k0.3half-first-stallfix-ratio` | the lag rule with four added parts, each named in the word. `SWITCHES` in `s8_common.py` has their settings |
| `add-k0.3half-stallfix-ratio` | the same without the second part, first requests first |
| `add-k0.3half-first-shared-stallfix-ratio` | the four parts and `shared`: a client that joins starts with the acceptance measured over all clients |
| `add-k0.3half-first-shared-stallfix-ratio-shorten` | the four parts, `shared` and `shorten`: some drafts lose their last token if all waiting requests then fit into the batch |
| `stallfix` | only the third part: a client whose request does not arrive leaves the active set |
| `cnn`, `gsm8kset` | prompts of CNN/DailyMail, the first 1,280 articles of the shuffled test split; the arm keeps a value chosen for GSM8K |
| `dyn510`, `joinwarm3s` | clients join and leave during the run; windowed fairness with its rule for clients that join |
| `dynsmoke` | clients join at 30 s and at 45 s, and most leave at 60 s |
| `rtt200` | every client has a round trip of 200 ms |
| `mixed` | the first half of the clients drafts twice as fast, the second half at half the speed |
| `train`, `long300`, `long450` | the long question list of 116 per client from the train split; a run of 300 s; a run of 450 s |
| `betatuned`, `betatuned1e6`, `betatuned3.5e5` | windowed fairness at a scale of 6e5, 1e6 and 3.5e5 |
| `stall20never` | in its first round after 60 s, the request of client 20 never arrives |

**Drafted and verified tokens.** With `shorten`, `gamma` stays the number of drafted tokens. The number that was verified is
`gamma - lag_shorten_own_dropped`. A round with `accepted_length < gamma` can have lost its last token without a rejection: whoever counts
rejections, acceptance or verified positions from these runs must use `gamma - lag_shorten_own_dropped` in place of `gamma`. The columns
`lag_shorten_acted` and `lag_shorten_dropped` are of the whole batch.

**What `s13_shorten_smoke` has to show.** The stage only shows that this part works, and no rate of it is read. `check_shortened_run.py`
reads its package, away from the cluster, and prints PASS, FAIL or NO EVIDENCE for each of five checks of each run. This rule was written
before the first run, and changed once, before any run:

- A run passes if all five checks pass. It fails if check 1, 2, 3 or 5 fails. Otherwise it has no evidence: with fewer than 10 shortened
  batches, or with fewer than 10 batches on one side of the comparison of their times (check 4).
- A run that fails only check 4 also has no evidence, and the script says: look at the times. The time of a batch varies so much that
  this check would fail about one correct run in twenty. This and the number 10 in check 4, before 5, are what was changed.
- The stage passes if at least one run passes and no run fails. A run without evidence does not stop the other.
- If no run fails and none passes, the stage has no evidence, and it does not pass.
- A run that is not in the package, or that cannot be read, counts as a run that fails.

**What `s13_light` compares.** With 16 clients: does a fixed depth of 4 have more goodput than the lag rule, at nearly the same floor? The
two arms of a seed run side by side, with the same clients and the same questions. This was written before the first run:

- The primary comparison is fixed depth 4 over the lag rule: the ratio of the floors and the ratio of the goodputs, over the usual window of
  30 to 150 s. Both are means over the five paired seeds, with two-sided 95% intervals.
- A simulation expects a floor ratio of 0.970 and a goodput ratio of 1.089.
- The result is reported whatever it is. A seed with a missing or faulty run is named, and it is not replaced by another seed.
- The target rate is 9.7 in both arms. It does not decide who is served: 16 requests of at most 5 positions always fit into one batch.

On CNN/DailyMail every seed gives a client the same articles, as in the earlier stages: the spread over the seeds does not contain the
spread over articles.

### 7. For a change of the kit

`ADDED_SWITCHES` in `s8_common.py` is the only place where the contents of the added controller stand; `JOIN_SWITCHES` adds the part for stages with clients that join. After a change of an arm, write
the lists again with `cnn_lists.py` and `balanced_lists.py`, and commit. `check_program_tests.py` runs the tests of the program that skip
silently on an incomplete copy, and requires their exact number.

## README of the branch `s12-pilot`

The next section is for the branch `s12-pilot`, with a worktree of its own: the two stages `s12_depths_fanout` and
`s12_limits_native64`. There, "this branch" means `s12-pilot`, and the count of its setup check holds in its own worktree only.

## Request limits at native N = 64, fixed depths at fan-out N = 40 and 64

54 runs in five jobs, each with two slots of four GPUs and a time limit of 7 hours. No file of the program changed; only the kit
did. The jobs have names, folders and packages of their own, so they do not touch the jobs of another stage.

### 1. Setup (once): a worktree of its own, in a new shell

Leave the other worktrees as they are, above all the one with the jobs of `s11_g3_dynfair`. Please submit nothing from this
branch before both of those jobs have started: `squeue --me` shows `R` for them, or no longer shows them.

```bash
cd <main clone>
git fetch origin
git worktree add <new worktree> origin/s12-pilot
export AUCSPEC_REPO=<new worktree>
export SBATCH_NO_REQUEUE=1       # a job that loses its node is not started again by itself
cd "$AUCSPEC_REPO"
git rev-parse --short=7 HEAD     # must print the commit named in the message
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py --split-rows train=7473,test=1319     # last line: PREFLIGHT OK (720 runs)
```

In every later shell, first repeat the lines with `export` and `cd "$AUCSPEC_REPO"`.

### 2. Submit both stages, one directly after the other

```bash
bash scripts/s8/submit_s8.sh s12_depths_fanout go     # PREFLIGHT OK (30 runs), then 2 jobs, about 4 h and 2.5 h
bash scripts/s8/submit_s8.sh s12_limits_native64 go   # PREFLIGHT OK (24 runs), then 3 jobs, about 4.5 h each
```

The second command does not wait for the jobs of the first one. The five jobs do not depend on each other and can run at the same
time. Submit each stage once. If a check fails, nothing is submitted: please send the output.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=<code>` per run and
the last line `=== SEQ_SLOTS_S8_DONE ===`.

* The last line is there, and a run has another code than 0: the other runs went on, and this run is not repeated. Go on with
  section 3 and mention the run.
* The job has ended and the last line is absent, for example after a node failure or at the time limit: see section 5.
* A run printed `exit=97` when the stage was submitted for the first time: the job was started twice. Treat it as in section 5.

Please do not update this worktree (no `git pull`) before both stages are packed: all runs of a stage must have the same commit.

### 3. Check and pack one stage, only after all jobs of this stage have ended

A stage can be packed and sent while the other one still runs. `<population file>` is the full path of
`population_128_clients.csv`, as for the earlier stages.

```bash
st=s12_depths_fanout   # later, the same commands with st=s12_limits_native64
P=results/s8/packages
mkdir -p "$P"
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py --stage "$st" "results/s8/$st/runs" > "$P/s8_${st}_overlap.txt"; echo "overlap exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py "$st" --dest "$P" --population <population file>
```

The check should print `overlap exit=0`, and every run `<tag> packaged exit=0`. Please run the packing also if the check prints
another code. If the packing says `tarball exists, not overwritten`, for example because the stage was packed before all its jobs
had ended, set `P=results/s8/packages_repeat` and run the last three commands again.

### 4. What to send back, for each stage

From the folder `P` of section 3, unopened:

* `s8_<stage>_all.tar.gz` and `s8_<stage>_all.tar.gz.sha256`
* `s8_<stage>_overlap.txt`, the output of the check. It belongs to this archive, and the runs cannot be read without it.

Also the job output files `results/s8/<stage>/jobs/*.out`. Please keep the raw files in `results/s8/<stage>/runs/`, and please do
not quote numbers from any file or log in chat.

### 5. If a job dies

This is for a job that has ended (`squeue --me` no longer shows it) and whose `.out` file has no line
`=== SEQ_SLOTS_S8_DONE ===`. **Please do not submit it again before an answer:** the decision is recorded first. The other jobs go
on, and nothing is deleted.

1. Keep the record of the scheduler, set aside all runs of this job, the finished ones too, and pack them. The three values stand
   in the name of the job output file, `<stage>_<job>_<jobid>.out`.

   ```bash
   st=<stage>; j=<job>; id=<jobid>
   D="results/s8/$st/set_aside/$id"; P=results/s8/packages; A="s8_${st}_set_aside_$id.tar.gz"
   mkdir -p "$D" "$P"
   sacct -j "$id" --format=JobID%20,JobName%40,State%40,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList%20,Reason%60 > "$D/sacct.txt"
   cp "results/s8/$st/jobs/${st}_${j}_$id.out" "results/s8/$st/logs/run_meta_${id}_"*.txt "$D"/
   for tag in $(grep -oh -e '--tag [^ ]*' "scripts/s8/lists/${st}_${j}A.txt" "scripts/s8/lists/${st}_${j}B.txt" | cut -d' ' -f2); do
     for f in "$tag" "$tag.log" "$tag.meta"; do
       if [ -e "results/s8/$st/runs/$f" ]; then mv "results/s8/$st/runs/$f" "$D"/; fi
     done
   done
   tar -czf "$P/$A" -C "results/s8/$st/set_aside" "$id"
   (cd "$P" && sha256sum "$A" > "$A.sha256")
   ```

   A run that had not started has no files. Run this block once per job.
2. Send `sacct.txt`, the job output file, and `s8_<stage>_set_aside_<jobid>.tar.gz` with its `.sha256` file. If you know the cause,
   add a sentence on it. Please do not open the files of the runs. **Then wait for the answer.**
3. After the answer, and after all jobs of the stage have ended, submit the stage again from the same worktree:
   `bash scripts/s8/submit_s8.sh <stage> go`. The jobs whose runs are complete print `<tag> exit=97` for each run and end within
   minutes, and their runs stay as they are. The job that died runs again as a whole, with the same seeds.
4. When all these jobs have ended, run the commands of section 3 with `P=results/s8/packages_repeat`, and send the files of
   section 4 from that folder.

A job is repeated once. If it dies again, please send the new record and submit nothing.

### 6. The runs

All runs: a token budget of 100, 30 s warmup and 120 s window, `wait_for_all_drafts` on. `lag` is the lag rule with a surplus cap
of 20. A tag ends in `_s<seed>`.

`s12_limits_native64`: native verifier, N = 64, GSM8K train split, seeds 3701 to 3703, one job per seed.

| Tag | Depth set | Tail | Requests per batch | Target rate x |
|---|---|---|---|---|
| `native_lag_n64_tail8_sync_cap20` | 0 to 4 | 8 | 32 | not used |
| `native_lag_n64_tail8_sync_cap20_max12` | 0 to 4 | 8 | 12 | not used |
| `native_lag_n64_tail8_sync_cap20_max10` | 0 to 4 | 8 | 10 | not used |
| `native_wisp_stop_n64_tail8_sync_x10.8` | 0 to 4 | 8 | 32 | 10.8 |
| `native_lag_n64_tail9_sync_cap20_gmax8` | 0 to 8 | 9 | 32 | not used |
| `native_lag_n64_tail9_sync_cap20_gmax8_max6` | 0 to 8 | 9 | 6 | not used |
| `native_static_depth8_n64_tail9_sync_x15` | 0 to 8, always 8 | 9 | 32 | 15 |
| `native_wisp_stop_n64_tail9_sync_gmax8_x12.6` | 0 to 8 | 9 | 32 | 12.6 |

`s12_depths_fanout`: fan-out verifier, GSM8K test split, at most 32 requests per batch, depth set 0 to 4, seeds 3751 to 3753 in
job 1, 3754 and 3755 in job 2.

| Tag | Depth | Target rate x |
|---|---|---|
| `fanout_lag_n40_sync_cap20` | chosen by the rule | not used |
| `fanout_static_depth2_n40_sync_x12.6` | always 2 | 12.6 |
| `fanout_static_depth3_n40_sync_x5.04` | always 3 | 5.04 |
| `fanout_lag_n64_sync_cap20` | chosen by the rule | not used |
| `fanout_static_depth2_n64_sync_x7.65` | always 2 | 7.65 |
| `fanout_static_depth3_n64_sync_x5.61` | always 3 | 5.61 |

## README of earlier branches

The first section is for this branch, `s8-runs-7`: one new stage, `wisp_fanout_wait`. **Run only this stage from this
branch.** Everything after it is the README of the branch `s8-runs-6`, kept for its stages and for the steps after a failed
run; there, "this branch" means `s8-runs-6`, with its worktree `wt_s8f`. It has a check and three sections, and three parts
from earlier branches: Part 1 is for the four stages of the branch `s8-runs-5`, Part 2 is the README of the branch
`s8-runs-2`, and Part 3 is the README of `s8-runs-4`.

## Fan-out at N = 56 and 64, with and without the wait for drafts

One stage, `wisp_fanout_wait`, with the settings of the rows of the paper (Part 1): 36 runs in two jobs. It does not depend on
any other run.

### 1. Setup (once): a worktree of its own, in a new shell

Leave the other worktrees as they are.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8g origin/s8-runs-7
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8g
cd "$AUCSPEC_REPO"
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py     # must end with: PREFLIGHT OK (251 runs)
```

If preflight gives another number, `AUCSPEC_REPO` still names another worktree.

### 2. In every new shell, before any other command of this section

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8g
cd "$AUCSPEC_REPO"
```

### 3. Run

```bash
bash scripts/s8/submit_s8.sh wisp_fanout_wait go   # 2 jobs, 36 runs, time limit 8 h each
```

Submit the stage once. Please do not stop it once it has started. The command first checks the stage, and submits nothing
if the check fails. It must print `PREFLIGHT OK (36 runs)`. The earlier runs at these loads took 19 to 26 minutes each, and
each job has nine runs in each of its two slots. The limit leaves room for runs that take longer.

When a job has ended, the file `results/s8/wisp_fanout_wait/jobs/wisp_fanout_wait_<job>_<jobid>.out` holds one line
`<tag> exit=0` per run and `=== SEQ_SLOTS_S8_DONE ===`.

### 4. When both jobs have ended

The first command reads the logs of the runs and needs no GPU. The second one packs the runs.

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/check_draft_overlap.py results/s8/wisp_fanout_wait/runs > results/s8/wisp_fanout_wait/draft_overlap_$(date +%Y%m%d_%H%M%S).txt; echo "exit=$?"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_fanout_wait --population <population file>
```

`<population file>` is the full path of `population_128_clients.csv`, as for the earlier stages. Please run the second command
whatever the exit code of the first one is.

The first command writes one line per run. For a run with the setting on it says pass, or FAIL with the number of batches that
have a fault; for a run with the setting off it says only that the files were read. `exit=0`: every run was read and every run
with the setting on passes. `exit=1`: a run with the setting on fails. `exit=2`: a run is absent or cannot be checked. The
date and time in the file name keep the file of an earlier check when the command is repeated.

### 5. What to send back

* `results/s8/packages/s8_wisp_fanout_wait_all.tar.gz` and its `.sha256` file, unopened.
* `results/s8/wisp_fanout_wait/draft_overlap_*.txt`, every such file, and the line `exit=` of the first command.
* The job output files `results/s8/wisp_fanout_wait/jobs/*.out`.

Please keep the raw rounds CSVs (`results/s8/wisp_fanout_wait/runs/`), and please do not quote numbers from any file or log in
chat. If a run fails, see section 5 of Part 3 and wait for an answer before rerunning anything.

### 6. The setting

The drafts of all clients run in the same process as the verifier. `verification_batching.wait_for_all_drafts` says when a
batch may start:

* `false`, the default: a batch starts as soon as 32 requests (`max_batch_size`) can be served, also while other clients
  still commit or draft. With fewer requests it waits for the clients whose next request can still arrive in time.
  Every earlier run of this kit at these loads worked like this.
* `true`: the batch waits for these clients at every queue length. The wait takes wall time only: in virtual time a batch
  starts when the verifier is free and its requests have arrived, as before. The wait covers all drafting code of the
  process. It does not cover work that this code has already handed to a drafting GPU: one short forward pass per drafting
  GPU can still end there after the verify call has started. No log shows such a pass.

The value stands in the run YAML, in `run_config.json` and, as `all_drafts_first`, in `sanity.txt`. Any value other than
`true` or `false` stops the run. `true` also needs `causal_batching`, `causal_release_bound` and continuous dispatch, which
all these runs have.

The rounds file has two new columns for each batch, with the setting on and off:

* `verification_batch_eligible` is the number of requests in the server queue, the served ones included, whose arrival time
  is at or before the start of the batch in virtual time, counted when the batch is formed and before any is removed.
* `verification_batch_clients_drafting` is the number of clients whose commit or draft was not finished at that moment.

### 7. The runs

Fan-out verifier, GSM8K test split, a token budget of 100 and at most 32 requests per batch, 30 s warmup and 120 s window,
seeds 1 to 3, as in `wisp_fanout_high_load` and `wisp_fanout_mid_load`. At each load three arms: `lift` at the x of its row,
`lift` at a second target rate, and `wisp_stop` at its second target rate. Each runs with the setting on (`waiton` in the tag)
and off (`waitoff`). A line is the line of the same arm, load, target rate and seed in those two stages, with the setting
added and the word in the tag, and nothing else.

| N | x of `lift` | Second target rate of `lift` | Second target rate of `wisp_stop` |
|---|---|---|---|
| 56 | 5.4 | 6.48 | 9.72 |
| 64 | 5.1 | 6.12 | 6.12 |

The two runs of a row differ in the setting only.

Job 1 (N = 56):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `fanout_lift_n56_waiton_s1` | `fanout_lift_n56_waitoff_s1` |
| 2 | `fanout_lift_n56_waitoff_x6.48_s1` | `fanout_lift_n56_waiton_x6.48_s1` |
| 3 | `fanout_wisp_stop_n56_waiton_x9.72_s1` | `fanout_wisp_stop_n56_waitoff_x9.72_s1` |
| 4 | `fanout_lift_n56_waitoff_x6.48_s2` | `fanout_lift_n56_waiton_x6.48_s2` |
| 5 | `fanout_wisp_stop_n56_waiton_x9.72_s2` | `fanout_wisp_stop_n56_waitoff_x9.72_s2` |
| 6 | `fanout_lift_n56_waitoff_s2` | `fanout_lift_n56_waiton_s2` |
| 7 | `fanout_lift_n56_waiton_s3` | `fanout_lift_n56_waitoff_s3` |
| 8 | `fanout_wisp_stop_n56_waitoff_x9.72_s3` | `fanout_wisp_stop_n56_waiton_x9.72_s3` |
| 9 | `fanout_lift_n56_waiton_x6.48_s3` | `fanout_lift_n56_waitoff_x6.48_s3` |

Job 2 (N = 64):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `fanout_lift_n64_waitoff_s1` | `fanout_lift_n64_waiton_s1` |
| 2 | `fanout_lift_n64_waiton_x6.12_s1` | `fanout_lift_n64_waitoff_x6.12_s1` |
| 3 | `fanout_wisp_stop_n64_waitoff_x6.12_s1` | `fanout_wisp_stop_n64_waiton_x6.12_s1` |
| 4 | `fanout_lift_n64_waiton_x6.12_s2` | `fanout_lift_n64_waitoff_x6.12_s2` |
| 5 | `fanout_wisp_stop_n64_waitoff_x6.12_s2` | `fanout_wisp_stop_n64_waiton_x6.12_s2` |
| 6 | `fanout_lift_n64_waiton_s2` | `fanout_lift_n64_waitoff_s2` |
| 7 | `fanout_lift_n64_waitoff_s3` | `fanout_lift_n64_waiton_s3` |
| 8 | `fanout_wisp_stop_n64_waiton_x6.12_s3` | `fanout_wisp_stop_n64_waitoff_x6.12_s3` |
| 9 | `fanout_lift_n64_waitoff_x6.12_s3` | `fanout_lift_n64_waiton_x6.12_s3` |

### Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
PYTHONPATH=legacy/src:legacy uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q legacy/tests/test_wait_for_all_drafts.py
```

## Pack again, no run

The stages `wisp_fanout_grid` and `wisp_native_rest` ran in the worktree `wt_s8e` (Part 1). They are not run again.
Their runs are packed a second time with the packager of this branch, which keeps every number of the rounds file
exactly as the run wrote it, and writes no tarball if one number differs. `submit_s8.sh` and `preflight.py` refuse both
stages.

### 1. Setup (once): a worktree of its own, in a new shell

Leave the other worktrees as they are, and keep the run folders in `wt_s8e`: the packager reads them and writes
nothing there.

```bash
cd /software/projects/pawsey1257/quanla/aucspec
git fetch origin
git worktree add /scratch/pawsey1257/quanla/wt_s8f origin/s8-runs-6
```

### 2. Pack, one command per stage

The export comes first, so that the packager of this branch runs; with another worktree in `AUCSPEC_REPO` the scripts
stop and print the line to run. `<population file>` is the same file as for the first packing.

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8f
cd "$AUCSPEC_REPO"
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_fanout_grid --outdir /scratch/pawsey1257/quanla/wt_s8e/results/s8/wisp_fanout_grid --dest results/s8/packages_repack --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_native_rest --outdir /scratch/pawsey1257/quanla/wt_s8e/results/s8/wisp_native_rest --dest results/s8/packages_repack --population <population file>
```

Each run gives one line `<tag> packaged exit=0`. If a line says `<tag> missing`, the folder of that run is gone: please
say so before sending anything. If a line says `<tag> differs from its raw rounds file`, no tarball was written: please
send that output.

### 3. What to send back

* `results/s8/packages_repack/s8_<stage>_all.tar.gz` and its `.sha256` file, for both stages, unopened.

## Check of `s8-runs-6`, once

After the setup of `wt_s8f` (section Pack again, no run, step 1), and before any other command of this branch. This starts
no job:

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8f
cd "$AUCSPEC_REPO"
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py     # must end with: PREFLIGHT OK (215 runs)
```

If preflight gives another number, `AUCSPEC_REPO` still names another worktree.

## Second model pair, slower devices

Four stages of the second pair of models of Part 3, Llama-3.1-8B-Instruct (target) with Llama-3.2-1B-Instruct (draft),
from the same two folders, with emulated devices that draft 1.5 times slower: 32 runs in four jobs. They run from the
worktree `wt_s8f` of this branch (section Pack again, no run, step 1), and they do not depend on any other run.

### 1. In every new shell, before any other command of this section

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8f
cd "$AUCSPEC_REPO"
```

### 2. Run

Submit the stages in this order, each once. Please do not stop a stage once it has started.

```bash
bash scripts/s8/submit_s8.sh pair2_depths go      # 1 job, 12 runs, time limit 12 h
bash scripts/s8/submit_s8.sh pair2_curve_n16 go   # 1 job, 8 runs, time limit 6 h
bash scripts/s8/submit_s8.sh pair2_depths_n32 go  # 1 job, 6 runs, time limit 5 h
bash scripts/s8/submit_s8.sh pair2_curve_n32 go   # 1 job, 6 runs, time limit 5 h
```

Each command first checks its stage, and submits nothing if the check fails. It must print `PREFLIGHT OK (12 runs)`,
`PREFLIGHT OK (8 runs)`, `PREFLIGHT OK (6 runs)` and `PREFLIGHT OK (6 runs)`. If it says that the weights of a model
were not found, please do as in section 2 of Part 3.

When a job has ended, the file `results/s8/<stage>/jobs/<stage>_1_<jobid>.out` holds one line `<tag> exit=0` per run and
`=== SEQ_SLOTS_S8_DONE ===`. Then, one command per stage:

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py pair2_depths --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py pair2_curve_n16 --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py pair2_depths_n32 --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py pair2_curve_n32 --population <population file>
```

`<population file>` is the CSV of all 128 clients used for the earlier stages, also for these slower devices: the
packager divides the drafting time of each client by 1.5 before it compares.

### 3. What to send back, for each stage

* `results/s8/packages/s8_<stage>_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/<stage>/jobs/*.out`.

Each stage can be sent as soon as it is packaged. Please keep the raw rounds CSVs (`results/s8/<stage>/runs/`), and
please do not quote numbers from any file or log in chat. If a run fails, see section 5 of Part 3 and wait for an answer
before rerunning anything.

### 4. The runs

Native verifier, static depth, at most 20 requests per batch and a token budget of 20 times the depth plus one, GSM8K
train split, 30 s warmup and 120 s window, as in `pair2_batchtime`. The depth set of depth g is 0 to g and the tail is
g + 1. The word `slow1.5` in a tag stands for clients that draft at 13.333333333333334 to 40.0 tokens/s in place of 20
to 60: every client drafts 1.5 times slower, and its links, its fixed times and its questions stay the same.

`pair2_depths` (N = 128, then N = 16):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth4_n128_tail5_pair2_slow1.5_s1` | `native_static_depth8_n128_tail9_pair2_slow1.5_s1` |
| 2 | `native_static_depth8_n128_tail9_pair2_slow1.5_s2` | `native_static_depth4_n128_tail5_pair2_slow1.5_s2` |
| 3 | `native_static_depth4_n128_tail5_pair2_slow1.5_s3` | `native_static_depth8_n128_tail9_pair2_slow1.5_s3` |
| 4 | `native_static_depth8_n16_tail9_pair2_slow1.5_s1` | `native_static_depth4_n16_tail5_pair2_slow1.5_s1` |
| 5 | `native_static_depth4_n16_tail5_pair2_slow1.5_s2` | `native_static_depth8_n16_tail9_pair2_slow1.5_s2` |
| 6 | `native_static_depth8_n16_tail9_pair2_slow1.5_s3` | `native_static_depth4_n16_tail5_pair2_slow1.5_s3` |

`pair2_curve_n16` (N = 16). Row 4 has the settings of two runs of `pair2_depths`, with the same tags; the stage in the
path of a run and in its `sanity.txt` keeps them apart.

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth2_n16_tail3_pair2_slow1.5_s1` | `native_static_depth6_n16_tail7_pair2_slow1.5_s1` |
| 2 | `native_static_depth6_n16_tail7_pair2_slow1.5_s2` | `native_static_depth2_n16_tail3_pair2_slow1.5_s2` |
| 3 | `native_static_depth2_n16_tail3_pair2_slow1.5_s3` | `native_static_depth6_n16_tail7_pair2_slow1.5_s3` |
| 4 | `native_static_depth4_n16_tail5_pair2_slow1.5_s1` | `native_static_depth4_n16_tail5_pair2_slow1.5_s2` |

`pair2_depths_n32` (N = 32):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth8_n32_tail9_pair2_slow1.5_s1` | `native_static_depth4_n32_tail5_pair2_slow1.5_s1` |
| 2 | `native_static_depth4_n32_tail5_pair2_slow1.5_s2` | `native_static_depth8_n32_tail9_pair2_slow1.5_s2` |
| 3 | `native_static_depth8_n32_tail9_pair2_slow1.5_s3` | `native_static_depth4_n32_tail5_pair2_slow1.5_s3` |

`pair2_curve_n32` (N = 32):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `native_static_depth2_n32_tail3_pair2_slow1.5_s1` | `native_static_depth6_n32_tail7_pair2_slow1.5_s1` |
| 2 | `native_static_depth6_n32_tail7_pair2_slow1.5_s2` | `native_static_depth2_n32_tail3_pair2_slow1.5_s2` |
| 3 | `native_static_depth2_n32_tail3_pair2_slow1.5_s3` | `native_static_depth6_n32_tail7_pair2_slow1.5_s3` |

## Fan-out at N = 24 to 56

One stage, `wisp_fanout_mid_load`, with the settings of the rows of the paper (Part 1): 36 runs in two jobs. It runs
from the worktree `wt_s8f` of this branch (section Pack again, no run, step 1), and it does not depend on any other run.

### 1. In every new shell, before any other command of this section

```bash
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_s8f
cd "$AUCSPEC_REPO"
```

### 2. Run

```bash
bash scripts/s8/submit_s8.sh wisp_fanout_mid_load go   # 2 jobs, 36 runs, time limit 10 h each
```

Submit the stage once. Please do not stop it once it has started. The command first checks the stage, and submits nothing
if the check fails. It must print `PREFLIGHT OK (36 runs)`.

When a job has ended, the file `results/s8/wisp_fanout_mid_load/jobs/wisp_fanout_mid_load_<job>_<jobid>.out` holds one
line `<tag> exit=0` per run and `=== SEQ_SLOTS_S8_DONE ===`. When both jobs have ended:

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_fanout_mid_load --population <population file>
```

`<population file>` is the full path of `population_128_clients.csv`, as for the earlier stages.

### 3. What to send back

* `results/s8/packages/s8_wisp_fanout_mid_load_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/wisp_fanout_mid_load/jobs/*.out`.

Please keep the raw rounds CSVs (`results/s8/wisp_fanout_mid_load/runs/`), and please do not quote numbers from any file
or log in chat. If a run fails, see section 5 of Part 3 and wait for an answer before rerunning anything.

### 4. The runs

Fan-out verifier, GSM8K test split, a token budget of 100 and at most 32 requests per batch, 30 s warmup and 120 s
window, seeds 1 to 3, as in `wisp_fanout_grid`. At each load three arms: `lift` at the x of its row, `lift` at a second
target rate, and `wisp_stop` at its second target rate. A second target rate stands in the tag (for example `_x6.48`).

| N | x of `lift` | Second target rate of `lift` | Second target rate of `wisp_stop` |
|---|---|---|---|
| 56 | 5.4 | 6.48 | 9.72 |
| 40 | 6.3 | 9.45 | 9.45 |
| 32 | 7.6 | 9.12 | 11.4 |
| 24 | 7.9 | 11.85 | 9.48 |

The lines of `lift` at the x of its row and of `wisp_stop` are the lines of `wisp_fanout_grid` with the same tags; the
stage in the path of a run and in its `sanity.txt` keeps them apart. The line of `lift` at a second target rate is the
line of `lift` at the same load and seed with the tag and the x changed, and nothing else.

Job 1 (N = 56, then N = 32):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `fanout_lift_n56_s1` | `fanout_lift_n56_x6.48_s1` |
| 2 | `fanout_wisp_stop_n56_x9.72_s1` | `fanout_lift_n56_s2` |
| 3 | `fanout_lift_n56_x6.48_s2` | `fanout_wisp_stop_n56_x9.72_s2` |
| 4 | `fanout_lift_n56_s3` | `fanout_lift_n56_x6.48_s3` |
| 5 | `fanout_wisp_stop_n56_x9.72_s3` | `fanout_lift_n32_s1` |
| 6 | `fanout_lift_n32_x9.12_s1` | `fanout_wisp_stop_n32_x11.4_s1` |
| 7 | `fanout_lift_n32_s2` | `fanout_lift_n32_x9.12_s2` |
| 8 | `fanout_wisp_stop_n32_x11.4_s2` | `fanout_lift_n32_s3` |
| 9 | `fanout_lift_n32_x9.12_s3` | `fanout_wisp_stop_n32_x11.4_s3` |

Job 2 (N = 40, then N = 24):

| Order | Slot A | Slot B |
|---|---|---|
| 1 | `fanout_lift_n40_s1` | `fanout_lift_n40_x9.45_s1` |
| 2 | `fanout_wisp_stop_n40_x9.45_s1` | `fanout_lift_n40_s2` |
| 3 | `fanout_lift_n40_x9.45_s2` | `fanout_wisp_stop_n40_x9.45_s2` |
| 4 | `fanout_lift_n40_s3` | `fanout_lift_n40_x9.45_s3` |
| 5 | `fanout_wisp_stop_n40_x9.45_s3` | `fanout_lift_n24_s1` |
| 6 | `fanout_lift_n24_x11.85_s1` | `fanout_wisp_stop_n24_x9.48_s1` |
| 7 | `fanout_lift_n24_s2` | `fanout_lift_n24_x11.85_s2` |
| 8 | `fanout_wisp_stop_n24_x9.48_s2` | `fanout_lift_n24_s3` |
| 9 | `fanout_lift_n24_x11.85_s3` | `fanout_wisp_stop_n24_x9.48_s3` |

## Part 1: rerun of the WISP-S rows

This part is the README of `s8-runs-5` as it was sent, with "this worktree" meaning `wt_s8e`, and with `wisp_fanout_grid`
and `wisp_native_rest` pointing to the section Pack again, no run. It starts no new run: its four stages ran in `wt_s8e`.
Please do not submit `wisp_fanout_high_load` or `wisp_native_n128` from `wt_s8f`.

168 runs in six jobs. The settings are those of the rows of the paper: GSM8K test split, 96 new tokens, 30 s warmup
and 120 s window, seeds 1 to 3, and at each N the same x and the same questions per client. The fan-out runs with a fixed
depth have the x of their own original runs: 4.6333 at N = 48 and 4.0 at N = 64. At seven loads
WISP-S also runs at a second target rate x, which stands in the tag (for example `_x6.12`). At fan-out N = 48 and 64,
`lift` also runs at a second target rate in the same way: 6.96 at N = 48 and 6.12 at N = 64.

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
bash scripts/s8/python_env_s8.sh scripts/s8/preflight.py     # must end with: PREFLIGHT OK (219 runs)
```

If preflight gives another number, `AUCSPEC_REPO` still names another worktree.

### 2. Submit

In this order. Please do not stop a stage halfway. Submit each stage once. A second job with the same stage and job
number waits until the first has ended, and then skips the runs that exist.

| Stage | Submit | Jobs, expected wall time |
|---|---|---|
| `wisp_fanout_high_load` | `bash scripts/s8/submit_s8.sh wisp_fanout_high_load go` | 2 jobs, 48 runs, about 4.5 h each |
| `wisp_native_n128` | `bash scripts/s8/submit_s8.sh wisp_native_n128 go` | 1 job, 21 runs, about 9 h |
| `wisp_fanout_grid` | packed again only, see Pack again, no run | 2 jobs, 87 runs, ran |
| `wisp_native_rest` | packed again only, see Pack again, no run | 1 job, 12 runs, ran |

When a job has ended, its file `results/s8/<stage>/jobs/<stage>_<job>_<jobid>.out` holds one line `<tag> exit=0` for
each run and `=== SEQ_SLOTS_S8_DONE ===`. If a run fails, see section 6 of part 2 and wait for an answer before
rerunning anything.

### 3. Package, one command per stage

When all jobs of a stage have ended. `<population file>` is the full path of `population_128_clients.csv`, as for the
earlier stages.

```bash
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_fanout_high_load --population <population file>
bash scripts/s8/python_env_s8.sh scripts/s8/package_runs.py wisp_native_n128 --population <population file>
```

`wisp_fanout_grid` and `wisp_native_rest` are packed as in the section Pack again, no run.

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

| Stage | Verifier | N | Arms |
|---|---|---|---|
| `wisp_fanout_high_load` | fan-out | 64 (job 1), 48 (job 2) | all five, the WISP-S arms and `lift` at two targets |
| `wisp_native_n128` | native | 128 | all five, the WISP-S arms at two targets |
| `wisp_fanout_grid` | fan-out | 56, 32, 16, 8, 2 (job 1), 40, 24, 12, 4, 1 (job 2) | the two WISP-S arms. At a second target: the arm with the stop at N = 24 to 56, the arm without it at N = 56. `lift` at N = 24 to 56 |
| `wisp_native_rest` | native | 64, 16 | the two WISP-S arms |

The fan-out lines of `lift`, `static_depth4` and `fcfs_depth4` join the arguments of the native runs of these arms with
the fan-out launcher. They were compared with the `run_config.json` of the original runs at N = 48 and 64. The arms are
spread over the two slots and change sides from seed to seed.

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

## Part 3: the stages of `s8-runs-4`, with their own worktree

This part is the README of `s8-runs-4` as it was sent, with "this branch" meaning that one.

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

### 1. Setup (once): a worktree of its own, in a new shell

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

### 2. Run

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

### 3. What to send back, for each stage

* `results/s8/packages/s8_<stage>_all.tar.gz` and its `.sha256` file, unopened.
* The job output files `results/s8/<stage>/jobs/*.out`.

Each stage can be sent as soon as it is ready. Please keep the raw rounds CSVs (`results/s8/<stage>/runs/`), and please
do not quote numbers from any file or log in chat.

### 4. The runs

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

### 5. If a run fails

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

### Tests (CPU)

```bash
uv run --no-project --with pandas --with pyyaml --with numpy --with pytest python -m pytest -q scripts/s8/tests
```
