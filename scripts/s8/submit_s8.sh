#!/bin/bash
# usage: bash scripts/s8/submit_s8.sh STAGE [go [JOB]]
# Submits the jobs of one stage of scripts/s8/stages.txt: one sbatch per row, 8 GCDs, two slots
# (seq_slots_s8.sh). Stages marked "go" are submitted only with the word go, after a go message.
# If JOB is given as the third argument, only that job number of STAGE is submitted.
# Stages marked "repack" ran already and are only packed again: they are never submitted.
# Runs preflight.py on the stage first and submits nothing if it fails.
# Stages marked "closed" ran already from an earlier commit, or are not sent: they are never submitted.
# A stage s13_*, s15_* or s17_* is submitted only from a committed state: nothing is submitted if a tracked file is changed, or if there is
# an untracked file outside results/. Files that git ignores do not count.
# --dependency=singleton: a job waits until every earlier job of the same name (stage and job number) has
# ended, so a stage submitted twice does not share its runs between two jobs that run side by side.
# Output: results/s8/<STAGE>/ (runs/, logs/, jobs/<stage>_<job>_<jobid>.out).
STAGE=$1; GO=${2:-}; ONLY_JOB=${3:-}
[ -n "$STAGE" ] || { echo "usage: submit_s8.sh STAGE [go [JOB]]" >&2; exit 2; }
# With two kit worktrees on disk, AUCSPEC_REPO must name the one this script belongs to: the jobs run
# the code, the lists and the output folder of AUCSPEC_REPO.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but this script is in $HERE; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
K=scripts/s8
ROWS=$(awk -v s="$STAGE" '$1 !~ /^#/ && $1 == s' $K/stages.txt)
[ -n "$ROWS" ] || { echo "!! unknown stage $STAGE; stages: $(awk '$1 !~ /^#/ {print $1}' $K/stages.txt | sort -u | tr '\n' ' ')" >&2; exit 2; }
if awk '{print $5}' <<<"$ROWS" | grep -qx repack; then
  echo "!! stage $STAGE is only packed again, from the worktree where it ran: nothing was submitted (README, Pack again, no run)" >&2; exit 2
fi
if awk '{print $5}' <<<"$ROWS" | grep -qx closed; then
  echo "!! stage $STAGE is closed: nothing was submitted" >&2; exit 2
fi
if awk '{print $5}' <<<"$ROWS" | grep -qx go && [ "$GO" != go ]; then
  echo "!! stage $STAGE runs only after a go message: bash $K/submit_s8.sh $STAGE go" >&2; exit 2
fi
if [ -n "$ONLY_JOB" ]; then
  ROWS=$(awk -v j="$ONLY_JOB" '$2 "" == j ""' <<<"$ROWS")
  [ -n "$ROWS" ] || { echo "!! unknown job $ONLY_JOB for stage $STAGE; jobs: $(awk -v s="$STAGE" '$1 !~ /^#/ && $1 == s {print $2}' $K/stages.txt | tr '\n' ' ')" >&2; exit 2; }
fi
if [[ $STAGE == s13_* || $STAGE == s15_* || $STAGE == s17_* ]]; then
  CHANGED=$(git status --porcelain --untracked-files=no) \
    && NEW=$(git status --porcelain --untracked-files=all -- . ":(exclude)results") \
    && OTHER=$(git status --porcelain --untracked-files=all -- results ":(exclude)results/s8") \
    || { echo "!! git status failed in $AUCSPEC_REPO, so the state of the code is not known; nothing submitted" >&2; exit 1; }
  if [ -n "$CHANGED" ] || grep -q '^??' <<<"$NEW"; then
    echo "!! the worktree is changed; commit or remove this first, nothing submitted:" >&2
    { [ -z "$CHANGED" ] || printf '%s\n' "$CHANGED"; grep '^??' <<<"$NEW"; } >&2; exit 1
  fi
  if [ -n "$OTHER" ]; then
    printf '%s\n' "!! untracked files in results/ outside results/s8; the packages will say tree_clean=no:" "$OTHER" >&2
  fi
fi
bash $K/python_env_s8.sh $K/preflight.py --stage "$STAGE" || { echo "!! preflight failed; nothing submitted" >&2; exit 1; }
O=results/s8/$STAGE
mkdir -p "$O/jobs"
while read -r stage job mode time gate la lb; do
  LISTB=""; [ "$lb" != "-" ] && LISTB=$K/lists/$lb
  sbatch --parsable --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" --gres=gpu:8 \
    --dependency=singleton --time="$time" --job-name="s8_${stage}_$job" --output="$O/jobs/${stage}_${job}_%j.out" \
    $K/seq_slots_s8.sh "$mode" "$O" "$K/lists/$la" $LISTB \
    || { echo "!! sbatch failed for $stage job $job" >&2; exit 1; }
done <<<"$ROWS"
