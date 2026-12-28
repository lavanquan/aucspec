#!/bin/bash
# usage: bash scripts/s19/submit_s19.sh STAGE [JOB [again]]
#        bash scripts/s19/submit_s19.sh --dry-run STAGE     prints the sbatch commands and submits nothing
#   s19_check     1 job with 4 devices: checks and draft model, times and correct tokens
#   s19_check7    1 job with 1 device: today's check and repair A of the 7B target
#   s19_check14   1 job with 1 device: today's check of the 14B target, only if we ask for it
# "again": only if we ask for it, after a job that lost its node. Runs whose folder is there are skipped (exit 97).
# Runs preflight.py first and submits nothing if it fails or if the worktree is changed.
# --dependency=singleton: a job waits until every earlier job of the same name has ended.
# Output: results/s19/<STAGE>/ (runs/, jobs/<stage>_<job>_<jobid>.out).
DRY=""; [ "$1" = --dry-run ] && { DRY=1; shift; }
STAGE=$1; ONLY_JOB=${2:-}; AGAIN=${3:-}
usage(){ echo "usage: submit_s19.sh [--dry-run] s19_check|s19_check7|s19_check14 [JOB [again]]" >&2; exit 2; }
JOBS=1; TIME=0:50:00
case "$STAGE" in
  s19_check) GRES=gpu:4; LISTS=check.txt ;;
  s19_check7) GRES=gpu:1; LISTS=check7.txt ;;
  s19_check14) GRES=gpu:1; LISTS=check14.txt ;;
  *) usage ;;
esac
if [ -n "$ONLY_JOB" ]; then
  case " $JOBS " in *" $ONLY_JOB "*) JOBS=$ONLY_JOB ;; *) echo "!! stage $STAGE has no job $ONLY_JOB; jobs: $JOBS" >&2; exit 2 ;; esac
fi
[ $# -le 3 ] || usage
case "$AGAIN" in ''|again) ;; *) usage ;; esac
# With several kit worktrees on disk, AUCSPEC_REPO must name the one this script belongs to: the jobs run the code,
# the lists and the output folder of AUCSPEC_REPO.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but this script is in $HERE; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }

O=results/s19/$STAGE
if [ -z "$DRY" ]; then
  CHANGED=$(git status --porcelain --untracked-files=all -- . ":(exclude)results") \
    || { echo "!! git status failed in $AUCSPEC_REPO, so the state of the code is not known; nothing submitted" >&2; exit 1; }
  if [ -n "$CHANGED" ]; then
    printf '%s\n' "!! the worktree is changed; commit or remove this first, nothing submitted:" "$CHANGED" >&2; exit 1
  fi
  PREFLIGHT="--stage $STAGE"
  [ -n "$ONLY_JOB" ] && PREFLIGHT="$PREFLIGHT --job $ONLY_JOB"
  [ -n "$AGAIN" ] && PREFLIGHT="$PREFLIGHT --again"
  bash scripts/s8/python_env_s8.sh scripts/s19/preflight.py $PREFLIGHT || { echo "!! preflight failed; nothing submitted" >&2; exit 1; }
  mkdir -p "$O/jobs" || exit 1
fi
set -- $LISTS
for job in $JOBS; do
  ${DRY:+echo} sbatch --parsable --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" --gres="$GRES" \
    --dependency=singleton --time="$TIME" --job-name="${STAGE}_$job" --output="$O/jobs/${STAGE}_${job}_%j.out" \
    scripts/s19/run_slots.sh "$O" "scripts/s19/lists/${!job}" \
    || { echo "!! sbatch failed for $STAGE job $job" >&2; exit 1; }
done
