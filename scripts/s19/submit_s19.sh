#!/bin/bash
# usage: bash scripts/s19/submit_s19.sh STAGE [JOB [again]]
#        bash scripts/s19/submit_s19.sh --dry-run STAGE     prints the sbatch commands and submits nothing
#   s19_check      1 job, 4 GPUs: checks and draft model, times and correct tokens
#   s19_check7     1 job, 1 GPU: today's check and repair A of the 7B target
#   s19_check14    1 job, 1 GPU: today's check of the 14B target, only if we ask for it
#   s19_pilot      1 job, 2 GPUs: pilot closed loop (7B at 8, 14B at 64, seed 5200)
#   s19_loop       5 jobs, 8 GPUs each: main closed loop (7B and 14B, 8/16/32/64, seeds 5201 to 5205)
#   s19_today      2 jobs, 5 GPUs each: today's check at 7B (16 and 64 clients, seeds 5201 to 5205)
#   s19_ordinary   1 job, 5 GPUs: ordinary client at 14B, 64 clients, seeds 5201 to 5205
#   s19_context    2 jobs, 2 GPUs (job 1) and 3 GPUs (job 2): long contexts (14B and 32B at 300 and 2000)
#   s19_32b_pilot  1 job, 2 GPUs: 32B pilot closed loop (64 clients, seed 5200), only if D0 says yes
#   s19_32b        5 jobs, 8 GPUs each: 32B closed loop (8/16/32/64, seeds 5201 to 5205), only if D0 says yes
# "again": only if we ask for it, after a job that lost its node. Runs whose folder is there are skipped (exit 97).
# Runs preflight.py first and submits nothing if it fails or if the worktree is changed.
# --dependency=singleton: a job waits until every earlier job of the same name has ended.
# Output: results/s19/<STAGE>/ (runs/, jobs/<stage>_<job>_<jobid>.out).
DRY=""; [ "$1" = --dry-run ] && { DRY=1; shift; }
STAGE=$1; ONLY_JOB=${2:-}; AGAIN=${3:-}
ALL="s19_check|s19_check7|s19_check14|s19_pilot|s19_loop|s19_today|s19_ordinary|s19_context|s19_32b_pilot|s19_32b"
usage(){ echo "usage: submit_s19.sh [--dry-run] $ALL [JOB [again]]" >&2; exit 2; }
case "$STAGE" in
  s19_check)     JOBS="1";         GRES="gpu:4"; TIME="0:50:00"; LISTS="check.txt" ;;
  s19_check7)    JOBS="1";         GRES="gpu:1"; TIME="0:50:00"; LISTS="check7.txt" ;;
  s19_check14)   JOBS="1";         GRES="gpu:1"; TIME="0:50:00"; LISTS="check14.txt" ;;
  s19_pilot)     JOBS="1";         GRES="gpu:2"; TIME="0:55:00"; LISTS="pilot.txt" ;;
  s19_loop)      JOBS="1 2 3 4 5"; GRES="gpu:8"; TIME="0:55:00"; LISTS="loop_1.txt loop_2.txt loop_3.txt loop_4.txt loop_5.txt" ;;
  s19_today)     JOBS="1 2";       GRES="gpu:5"; TIME="0:30:00"; LISTS="today_16.txt today_64.txt" ;;
  s19_ordinary)  JOBS="1";         GRES="gpu:5"; TIME="0:50:00"; LISTS="ordinary.txt" ;;
  s19_context)   JOBS="1 2";       GRES="gpu:2"; TIME="0:45:00"; LISTS="context_14b.txt context_32b.txt" ;;
  s19_32b_pilot) JOBS="1";         GRES="gpu:2"; TIME="0:55:00"; LISTS="pilot_32b.txt" ;;
  s19_32b)       JOBS="1 2 3 4 5"; GRES="gpu:8"; TIME="0:55:00"; LISTS="loop_32b_1.txt loop_32b_2.txt loop_32b_3.txt loop_32b_4.txt loop_32b_5.txt" ;;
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
  JGRES=$GRES
  JTIME=$TIME
  if [ "$STAGE" = s19_context ] && [ "$job" = 2 ]; then
    JGRES="gpu:3"
    JTIME="0:50:00"
  fi
  ${DRY:+echo} sbatch --parsable --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" --gres="$JGRES" \
    --dependency=singleton --time="$JTIME" --job-name="${STAGE}_$job" --output="$O/jobs/${STAGE}_${job}_%j.out" \
    scripts/s19/run_slots.sh "$O" "scripts/s19/lists/${!job}" \
    || { echo "!! sbatch failed for $STAGE job $job" >&2; exit 1; }
done
