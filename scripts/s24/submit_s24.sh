#!/bin/bash
# usage: bash scripts/s24/submit_s24.sh [--dry-run] [s24_first|s24_m1|s24_m2]
#   s24_first  1 job, 4 GPUs (0:45:00): pilot on 7B N=128, 14B N=64, 32B N=128 (seed 5201)
#   s24_m1     5 jobs, 8 GPUs each (1:30:00): clean M1 on 7B & 14B (N=8..64, 5 seeds), gated on s24_first
#   s24_m2     2 jobs, 8 GPUs each (1:30:00): M2 N=128 on 7B & 32B (5 seeds), gated on s24_first
set -euo pipefail
usage(){ echo "usage: submit_s24.sh [--dry-run] [s24_first|s24_m1|s24_m2]" >&2; exit 2; }
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -le 1 ] || usage
case "${1:-}" in
  "") STAGES="s24_first s24_m1 s24_m2" ;;
  s24_first|s24_m1|s24_m2) STAGES="$1" ;;
  *) usage ;;
esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "${AUCSPEC_REPO:-}" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but script is in $HERE" >&2; exit 2; }

BASE=results/s24
if [ -z "$DRY" ]; then
  CHANGED=$(git status --porcelain --untracked-files=all -- . ":(exclude)results")
  if [ -n "$CHANGED" ]; then
    printf '%s\n' "!! worktree is changed; commit or remove first:" "$CHANGED" >&2; exit 1
  fi
  QUEUE=$(squeue --me --noheader --format=%j)
  for stage in $STAGES; do
    printf '%s\n' "$QUEUE" | grep -qx "${stage}_[0-9]*" && { echo "!! jobs of $stage already in queue" >&2; exit 1; }
    [ ! -e "$BASE/$stage" ] || { echo "!! output already exists in $BASE/$stage" >&2; exit 1; }
  done
  bash scripts/s8/python_env_s8.sh scripts/s24/preflight_s24.py || { echo "!! preflight failed" >&2; exit 1; }
  if [ "${1:-}" = "s24_m1" ] || [ "${1:-}" = "s24_m2" ]; then
    bash scripts/s8/python_env_s8.sh scripts/s24/preflight_s24.py --gate || { echo "!! gate is closed" >&2; exit 1; }
  fi
fi

FIRST_ID=""
for stage in $STAGES; do
  WAIT=""
  case "$stage" in
    s24_first) GPUS=4; TIME=0:45:00; LISTS="first"; RUNNER=scripts/s24/run_slots.sh ;;
    s24_m1)    GPUS=8; TIME=1:30:00; LISTS="m1_1 m1_2 m1_3 m1_4 m1_5"; RUNNER=scripts/s24/run_gated.sh ;;
    s24_m2)    GPUS=8; TIME=1:30:00; LISTS="m2_1 m2_2"; RUNNER=scripts/s24/run_gated.sh ;;
  esac
  if [ "$RUNNER" = "scripts/s24/run_gated.sh" ] && [ -n "$FIRST_ID" ]; then
    WAIT="--dependency=afterany:$FIRST_ID"
  fi
  O=$BASE/$stage
  if [ -z "$DRY" ]; then mkdir -p "$O/jobs" "$O/runs"; fi
  JOB_IDX=0
  for lst in $LISTS; do
    JOB_IDX=$((JOB_IDX + 1))
    CMD=(sbatch --parsable --account="${PAWSEY_ACCOUNT:-pawsey1257-gpu}" --partition=gpu
         --nodes=1 --ntasks=1 --gpus-per-node="$GPUS" --time="$TIME"
         --job-name="${stage}_${JOB_IDX}" --output="$O/jobs/${stage}_${JOB_IDX}_%j.out")
    if [ -n "$WAIT" ]; then CMD+=("$WAIT"); fi
    CMD+=(--export=ALL,AUCSPEC_REPO="$AUCSPEC_REPO" "$RUNNER" "$stage" "scripts/s24/lists/${lst}.txt")
    if [ -n "$DRY" ]; then
      printf 'DRY: %q ' "${CMD[@]}"; echo
    else
      JID=$("${CMD[@]}")
      echo "SUBMITTED ${stage}_${JOB_IDX}: $JID"
      if [ "$stage" = "s24_first" ]; then FIRST_ID="$JID"; fi
    fi
  done
done
