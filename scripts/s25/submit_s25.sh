#!/bin/bash
# usage: bash scripts/s25/submit_s25.sh [--dry-run] [s25_first|s25_m3|s25_32b]
#   s25_first  1 job, 1 GPU  (0:40:00): Cell D pilot (7B N=64 stateless up to g=16, seed 5200)
#   s25_m3     1 job, 5 GPUs (1:15:00): Cell D (7B N=64 stateless up to g=16, 5 seeds), gated on s25_first
#   s25_32b    5 jobs, 2 GPUs each (0:50:00): isolated 32B N=128 (5 seeds, 1 run per 2-GPU job)
set -euo pipefail
usage(){ echo "usage: submit_s25.sh [--dry-run] [s25_first|s25_m3|s25_32b]" >&2; exit 2; }
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -le 1 ] || usage
case "${1:-}" in
  "") STAGES="s25_first s25_m3 s25_32b" ;;
  s25_first|s25_m3|s25_32b) STAGES="$1" ;;
  *) usage ;;
esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "${AUCSPEC_REPO:-}" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but script is in $HERE" >&2; exit 2; }

BASE=results/s25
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
  bash scripts/s8/python_env_s8.sh scripts/s25/preflight_s25.py || { echo "!! preflight failed" >&2; exit 1; }
  if [ "${1:-}" = "s25_m3" ]; then
    bash scripts/s8/python_env_s8.sh scripts/s25/preflight_s25.py --gate || { echo "!! gate is closed" >&2; exit 1; }
  fi
fi

FIRST_ID=""
for stage in $STAGES; do
  WAIT=""
  case "$stage" in
    s25_first) GPUS=1; TIME=0:40:00; LISTS="first"; RUNNER=scripts/s25/run_slots.sh ;;
    s25_m3)    GPUS=5; TIME=1:15:00; LISTS="m3"; RUNNER=scripts/s25/run_gated.sh ;;
    s25_32b)   GPUS=2; TIME=0:50:00; LISTS="32b_1 32b_2 32b_3 32b_4 32b_5"; RUNNER=scripts/s25/run_slots.sh ;;
  esac
  if [ "$RUNNER" = "scripts/s25/run_gated.sh" ] && [ -n "$FIRST_ID" ]; then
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
    CMD+=(--export=ALL,AUCSPEC_REPO="$AUCSPEC_REPO" "$RUNNER" "$stage" "scripts/s25/lists/${lst}.txt")
    if [ -n "$DRY" ]; then
      printf 'DRY: %q ' "${CMD[@]}"; echo
    else
      JID=$("${CMD[@]}")
      echo "SUBMITTED ${stage}_${JOB_IDX}: $JID"
      if [ "$stage" = "s25_first" ]; then FIRST_ID="$JID"; fi
    fi
  done
done
