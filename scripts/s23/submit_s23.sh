#!/bin/bash
# usage: bash scripts/s23/submit_s23.sh [--dry-run] [s23_first|s23_loop]
#   s23_first  1 job, 2 GPUs (0:45:00): pilot on 7B and 14B (N=8, seed 5201)
#   s23_loop   5 jobs, 8 GPUs each (1:30:00): closed loop on 7B and 14B (N=8..64, 5 seeds), gated on s23_first
set -euo pipefail
usage(){ echo "usage: submit_s23.sh [--dry-run] [s23_first|s23_loop]" >&2; exit 2; }
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -le 1 ] || usage
case "${1:-}" in
  "") STAGES="s23_first s23_loop" ;;
  s23_first|s23_loop) STAGES="$1" ;;
  *) usage ;;
esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "${AUCSPEC_REPO:-}" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but script is in $HERE" >&2; exit 2; }

BASE=results/s23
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
  bash scripts/s8/python_env_s8.sh scripts/s23/preflight_s23.py || { echo "!! preflight failed" >&2; exit 1; }
  if [ "${1:-}" = "s23_loop" ]; then
    bash scripts/s8/python_env_s8.sh scripts/s23/preflight_s23.py --gate || { echo "!! gate is closed" >&2; exit 1; }
  fi
fi

FIRST_ID=""
for stage in $STAGES; do
  WAIT=""
  case "$stage" in
    s23_first) GPUS=2; TIME=0:45:00; LISTS="first"; RUNNER=scripts/s23/run_slots.sh ;;
    s23_loop)  GPUS=8; TIME=1:30:00; LISTS="loop_1 loop_2 loop_3 loop_4 loop_5"; RUNNER=scripts/s23/run_gated.sh ;;
  esac
  [ "$RUNNER" = "scripts/s23/run_gated.sh" ] && [ -n "$FIRST_ID" ] && WAIT="--dependency=afterany:$FIRST_ID"
  O=$BASE/$stage
  [ -z "$DRY" ] && mkdir -p "$O/jobs" "$O/runs"
  JOB_IDX=0
  for lst in $LISTS; do
    JOB_IDX=$((JOB_IDX + 1))
    CMD=(sbatch --parsable --account="${PAWSEY_ACCOUNT:-pawsey1257-gpu}" --partition=gpu
         --nodes=1 --ntasks=1 --gpus-per-node="$GPUS" --time="$TIME"
         --job-name="${stage}_${JOB_IDX}" --output="$O/jobs/${stage}_${JOB_IDX}_%j.out")
    [ -n "$WAIT" ] && CMD+=("$WAIT")
    CMD+=(--export=ALL,AUCSPEC_REPO="$AUCSPEC_REPO" "$RUNNER" "$stage" "scripts/s23/lists/${lst}.txt")
    if [ -n "$DRY" ]; then
      printf 'DRY: %q ' "${CMD[@]}"; echo
    else
      JID=$("${CMD[@]}")
      echo "SUBMITTED ${stage}_${JOB_IDX}: $JID"
      [ "$stage" = "s23_first" ] && FIRST_ID="$JID"
    fi
  done
done
