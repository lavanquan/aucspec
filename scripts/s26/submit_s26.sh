#!/bin/bash
# usage: bash scripts/s26/submit_s26.sh [--dry-run] [s26_first|s26_main]
#   s26_first  1 job, 1 GPU  (0:35:00): UltraChat 7B N=128 pilot (seed 5200)
#   s26_main   2 jobs, 8+7 GPUs (0:50:00): UltraChat 7B N=8, 32, 128 (5 seeds each), gated on s26_first
set -euo pipefail
usage(){ echo "usage: submit_s26.sh [--dry-run] [s26_first|s26_main]" >&2; exit 2; }
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -le 1 ] || usage
case "${1:-}" in
  "") STAGES="s26_first s26_main" ;;
  s26_first|s26_main) STAGES="$1" ;;
  *) usage ;;
esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "${AUCSPEC_REPO:-}" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but script is in $HERE" >&2; exit 2; }

BASE=results/s26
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
  bash scripts/s8/python_env_s8.sh scripts/s26/preflight_s26.py || { echo "!! preflight failed" >&2; exit 1; }
  if [ "${1:-}" = "s26_main" ]; then
    bash scripts/s8/python_env_s8.sh scripts/s26/preflight_s26.py --gate || { echo "!! gate is closed" >&2; exit 1; }
  fi
fi

FIRST_ID=""
for stage in $STAGES; do
  WAIT=""
  case "$stage" in
    s26_first) TIME=0:35:00; LISTS="first"; RUNNER=scripts/s26/run_slots.sh ;;
    s26_main)  TIME=0:50:00; LISTS="main_1 main_2"; RUNNER=scripts/s26/run_gated.sh ;;
  esac
  if [ "$RUNNER" = "scripts/s26/run_gated.sh" ] && [ -n "$FIRST_ID" ]; then
    WAIT="--dependency=afterany:$FIRST_ID"
  fi
  O=$BASE/$stage
  if [ -z "$DRY" ]; then mkdir -p "$O/jobs" "$O/runs"; fi
  JOB_IDX=0
  for lst in $LISTS; do
    JOB_IDX=$((JOB_IDX + 1))
    case "$lst" in
      first)  GPUS=1 ;;
      main_1) GPUS=8 ;;
      main_2) GPUS=7 ;;
    esac
    CMD=(sbatch --parsable --account="${PAWSEY_ACCOUNT:-pawsey1257-gpu}" --partition=gpu
         --nodes=1 --ntasks=1 --gpus-per-node="$GPUS" --time="$TIME"
         --job-name="${stage}_${JOB_IDX}" --output="$O/jobs/${stage}_${JOB_IDX}_%j.out")
    if [ -n "$WAIT" ]; then CMD+=("$WAIT"); fi
    CMD+=(--export=ALL,AUCSPEC_REPO="$AUCSPEC_REPO" "$RUNNER" "$stage" "scripts/s26/lists/${lst}.txt")
    if [ -n "$DRY" ]; then
      printf 'DRY: %q ' "${CMD[@]}"; echo
    else
      JID=$("${CMD[@]}")
      echo "SUBMITTED ${stage}_${JOB_IDX}: $JID"
      if [ "$stage" = "s26_first" ]; then FIRST_ID="$JID"; fi
    fi
  done
done
