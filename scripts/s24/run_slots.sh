#!/bin/bash
# Runs all lines in a stage list concurrently on their assigned GPUs.
# usage: bash scripts/s24/run_slots.sh [--dry-run] <stage> <list_file>
set -uo pipefail
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
STAGE="$1"; LIST="$2"
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}}"
cd "$AUCSPEC_REPO" || exit 2
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
BASE="results/s24/${DRY:+dry/}$STAGE"
mkdir -p "$BASE/runs"
LINE_S=$([ "$STAGE" = "s24_first" ] && echo 2400 || echo 4800)

PIDS=()
while IFS=$'\t' read -r SLOT DEV SCRIPT ARGS; do
  [ -z "$SLOT" ] && continue
  TGT=$(echo "$ARGS" | awk '{for(i=1;i<=NF;i++) if($i=="--target") print $(i+1)}')
  CLI=$(echo "$ARGS" | awk '{for(i=1;i<=NF;i++) if($i=="--clients") print $(i+1)}')
  SEED=$(echo "$ARGS" | awk '{for(i=1;i<=NF;i++) if($i=="--seed") print $(i+1)}')
  ARMS=$(echo "$ARGS" | awk '{for(i=1;i<=NF;i++) if($i=="--arms") print $(i+1)}')
  PRE=$([ "$ARMS" = "pilot" ] && echo pilot || ([ "$ARMS" = "m2" ] && echo m2 || echo m1))
  TAG="${PRE}_${TGT}_n${CLI}_s${SEED}"
  RUN_DIR="$BASE/runs/$TAG"
  META="$BASE/runs/${TAG}.meta"
  LOG="$BASE/runs/${TAG}.log"
  (
    echo "start=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$META"
    if [ -n "$DRY" ]; then
      python3 "$SCRIPT" $ARGS --out-dir "$RUN_DIR" --dry-run > "$LOG" 2>&1
    else
      env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES="$DEV" timeout "$LINE_S" \
        bash scripts/s8/python_env_s8.sh "$SCRIPT" $ARGS --out-dir "$RUN_DIR" > "$LOG" 2>&1
    fi
    RC=$?
    echo "exit=$RC" >> "$META"
    echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$META"
  ) &
  PIDS+=($!)
done < "$LIST"

FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
exit "$FAIL"
