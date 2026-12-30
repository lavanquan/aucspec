#!/bin/bash
# usage: bash scripts/s20/submit_s20.sh [--dry-run] STAGE [JOB [again]]
#   s20_server_grid_7b14b   5 jobs, 8 GPUs each (0:40:00): symmetric server2/server12 on 7B & 14B
#   s20_server_grid_32b     5 jobs, 8 GPUs each (0:40:00): symmetric server2/server12 on 32B (TP=2)
#   s20_opencheck_ctrl      5 jobs, 8 GPUs each (1:45:00): 5-deal natural-answer open-check controller benchmark
#   s20_opencheck_switch    1 job,  5 GPUs      (2:30:00): 510 s global-switching + LIFT-RA trace
# Always run `pawseyAccountBalance` after s20_server_grid_* finishes before launching s20_opencheck_ctrl.
DRY=""; [ "$1" = --dry-run ] && { DRY=1; shift; }
STAGE=$1; ONLY_JOB=${2:-}; AGAIN=${3:-}
ALL="s20_server_grid_7b14b|s20_server_grid_32b|s20_opencheck_ctrl|s20_opencheck_switch"
usage(){ echo "usage: submit_s20.sh [--dry-run] $ALL [JOB [again]]" >&2; exit 2; }
case "$STAGE" in
  s20_server_grid_7b14b) JOBS="1 2 3 4 5"; GRES="gpu:8"; TIME="0:40:00"; LISTS="server_grid_7b14b_1.txt server_grid_7b14b_2.txt server_grid_7b14b_3.txt server_grid_7b14b_4.txt server_grid_7b14b_5.txt" ;;
  s20_server_grid_32b)   JOBS="1 2 3 4 5"; GRES="gpu:8"; TIME="0:40:00"; LISTS="server_grid_32b_1.txt server_grid_32b_2.txt server_grid_32b_3.txt server_grid_32b_4.txt server_grid_32b_5.txt" ;;
  s20_opencheck_ctrl)    JOBS="1 2 3 4 5"; GRES="gpu:8"; TIME="1:45:00"; LISTS="opencheck_ctrl_1.txt opencheck_ctrl_2.txt opencheck_ctrl_3.txt opencheck_ctrl_4.txt opencheck_ctrl_5.txt" ;;
  s20_opencheck_switch)  JOBS="1";         GRES="gpu:5"; TIME="2:30:00"; LISTS="opencheck_switch.txt" ;;
  *) usage ;;
esac
if [ -n "$ONLY_JOB" ]; then
  case " $JOBS " in *" $ONLY_JOB "*) JOBS=$ONLY_JOB ;; *) echo "!! stage $STAGE has no job $ONLY_JOB" >&2; exit 2 ;; esac
fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO mismatch; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }

O=results/s20/$STAGE
if [ -z "$DRY" ]; then
  CHANGED=$(git status --porcelain --untracked-files=all -- . ":(exclude)results") || exit 1
  if [ -n "$CHANGED" ]; then
    printf '%s\n' "!! dirty worktree; commit or clean first:" "$CHANGED" >&2; exit 1
  fi
  PREFLIGHT="--stage $STAGE"
  [ -n "$ONLY_JOB" ] && PREFLIGHT="$PREFLIGHT --job $ONLY_JOB"
  [ -n "$AGAIN" ] && PREFLIGHT="$PREFLIGHT --again"
  bash scripts/s8/python_env_s8.sh scripts/s20/preflight_s20.py $PREFLIGHT || { echo "!! preflight failed" >&2; exit 1; }
  mkdir -p "$O/jobs" || exit 1
fi
set -- $LISTS
for job in $JOBS; do
  ${DRY:+echo} sbatch --parsable --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" --gres="$GRES" \
    --dependency=singleton --time="$TIME" --job-name="${STAGE}_$job" --output="$O/jobs/${STAGE}_${job}_%j.out" \
    scripts/s19/run_slots.sh "$O" "scripts/s20/lists/${!job}" || exit 1
done
