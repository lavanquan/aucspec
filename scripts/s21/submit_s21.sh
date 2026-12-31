#!/bin/bash
# usage: bash scripts/s21/submit_s21.sh [--dry-run] [STAGE]
#   s21_first      1 job, 4 GPUs:       check and closed loop of the 7B and the 14B target
#   s21_steps      3 jobs, 8 GPUs each: times of the draft model
#   s21_loop       5 jobs, 8 GPUs each: closed loop of the 7B and the 14B target
#   s21_ordinary   1 job, 5 GPUs:       closed loop of the 14B target with the ordinary client
# Without STAGE all 10 jobs are submitted. The jobs of the last two stages wait until s21_first has ended, however it ended, and
# begin with gate_s21.py, which stops them if a run of s21_first is not good.
# With STAGE only the jobs of this stage. For the last two stages the gate must be open then.
# Runs preflight_s21.py first. Nothing is submitted if it fails, if the worktree is changed, if a job of the stage is in the queue
# or if there is output already. If sbatch refuses a job, the jobs that this call submitted are cancelled. If one of them had
# written something, the script prints the command that sets its folder aside. It deletes no output itself.
# --dry-run prints the sbatch commands and submits nothing.
# Output: results/s21/<STAGE>/ (runs/, jobs/<stage>_<job>_<jobid>.out).
usage(){ echo "usage: submit_s21.sh [--dry-run] [s21_first|s21_steps|s21_loop|s21_ordinary]" >&2; exit 2; }
DRY=""; [ "$1" = --dry-run ] && { DRY=1; shift; }
[ $# -le 1 ] || usage
case "$1" in
  "") STAGES="s21_first s21_steps s21_loop s21_ordinary" ;;
  s21_first|s21_steps|s21_loop|s21_ordinary) STAGES=$1 ;;
  *) usage ;;
esac
# With several kit worktrees on disk, AUCSPEC_REPO must name the one this script belongs to: the jobs run the code,
# the lists and the output folder of AUCSPEC_REPO.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but this script is in $HERE; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }

BASE=results/s21
set_aside(){ # stage: how to go on after a call that was taken back. Its folder has the file CANCELLED with the numbers of the jobs
  if [ -f "$BASE/$1/CANCELLED" ] && ! cat "$BASE/$1"/runs/*.meta 2>/dev/null | grep -qsx exit=0; then
    echo "!! its jobs were cancelled. When squeue --me shows none of them any more, give this command, then submit again:" >&2
    echo "mv $BASE/$1 $BASE/cancelled_$(cut -d' ' -f1 "$BASE/$1/CANCELLED")_$1" >&2
  else
    echo "!! please keep $BASE/$1 and do not submit this stage again; it may hold results" >&2
  fi
}
if [ -z "$DRY" ]; then
  CHANGED=$(git status --porcelain --untracked-files=all -- . ":(exclude)results") \
    || { echo "!! git status failed in $AUCSPEC_REPO, so the state of the code is not known; nothing submitted" >&2; exit 1; }
  if [ -n "$CHANGED" ]; then
    printf '%s\n' "!! the worktree is changed; commit or remove this first, nothing submitted:" "$CHANGED" >&2; exit 1
  fi
  QUEUE=$(squeue --me --noheader --format=%j) || { echo "!! squeue failed, so the queue is not known; nothing submitted" >&2; exit 1; }
  for stage in $STAGES; do
    printf '%s\n' "$QUEUE" | grep -qx "${stage}_[0-9]*" \
      && { echo "!! jobs of $stage are in the queue; nothing submitted" >&2; exit 1; }
  done
  THERE=""
  for stage in $STAGES; do
    [ -e "$BASE/$stage" ] || continue
    THERE=1; echo "!! there is output already in $BASE/$stage" >&2; set_aside "$stage"
  done
  [ -z "$THERE" ] || { echo "!! nothing submitted" >&2; exit 1; }
  bash scripts/s8/python_env_s8.sh scripts/s21/preflight_s21.py ${1:+--stage "$1"} \
    || { echo "!! preflight failed; nothing submitted" >&2; exit 1; }
  case "$1" in s21_loop|s21_ordinary)
    bash scripts/s8/python_env_s8.sh scripts/s21/gate_s21.py || { echo "!! the gate is closed; nothing submitted" >&2; exit 1; } ;;
  esac
fi

DONE=""
stop(){ # the reason; takes back what this call submitted
  echo "!! $1" >&2
  if [ -n "$DONE" ]; then
    scancel $DONE && echo "!! cancelled again:$DONE" >&2 || echo "!! please cancel these jobs by hand:$DONE" >&2
  fi
  # only folders without a file go. If none stays, the same command works again
  for stage in $STAGES; do
    rmdir "$BASE/$stage/jobs" "$BASE/$stage" 2>/dev/null
    [ -d "$BASE/$stage" ] || continue
    echo "${DONE# }" > "$BASE/$stage/CANCELLED"
    echo "!! a job had written into $BASE/$stage already" >&2; set_aside "$stage"
  done
  echo "!! nothing is submitted" >&2
  exit 1
}

FIRST_ID=""
for stage in $STAGES; do
  SCRIPT=scripts/s19/run_slots.sh; WAIT=""
  case "$stage" in
    s21_first)    GPUS=4; TIME=1:15:00; LISTS="first" ;;
    s21_steps)    GPUS=8; TIME=0:40:00; LISTS="steps_1 steps_2 steps_3" ;;
    s21_loop)     GPUS=8; TIME=1:25:00; LISTS="loop_1 loop_2 loop_3 loop_4 loop_5"; SCRIPT=scripts/s21/run_gated.sh ;;
    s21_ordinary) GPUS=5; TIME=1:00:00; LISTS="ordinary"; SCRIPT=scripts/s21/run_gated.sh ;;
  esac
  [ "$SCRIPT" = scripts/s21/run_gated.sh ] && [ -n "$FIRST_ID" ] && WAIT="--dependency=afterany:$FIRST_ID"
  O=$BASE/$stage
  [ -n "$DRY" ] || mkdir -p "$O/jobs" || stop "the folder $O/jobs cannot be made"
  job=0
  for list in $LISTS; do
    job=$((job + 1))
    set -- sbatch --parsable --no-requeue --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" \
      --gres="gpu:$GPUS" --time="$TIME" $WAIT --job-name="${stage}_$job" --output="$O/jobs/${stage}_${job}_%j.out" \
      "$SCRIPT" "$O" "scripts/s21/lists/$list.txt"
    if [ -n "$DRY" ]; then
      echo "$@"; ID=JOB_OF_s21_first
    else
      ID=$("$@") || stop "sbatch refused job $job of $stage"
      ID=${ID%%;*}
      case "$ID" in ''|*[!0-9]*) stop "sbatch gave no job number for job $job of $stage: $ID" ;; esac
      DONE="$DONE $ID"
      echo "${stage}_$job: job $ID"
    fi
    [ "$stage" = s21_first ] && FIRST_ID=$ID
  done
done
[ -n "$DRY" ] || echo "submitted: $(echo $DONE | wc -w | tr -d ' ') jobs"
