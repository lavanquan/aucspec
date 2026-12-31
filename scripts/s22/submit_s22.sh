#!/bin/bash
# usage: bash scripts/s22/submit_s22.sh [--dry-run] [STAGE | TAG]
#   s22_first   1 job, 6 GPUs:       replay of the recorded answers of 7B, 14B and 32B, and two pilots of the timing
#   s22_times   3 jobs, 4 GPUs each: times of a round of 7B, 14B and 32B
# Without STAGE all 4 jobs are submitted. The jobs of s22_times wait until s22_first has ended, however it ended, and begin with
# gate_s22.py, which stops them if a pilot is not good. A failed replay does not stop them.
# With STAGE only the jobs of this stage. s22_times then waits for a job of s22_first that is still in the queue; if there is none, the
# gate must be open.
# With TAG, for example replay_32b or times_7b_job2, only this run, in a job of its own, into the folder of its stage.
# Runs preflight_s22.py first. Nothing is submitted if it fails, if the worktree is changed, if a job of the stage is in the queue or if
# there is output already. The script deletes and moves no output. After every failure its last lines say what to do.
# --dry-run prints the sbatch commands and submits nothing.
# Output: results/s22/<STAGE>/ (runs/, jobs/<stage>_<job>_<jobid>.out).
SELF="bash scripts/s22/submit_s22.sh"
usage(){ echo "usage: submit_s22.sh [--dry-run] [s22_first | s22_times | TAG of a run]" >&2; exit 2; }
DRY=""; [ "$1" = --dry-run ] && { DRY=1; shift; }
[ $# -le 1 ] || usage
# With several kit worktrees on disk, AUCSPEC_REPO must name the one this script belongs to: the jobs run the code, the lists and the
# output folder of AUCSPEC_REPO.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set. Please give: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but this script is in $HERE. Please give: export AUCSPEC_REPO=$HERE" >&2; exit 2; }

BASE=results/s22
RUN=""; ASKED=$1
case "$1" in
  "") STAGES="s22_first s22_times" ;;
  s22_first|s22_times) STAGES=$1 ;;
  replay_*|pilot_*|times_*)
    RUN=$1; [ -f "scripts/s22/lists/single_$RUN.txt" ] || { echo "!! there is no run $RUN" >&2; usage; }
    case "$1" in times_*) STAGES=s22_times ;; *) STAGES=s22_first ;; esac ;;
  *) usage ;;
esac
refuse(){ # lines; the last one says what to do
  printf '!! %s\n' "$@" >&2; echo "!! nothing submitted" >&2; exit 1
}
move_away(){ # stage: how a stage with output can begin anew
  if cat "$BASE/$1"/runs/*.meta 2>/dev/null | grep -qsx exit=0; then
    echo "!! $BASE/$1 holds good runs; please keep it. A single run is repeated with: $SELF <tag>" >&2
  else
    echo "!! it holds no good run. When squeue --me shows none of its jobs, give this command, then submit again:" >&2
    echo "mv $BASE/$1 $BASE/old_$(date +%Y%m%d_%H%M%S)_$1" >&2
  fi
}

QUEUE=""
if [ -z "$DRY" ]; then
  CHANGED=$(git status --porcelain --untracked-files=all -- . ":(exclude)results") \
    || refuse "git status failed in $AUCSPEC_REPO, so the state of the code is not known" "please send this output"
  [ -z "$CHANGED" ] || refuse "the worktree is changed:" "$CHANGED" "please undo this change (git stash -u keeps it), then: $SELF $ASKED"
  QUEUE=$(squeue --me --noheader --format="%i %j") || refuse "squeue failed, so the queue is not known" "please try again in a few minutes: $SELF $ASKED"
  for stage in $STAGES; do
    printf '%s\n' "$QUEUE" | grep -q " ${stage}_[0-9a-z_]*\$" \
      && refuse "jobs of $stage are in the queue" "please wait until squeue --me shows none of them, or cancel them with scancel, then: $SELF $ASKED"
  done
  if [ -n "$RUN" ]; then
    O=$BASE/$STAGES/runs
    THERE=$(ls -d "$O/$RUN" "$O/$RUN.log" "$O/$RUN.meta" 2>/dev/null)
    if [ -n "$THERE" ]; then
      echo "!! there is output of $RUN already. To repeat it, give these two commands, then: $SELF $RUN" >&2
      OLD="$BASE/old_$(date +%Y%m%d_%H%M%S)_$RUN"
      echo "mkdir $OLD" >&2
      echo "mv $(echo $THERE) $OLD/" >&2
      echo "!! nothing submitted" >&2; exit 1
    fi
  else
    THERE=""
    for stage in $STAGES; do
      [ -e "$BASE/$stage" ] || continue
      THERE=1; echo "!! there is output already in $BASE/$stage" >&2; move_away "$stage"
    done
    [ -z "$THERE" ] || { echo "!! nothing submitted" >&2; exit 1; }
  fi
  if [ -n "$RUN" ]; then set -- --run "$RUN"; elif [ -n "$ASKED" ]; then set -- --stage "$ASKED"; else set --; fi
  bash scripts/s8/python_env_s8.sh scripts/s22/preflight_s22.py "$@" \
    || refuse "the preflight failed; the lines above that begin with !! say why" "please repair this or send the output, then: $SELF $ASKED"
fi
FIRST_ID=$(printf '%s\n' "$QUEUE" | sed -n 's/^\([0-9]*\) s22_first_.*/\1/p' | paste -s -d : -)
if [ -z "$DRY" ] && [ "$STAGES" = s22_times ] && [ -z "$FIRST_ID" ]; then
  bash scripts/s8/python_env_s8.sh scripts/s22/gate_s22.py \
    || refuse "the gate is not open: a pilot of s22_first is not good, or the gate gave no answer" \
      "if a line GATE CLOSED stands above, please give bash scripts/s22/package_s22.sh and send the files. If not, once more: $SELF $ASKED"
fi

DONE=""
stop(){ # stage reason: takes back the jobs of this stage. Those of s22_first stay, and the lines say how to go on
  echo "!! $2" >&2
  if [ -n "$DONE" ]; then
    scancel $DONE && echo "!! cancelled again:$DONE" >&2 || echo "!! please cancel these jobs by hand: scancel$DONE" >&2
  fi
  rmdir "$BASE/$1/jobs" "$BASE/$1" 2>/dev/null           # only folders without a file go
  if [ -d "$BASE/$1" ] && [ -z "$RUN" ]; then
    echo "!! a job had written into $BASE/$1 already" >&2; move_away "$1"
  fi
  if [ "$1" = s22_times ] && [ -z "$ASKED" ]; then
    echo "!! s22_first is submitted and goes on. When the reason above is gone, please give: $SELF s22_times" >&2
  else
    echo "!! nothing is submitted. When the reason above is gone, please give the same command again: $SELF $ASKED" >&2
  fi
  exit 1
}

TOTAL=0
for stage in $STAGES; do
  DONE=""; WAIT=""
  case "$stage" in
    s22_first) GPUS=6; TIME=1:00:00; LISTS="first"; SCRIPT=scripts/s22/run_slots.sh ;;
    s22_times) GPUS=4; TIME=0:55:00; LISTS="times_1 times_2 times_3"; SCRIPT=scripts/s22/run_gated.sh
      [ -n "$FIRST_ID" ] && WAIT="--dependency=afterany:$FIRST_ID" ;;
  esac
  if [ -n "$RUN" ]; then
    LISTS="single_$RUN"; GPUS=1; case "$RUN" in pilot_32b|times_32b_*) GPUS=2 ;; esac
  fi
  O=$BASE/$stage
  [ -n "$DRY" ] || mkdir -p "$O/jobs" || stop "$stage" "the folder $O/jobs cannot be made"
  job=0
  for list in $LISTS; do
    job=$((job + 1)); name=${stage}_${RUN:-$job}
    set -- sbatch --parsable --no-requeue --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" \
      --gres="gpu:$GPUS" --time="$TIME" $WAIT --job-name="$name" --output="$O/jobs/${name}_%j.out" \
      "$SCRIPT" "$O" "scripts/s22/lists/$list.txt"
    if [ -n "$DRY" ]; then
      echo "$@"; ID=JOB_OF_s22_first
    else
      ID=$("$@") || stop "$stage" "sbatch refused job $job of $stage"
      ID=${ID%%;*}
      case "$ID" in ''|*[!0-9]*) stop "$stage" "sbatch gave no job number for job $job of $stage: $ID" ;; esac
      DONE="$DONE $ID"; TOTAL=$((TOTAL + 1))
      echo "$name: job $ID"
    fi
    [ "$stage" = s22_first ] && FIRST_ID=$ID
  done
done
if [ -z "$DRY" ]; then
  echo "submitted: $TOTAL jobs"
  echo "When squeue --me shows none of them any more: bash scripts/s22/package_s22.sh"
fi
