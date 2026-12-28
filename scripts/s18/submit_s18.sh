#!/bin/bash
# usage: bash scripts/s18/submit_s18.sh STAGE [JOB [again]]
#   s18_first      1 job with 8 devices: two runs on one device, and beside them the timings of the 7B and 14B targets
#   s18_ordinary   5 jobs with 8 devices, or only job JOB (1 to 5); refused until both runs of s18_first say OK
#   s18_timing     1 job with 8 devices: the timings of s18_first alone, only if we ask for it
#   s18_32b        1 job with 3 devices; refused until the 32B weights are complete
# "again": only if we ask for it, after a job that lost its node. Runs whose folder is there are skipped (exit 97).
# Runs preflight.py first and submits nothing if it fails or if the worktree is changed.
# --dependency=singleton: a job waits until every earlier job of the same name has ended.
# Output: results/s18/<STAGE>/ (runs/, jobs/<stage>_<job>_<jobid>.out).
STAGE=$1; ONLY_JOB=${2:-}; AGAIN=${3:-}
usage(){ echo "usage: submit_s18.sh s18_first|s18_ordinary|s18_timing|s18_32b [JOB [again]]" >&2; exit 2; }
GRES=gpu:8; TIME=1:00:00; JOBS=1
case "$STAGE" in
  s18_first|s18_timing) ;;
  s18_ordinary) TIME=0:20:00; JOBS="1 2 3 4 5" ;;
  s18_32b) GRES=gpu:3; TIME=0:45:00 ;;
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

CHANGED=$(git status --porcelain --untracked-files=all -- . ":(exclude)results") \
  || { echo "!! git status failed in $AUCSPEC_REPO, so the state of the code is not known; nothing submitted" >&2; exit 1; }
if [ -n "$CHANGED" ]; then
  printf '%s\n' "!! the worktree is changed; commit or remove this first, nothing submitted:" "$CHANGED" >&2; exit 1
fi

if [ "$STAGE" = s18_ordinary ]; then
  for tag in ordinary_natural_n128_s5200 ordinary_fixed96_n64_s4010; do
    check=results/s18/s18_first/runs/$tag/check.txt
    if [ "$(head -n 1 "$check" 2>/dev/null)" != OK ]; then
      echo "!! $check does not begin with OK; nothing submitted. Please pack s18_first, send it, and submit nothing else." >&2; exit 1
    fi
  done
fi

PREFLIGHT="--stage $STAGE"
[ -n "$ONLY_JOB" ] && PREFLIGHT="$PREFLIGHT --job $ONLY_JOB"
[ -n "$AGAIN" ] && PREFLIGHT="$PREFLIGHT --again"
bash scripts/s8/python_env_s8.sh scripts/s18/preflight.py $PREFLIGHT || { echo "!! preflight failed; nothing submitted" >&2; exit 1; }

O=results/s18/$STAGE
mkdir -p "$O/jobs" || exit 1
for job in $JOBS; do
  case "$STAGE" in
    s18_first) list=first.txt ;;
    s18_ordinary) list=ordinary_$job.txt ;;
    s18_timing) list=timing.txt ;;
    s18_32b) list=timing_32b.txt ;;
  esac
  sbatch --parsable --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" --gres="$GRES" \
    --dependency=singleton --time="$TIME" --job-name="${STAGE}_$job" --output="$O/jobs/${STAGE}_${job}_%j.out" \
    scripts/s18/run_slots.sh "$O" "scripts/s18/lists/$list" \
    || { echo "!! sbatch failed for $STAGE job $job" >&2; exit 1; }
done
