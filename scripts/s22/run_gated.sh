#!/bin/bash
# usage: run_gated.sh OUTDIR LIST
#        run_gated.sh --dry-run STAGE LIST [LIST ...]
# The job of s22_times: gate_s22.py first, and only behind an open gate run_slots.sh with the same words. Behind a closed gate nothing is
# started, the output has the lines GATE CLOSED, and the exit code is 1.
# A gate that gives no answer (its time is over, or it fails at the start) is asked again after 20 seconds, at most three times in all.
# After that nothing is started, the last line begins with GATE WITHOUT ANSWER, and the exit code is 1.
# The three tries take at most 3 times 185 and 2 times 20 seconds, so that a run reaches its own limit before the job does.
# A job uses the folder it was submitted from, as run_slots.sh does.
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
DRY=""; WANT="GATE OPEN"
[ "$1" = --dry-run ] && { DRY=--dry-run; WANT="GATE OPEN (DRY RUN)"; }
RC=none
for TRY in 1 2 3; do
  [ "$TRY" = 1 ] || { sleep 20; echo "GATE: try $TRY of 3"; }
  SAID=$(timeout -k 5 180 bash scripts/s8/python_env_s8.sh scripts/s22/gate_s22.py $DRY 2>&1)
  RC=$?
  printf '%s\n' "$SAID"
  # only at the beginning of a line: the source of the gate in an error message is no answer
  case $'\n'"$SAID" in *$'\n'"GATE CLOSED: "*)
    echo "No timing was started. Please pack what is there and send it: bash scripts/s22/package_s22.sh"; exit 1 ;;
  esac
  [ "$RC" -eq 0 ] && [ "${SAID##*$'\n'}" = "$WANT" ] && break
  echo "GATE: no answer in try $TRY of 3 (exit code $RC)"
  RC=none
done
if [ "$RC" = none ]; then
  echo "GATE WITHOUT ANSWER: three tries, neither open nor closed. No run was started, and the pilots may be good. When no job of s22_times is in the queue: bash scripts/s22/submit_s22.sh s22_times"
  exit 1
fi
exec bash scripts/s22/run_slots.sh "$@"
