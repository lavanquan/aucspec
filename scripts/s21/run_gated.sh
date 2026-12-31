#!/bin/bash
# usage: run_gated.sh OUTDIR LIST
#        run_gated.sh --dry-run STAGE LIST [LIST ...]
# The job of s21_loop and s21_ordinary: gate_s21.py first, and only behind an open gate scripts/s19/run_slots.sh with the same
# words. Behind a closed gate nothing is started, the output has the lines GATE CLOSED, and the exit code is 1.
# A gate that gives no answer (its time is over, or it fails at the start) is asked again, at most three times in all. After that
# nothing is started, the last line begins with GATE WITHOUT ANSWER, and the exit code is 1.
# The three tries have at most 3 times 185 seconds, so that a line reaches its own limit before the job does.
# A job uses the folder it was submitted from, as run_slots.sh does.
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
DRY=""; WANT="GATE OPEN"
[ "$1" = --dry-run ] && { DRY=--dry-run; WANT="GATE OPEN (DRY RUN)"; }
for TRY in 1 2 3; do
  [ "$TRY" = 1 ] || echo "GATE: try $TRY of 3"
  SAID=$(timeout -k 5 180 bash scripts/s8/python_env_s8.sh scripts/s21/gate_s21.py $DRY 2>&1)
  RC=$?
  printf '%s\n' "$SAID"
  # only at the beginning of a line: the source of the gate in an error message is no answer
  case $'\n'"$SAID" in *$'\n'"GATE CLOSED: "*) exit 1 ;; esac
  [ "$RC" -eq 0 ] && [ "${SAID##*$'\n'}" = "$WANT" ] && break
  echo "GATE: no answer in try $TRY of 3 (exit code $RC)"
  RC=none
done
if [ "$RC" = none ]; then
  echo "GATE WITHOUT ANSWER: three tries, neither open nor closed, so no run was started. This says nothing about the runs of s21_first"
  exit 1
fi
exec bash scripts/s19/run_slots.sh "$@"
