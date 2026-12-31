#!/bin/bash
# usage: run_gated.sh OUTDIR LIST
#        run_gated.sh --dry-run STAGE LIST [LIST ...]
# The job of s21_loop and s21_ordinary: gate_s21.py first, and only behind an open gate scripts/s19/run_slots.sh with the same
# words. Behind a closed gate nothing is started, the output has the lines GATE CLOSED, and the exit code is 1.
# The gate has at most 2 minutes, so that a line reaches its own limit before the job does.
# A job uses the folder it was submitted from, as run_slots.sh does.
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
DRY=""; WANT="GATE OPEN"
[ "$1" = --dry-run ] && { DRY=--dry-run; WANT="GATE OPEN (DRY RUN)"; }
SAID=$(timeout -k 5 120 bash scripts/s8/python_env_s8.sh scripts/s21/gate_s21.py $DRY 2>&1)
RC=$?
printf '%s\n' "$SAID"
if [ "$RC" -ne 0 ] || [ "${SAID##*$'\n'}" != "$WANT" ]; then
  case "$SAID" in *"GATE CLOSED: "*) ;; *) echo "GATE CLOSED: the gate did not give an answer (exit code $RC)" ;; esac
  exit 1
fi
exec bash scripts/s19/run_slots.sh "$@"
