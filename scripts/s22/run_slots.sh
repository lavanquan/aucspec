#!/bin/bash
# usage: run_slots.sh OUTDIR LIST
#        run_slots.sh --dry-run STAGE LIST [LIST ...]   with stand-ins for GPU, models and clock, into results/s22/dry/STAGE
# Runs the lines of a list. A line is `slot devices script arguments`, separated by tabs. The slots run side by side, the lines of one
# slot one after the other. OUTDIR and LIST are relative to the repository (AUCSPEC_REPO).
# A run writes into OUTDIR/runs/<tag>/, its stdout and stderr go to OUTDIR/runs/<tag>.log, its times and its exit code to
# OUTDIR/runs/<tag>.meta. The job output gets one line for each run, "<tag> exit=<code>".
# Exit codes besides those of the script (0 OK, 3 PROBLEM in check.txt): 124 time limit reached (137 if it had to be killed), 97 the
# folder of the run is there already (nothing is touched), 99 the line cannot be read.
# A dry run replaces the output of an earlier dry run. Its last line is DRY RUN OK or DRY RUN FAILED.
set -f  # the arguments are never globbed
usage(){ echo "usage: run_slots.sh OUTDIR LIST | --dry-run STAGE LIST [LIST ...]" >&2; exit 2; }
DRY=""; GOOD=OK
if [ "$1" = --dry-run ]; then
  DRY=--dry-run; GOOD="DRY RUN OK"; STAGE=$2; O=results/s22/dry/$2
  [ $# -ge 3 ] || usage
  shift 2; LISTS=("$@")
else
  [ $# -eq 2 ] && [ -n "$1" ] || usage
  O=$1; LISTS=("$2"); STAGE=$(basename "$O")
fi
case "$O" in /*|*..*) echo "!! OUTDIR must be a path inside the repository, relative to it: $O" >&2; exit 2 ;; esac
case "$STAGE" in  # limit of a run, in seconds
  s22_first) LIMIT=3300 ;;
  s22_times) LIMIT=2400 ;;
  *) echo "!! no stage $STAGE" >&2; exit 2 ;;
esac
# A job uses the folder it was submitted from. AUCSPEC_REPO counts outside a job only, because a login file on the cluster may name
# another worktree.
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
for L in "${LISTS[@]}"; do
  [ -f "$L" ] || { echo "!! list not found: $L in $PWD (AUCSPEC_REPO)" >&2; exit 2; }
done
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
JOB=${SLURM_JOB_ID:-local$$}
NODE=${SLURMD_NODENAME:-$(hostname)}
[ -n "$DRY" ] && rm -rf "$O"
mkdir -p "$O/runs" "$O/jobs" || exit 2

value_of(){ # option arguments: the word behind the option
  local want=$1 word last=""; shift
  for word in $*; do [ "$last" = "$want" ] && { echo "$word"; return; }; last=$word; done
}

tag_of(){ # script arguments: the tag of a line, as s22_common.py gives it
  local target job
  target=$(value_of --target "$2"); job=$(value_of --job "$2")
  [ -n "$target" ] || return
  case "$1" in
    scripts/s22/replay_heads.py) echo "replay_$target" ;;
    scripts/s22/time_heads.py)
      case " $2 " in *" --pilot "*) echo "pilot_$target" ;; *) [ -n "$job" ] && echo "times_${target}_job$job" ;; esac ;;
  esac
}

write_meta(){ # tag slot devices start [end exit]
  printf 'tag=%s\njob=%s\nslot=%s\ndevices=%s\nnode=%s\nstart=%s\n' "$1" "$JOB" "$2" "$3" "$NODE" "$4" > "$O/runs/$1.meta"
  [ $# -eq 4 ] || printf 'end=%s\nexit=%s\n' "$5" "$6" >> "$O/runs/$1.meta"
}

run_slot(){ # slot (uses the global LIST)
  local slot devices script arguments tag out rc start
  while IFS=$'\t' read -r slot devices script arguments; do
    [ "$slot" = "$1" ] || continue
    tag=$(tag_of "$script" "$arguments")
    [ -n "$tag" ] || { echo "line_without_tag exit=99"; continue; }
    out=$O/runs/$tag
    if [ -e "$out" ] || [ -e "$out.log" ] || [ -e "$out.meta" ]; then echo "$tag exit=97"; continue; fi
    mkdir "$out" || { echo "$tag exit=97"; continue; }
    start=$(date +%s)
    # written before the run too, so that the start is known if the job is stopped; a meta file without exit= is a run that did not end
    write_meta "$tag" "$slot" "$devices" "$start"
    ROCR_VISIBLE_DEVICES=$devices timeout -k 10 "$LIMIT" bash scripts/s8/python_env_s8.sh "$script" $arguments $DRY --out-dir "$out" \
      > "$out.log" 2>&1 < /dev/null
    rc=$?
    # a run counts as good only with OK in its check.txt
    [ "$rc" -eq 0 ] && [ "$(head -n 1 "$out/check.txt" 2>/dev/null)" != "$GOOD" ] && rc=3
    write_meta "$tag" "$slot" "$devices" "$start" "$(date +%s)" "$rc"
    echo "$tag exit=$rc"
  done < "$LIST"
}

TOTAL=0
for LIST in "${LISTS[@]}"; do
  echo "commit=$(git rev-parse HEAD 2>&1) job=$JOB node=$NODE list=$LIST"
  for slot in $(cut -f 1 "$LIST" | sort -un); do run_slot "$slot" & done
  wait
  TOTAL=$((TOTAL + $(grep -c . "$LIST")))
done
echo "=== S22_SLOTS_DONE ==="
if [ -n "$DRY" ]; then
  set +f
  if [ "$(cat "$O"/runs/*.meta | grep -c '^exit=0$')" -eq "$TOTAL" ]; then echo "DRY RUN OK"; else echo "DRY RUN FAILED"; exit 1; fi
fi
