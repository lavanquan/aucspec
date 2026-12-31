#!/bin/bash
# usage: run_slots.sh OUTDIR LIST
#        run_slots.sh --dry-run STAGE LIST [LIST ...]   with stand-ins for GPU, models and clock, into results/s19/dry/STAGE
#                                                       (results/s21/dry/STAGE for the stages s21_*)
# Runs the lines of a list. A line is `slot devices script arguments`, separated by tabs. The slots run side by side,
# the lines of one slot one after the other. OUTDIR and LIST are relative to the repository (AUCSPEC_REPO).
# A run writes into OUTDIR/runs/<tag>/, its stdout and stderr go to OUTDIR/runs/<tag>.log, its times and its exit code
# to OUTDIR/runs/<tag>.meta. The job output gets one line per run, "<tag> exit=<code>".
# Exit codes besides those of the script (0 OK, 3 PROBLEM in check.txt): 124 time limit reached (137 if it had to be
# killed), 97 the folder of the run is there already (nothing is touched), 99 the line cannot be read.
# A dry run replaces the output of an earlier dry run. Its last line is DRY RUN OK or DRY RUN FAILED.
set -f  # the arguments are never globbed
DRY=""; GOOD=OK; STAGE=""
if [ "$1" = --dry-run ]; then
  case "$2" in
    s19_check|s19_check7|s19_check14|s19_pilot|s19_loop|s19_today|s19_ordinary|s19_context|s19_32b_pilot|s19_32b) KIT=s19 ;;
    s21_first|s21_steps|s21_loop|s21_ordinary) KIT=s21 ;;
    *) echo "!! no stage $2" >&2; exit 2 ;;
  esac
  DRY=--dry-run; GOOD="DRY RUN OK"; STAGE=$2; O=results/$KIT/dry/$2; shift 2
  [ $# -ge 1 ] || { echo "usage: run_slots.sh OUTDIR LIST | --dry-run STAGE LIST [LIST ...]" >&2; exit 2; }
  LISTS=("$@")
else
  [ $# -eq 2 ] || { echo "usage: run_slots.sh OUTDIR LIST | --dry-run STAGE LIST [LIST ...]" >&2; exit 2; }
  O=$1; LISTS=("$2")
  STAGE=$(basename "$O")
fi
[ -n "$O" ] || { echo "usage: run_slots.sh OUTDIR LIST | --dry-run STAGE LIST [LIST ...]" >&2; exit 2; }
case "$O" in /*|*..*) echo "!! OUTDIR must be a path inside the repository, relative to it: $O" >&2; exit 2 ;; esac
# A job uses the folder it was submitted from. AUCSPEC_REPO counts outside a job only, because a login file on the
# cluster may name another worktree.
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

tag_of(){ # script arguments: the tag of a line, as s19_common.py gives it
  local target check clients seed client name
  case "$1" in
    scripts/s19/check_timing.py)
      target=$(value_of --target "$2"); check=$(value_of --check "$2")
      [ -n "$target" ] && [ -n "$check" ] && echo "check_${target}_$check" ;;
    scripts/s19/draft_timing.py) name=$(value_of --name "$2"); echo "draft${name:+_$name}" ;;
    scripts/s19/placement_loop.py)
      target=$(value_of --target "$2"); clients=$(value_of --clients "$2"); seed=$(value_of --seed "$2")
      client=$(value_of --client "$2"); check=$(value_of --check "$2")
      [ -n "$target" ] && [ -n "$clients" ] && [ -n "$seed" ] && [ -n "$client" ] && [ -n "$check" ] \
        && echo "loop_${target}_n${clients}_s${seed}_${client}_${check}" ;;
  esac
}

timeout_of(){ # stage list_file: line timeout in seconds
  local list_base
  list_base=$(basename "$2")
  case "$1" in
    s19_pilot|s19_loop|s19_32b_pilot|s19_32b) echo 4320 ;;
    s19_today) echo 1620 ;;
    s21_first|s21_loop) echo 4320 ;;
    s21_steps) echo 2160 ;;
    s21_ordinary) echo 2820 ;;
    s19_context)
      if [ "$list_base" = context_14b.txt ]; then echo 2520; else echo 2820; fi ;;
    *) echo 2820 ;;
  esac
}

kill_of(){ # stage: words for timeout. A line of an s21 stage that does not end at its limit is killed 10 seconds later
  case "$1" in s21_*) echo "-k 10" ;; esac
}

run_slot(){ # slot (uses globals LIST and LINE_TIMEOUT)
  local slot devices script arguments tag out rc start end threads
  while IFS=$'\t' read -r slot devices script arguments; do
    [ "$slot" = "$1" ] || continue
    tag=$(tag_of "$script" "$arguments")
    [ -n "$tag" ] || { echo "line_without_tag exit=99"; continue; }
    out=$O/runs/$tag
    if [ -e "$out" ] || [ -e "$out.log" ]; then echo "$tag exit=97"; continue; fi
    mkdir "$out" || { echo "$tag exit=97"; continue; }
    start=$(date +%s)
    # written before the run too, so that the start is known if the job is stopped; a meta file without exit= is a run that did not end
    printf 'tag=%s\njob=%s\nslot=%s\ndevices=%s\nnode=%s\nstart=%s\n' "$tag" "$JOB" "$slot" "$devices" "$NODE" "$start" > "$out.meta"
    threads=""; case " $arguments " in *" --one-thread "*) threads="env OMP_NUM_THREADS=1" ;; esac
    ROCR_VISIBLE_DEVICES=$devices $threads timeout $(kill_of "$STAGE") "$LINE_TIMEOUT" bash scripts/s8/python_env_s8.sh "$script" $arguments $DRY --out-dir "$out" \
      > "$out.log" 2>&1 < /dev/null
    rc=$?
    # a run counts as good only with OK in its check.txt
    [ "$rc" -eq 0 ] && [ "$(head -n 1 "$out/check.txt" 2>/dev/null)" != "$GOOD" ] && rc=3
    end=$(date +%s)
    printf 'tag=%s\njob=%s\nslot=%s\ndevices=%s\nnode=%s\nstart=%s\nend=%s\nexit=%s\n' \
      "$tag" "$JOB" "$slot" "$devices" "$NODE" "$start" "$end" "$rc" > "$out.meta"
    echo "$tag exit=$rc"
  done < "$LIST"
}

TOTAL_LINES=0
for LIST in "${LISTS[@]}"; do
  LINE_TIMEOUT=$(timeout_of "$STAGE" "$LIST")
  echo "commit=$(git rev-parse HEAD 2>&1) job=$JOB node=$NODE list=$LIST"
  for slot in $(cut -f 1 "$LIST" | sort -un); do run_slot "$slot" & done
  wait
  TOTAL_LINES=$((TOTAL_LINES + $(grep -c . "$LIST")))
done
echo "=== S19_SLOTS_DONE ==="
if [ -n "$DRY" ]; then
  set +f
  if [ "$(cat "$O"/runs/*.meta | grep -c '^exit=0$')" -eq "$TOTAL_LINES" ]; then echo "DRY RUN OK"; else echo "DRY RUN FAILED"; exit 1; fi
fi
