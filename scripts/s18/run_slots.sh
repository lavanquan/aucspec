#!/bin/bash
# usage: run_slots.sh OUTDIR LIST
# Runs the lines of a list. A line is `slot devices script arguments`, separated by tabs. The slots run side by side,
# the lines of one slot one after the other. OUTDIR and LIST are relative to the repository (AUCSPEC_REPO).
# A run writes into OUTDIR/runs/<tag>/, its stdout and stderr go to OUTDIR/runs/<tag>.log, its times and its exit code
# to OUTDIR/runs/<tag>.meta. The job output gets one line per run, "<tag> exit=<code>".
# Exit codes besides those of the script (0 OK, 3 PROBLEM in check.txt): 124 time limit reached, 97 the folder of the
# run is there already (nothing is touched), 96 not started, because two runs of this job had failed before (only in
# the jobs of the lists ordinary_*), 99 the line cannot be read.
set -f  # the arguments are never globbed
O=$1; LIST=$2
[ -n "$O" ] && [ -n "$LIST" ] && [ $# -eq 2 ] || { echo "usage: run_slots.sh OUTDIR LIST" >&2; exit 2; }
case "$O" in /*|*..*) echo "!! OUTDIR must be a path inside the repository, relative to it: $O" >&2; exit 2 ;; esac
# A job uses the folder it was submitted from. AUCSPEC_REPO counts outside a job only, because a login file on the
# cluster may name another worktree.
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ -f "$LIST" ] || { echo "!! list not found: $LIST in $PWD (AUCSPEC_REPO)" >&2; exit 2; }
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
JOB=${SLURM_JOB_ID:-local$$}
NODE=${SLURMD_NODENAME:-$(hostname)}
mkdir -p "$O/runs" "$O/jobs" || exit 2
FAILED=$O/jobs/failed_$JOB.txt   # one line for each failed run of this job, from all slots
: > "$FAILED"
case "$(basename "$LIST")" in ordinary_*) STOP_AFTER=2 ;; *) STOP_AFTER=0 ;; esac

value_of(){ # option arguments: the word behind the option
  local want=$1 word last=""; shift
  for word in $*; do [ "$last" = "$want" ] && { echo "$word"; return; }; last=$word; done
}

tag_of(){ # script arguments: the tag of a line, as s18_common.py gives it
  local workload clients seed target
  case "$1" in
    scripts/s18/ordinary_decoding.py)
      workload=$(value_of --workload "$2"); clients=$(value_of --clients "$2"); seed=$(value_of --seed "$2")
      [ -n "$workload" ] && [ -n "$clients" ] && [ -n "$seed" ] && echo "ordinary_${workload}_n${clients}_s${seed}" ;;
    scripts/s18/step_timing.py)
      target=$(value_of --target "$2"); [ -n "$target" ] && echo "timing_$target" ;;
  esac
}

run_slot(){ # slot
  local slot devices script arguments tag out limit rc start end
  while IFS=$'\t' read -r slot devices script arguments; do
    [ "$slot" = "$1" ] || continue
    tag=$(tag_of "$script" "$arguments")
    [ -n "$tag" ] || { echo "line_without_tag exit=99"; continue; }
    if [ "$STOP_AFTER" -gt 0 ] && [ "$(wc -l < "$FAILED")" -ge "$STOP_AFTER" ]; then echo "$tag exit=96"; continue; fi
    out=$O/runs/$tag
    if [ -e "$out" ] || [ -e "$out.log" ]; then echo "$tag exit=97"; continue; fi
    mkdir "$out" || { echo "$tag exit=97"; continue; }
    limit=900; [ "$script" = scripts/s18/step_timing.py ] && limit=2700
    start=$(date +%s)
    # written before the run too, so that the start is known if the job is stopped; a meta file without exit= is a run that did not end
    printf 'tag=%s\njob=%s\nslot=%s\ndevices=%s\nnode=%s\nstart=%s\n' "$tag" "$JOB" "$slot" "$devices" "$NODE" "$start" > "$out.meta"
    ROCR_VISIBLE_DEVICES=$devices timeout "$limit" bash scripts/s8/python_env_s8.sh "$script" $arguments --out-dir "$out" \
      > "$out.log" 2>&1 < /dev/null
    rc=$?
    # a run counts as good only with OK in its check.txt
    [ "$rc" -eq 0 ] && [ "$(head -n 1 "$out/check.txt" 2>/dev/null)" != OK ] && rc=3
    end=$(date +%s)
    printf 'tag=%s\njob=%s\nslot=%s\ndevices=%s\nnode=%s\nstart=%s\nend=%s\nexit=%s\n' \
      "$tag" "$JOB" "$slot" "$devices" "$NODE" "$start" "$end" "$rc" > "$out.meta"
    [ "$rc" -eq 0 ] || echo "$tag" >> "$FAILED"
    echo "$tag exit=$rc"
  done < "$LIST"
}

echo "commit=$(git rev-parse HEAD 2>&1) job=$JOB node=$NODE list=$LIST"
for slot in $(cut -f 1 "$LIST" | sort -un); do run_slot "$slot" & done
wait
echo "=== S18_SLOTS_DONE ==="
