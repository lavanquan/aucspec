#!/bin/bash
# usage: seq_slots_s8.sh MODE OUTDIR listA [listB]
#        seq_slots_s8.sh --print-common MODE | --print-exports MODE   (used by preflight.py)
# Two slots of 4 GCDs per job, as scripts/s7/seq_slots_wt_native.sh: list A on GCDs 0-3, list B on
# GCDs 4-7, each list run line by line. One line = one run.
#   MODE native : v2_smoke.py runs after the COMMON string of scripts/s7/seq_slots_wt_native.sh
#   MODE fanout : v2_smoke.py runs after the COMMON string of scripts/s7/seq_slots_wt_native_fanout.sh
#   MODE agreement : each line is the argument line of scripts/s8/agreement_by_position.py
# The COMMON string and the exports of the matching s7 launcher are read from that file at run time.
# OUTDIR is relative to the repository (AUCSPEC_REPO). Each run writes into OUTDIR/runs/<tag>/, its
# stdout and stderr go to OUTDIR/runs/<tag>.log and its timing to OUTDIR/runs/<tag>.meta. The job
# output gets one line per run, "<tag> exit=<code>", and nothing else from the runs.
# Exit codes besides the run's own: 97 output of the tag exists already (run skipped),
# 98 the run left no smoke_summary.json, 99 the list line has no usable --tag or sets --out-dir.
set -f  # the argument words are never globbed (models.draft_devices=[cuda:1,...])

KIT_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

# Test-only hooks, honoured only with S8_TEST=1 (scripts/s8/tests): S8_NATIVE_LAUNCHER and
# S8_FANOUT_LAUNCHER replace the s7 launcher a COMMON string is read from, S8_SLOT_STAGGER the 20 s
# between the two slots. Set without S8_TEST=1 they stop the launcher, so a stray export cannot
# redirect a real run.
if [ "${S8_TEST:-}" != 1 ]; then
  for v in S8_NATIVE_LAUNCHER S8_FANOUT_LAUNCHER S8_SLOT_STAGGER; do
    [ -n "${!v:-}" ] && { echo "!! $v is a test-only variable; unset it (or set S8_TEST=1 in tests)" >&2; exit 2; }
  done
fi

launcher_for(){
  case "$1" in
    native) echo "${S8_NATIVE_LAUNCHER:-$KIT_REPO/scripts/s7/seq_slots_wt_native.sh}" ;;
    fanout) echo "${S8_FANOUT_LAUNCHER:-$KIT_REPO/scripts/s7/seq_slots_wt_native_fanout.sh}" ;;
    *) return 1 ;;
  esac
}

# COMMON of the s7 launcher of a mode, without its "--out-dir $O"
common_for(){
  local f line
  f=$(launcher_for "$1") || { echo "!! no COMMON for mode $1" >&2; return 1; }
  line=$(grep -m1 '^COMMON="' "$f") || { echo "!! no COMMON line in $f" >&2; return 1; }
  line=${line#COMMON=\"}; line=${line%\"}
  case "$line" in *'--out-dir $O') line=${line%'--out-dir $O'} ;; *) echo "!! COMMON of $f does not end in --out-dir \$O" >&2; return 1 ;; esac
  case "$line" in *'$'*|*'--out-dir'*) echo "!! unexpected variable or out-dir in COMMON of $f" >&2; return 1 ;; esac
  case "$line" in *--config*) ;; *) echo "!! COMMON of $f has no --config" >&2; return 1 ;; esac
  echo $line
}

# the exports of the s7 launcher of a mode (vLLM V1 switches, WISP_SERVICE_MS), not its AUCSPEC_REPO
exports_for(){
  local f
  f=$(launcher_for "$1") || return 0
  grep -E '^export [A-Z_][A-Z0-9_]*=' "$f" | grep -v '^export AUCSPEC_REPO='
}

if [ "$1" = "--print-common" ]; then
  common_for "$2"; exit $?
fi
if [ "$1" = "--print-exports" ]; then
  launcher_for "$2" > /dev/null || { echo "!! no launcher for mode $2" >&2; exit 1; }
  exports_for "$2"; exit 0
fi

MODE=$1; O=$2; LA=$3; LB=${4:-}
case "$MODE" in native|fanout|agreement) ;; *) echo "usage: seq_slots_s8.sh native|fanout|agreement OUTDIR listA [listB]" >&2; exit 2 ;; esac
[ -n "$O" ] && [ -n "$LA" ] || { echo "usage: seq_slots_s8.sh MODE OUTDIR listA [listB]" >&2; exit 2; }
case "$O" in /*|*..*) echo "!! OUTDIR must be a path inside the repository, relative to it: $O" >&2; exit 2 ;; esac
# A job uses the folder it was submitted from: submit_s8.sh submits from the kit worktree. AUCSPEC_REPO
# counts outside a job only, because a login file on the cluster may name another worktree.
# The export matters: without it scripts/run_v2_smoke.sh runs the main repository.
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-$AUCSPEC_REPO}"
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
KIT_REPO=$PWD   # sbatch runs a spooled copy of this script, so its own location is not the repository
for L in "$LA" $LB; do [ -f "$L" ] || { echo "!! list not found: $L in $PWD (AUCSPEC_REPO)" >&2; exit 2; }; done
if [ "$MODE" != agreement ]; then
  COMMON=$(common_for "$MODE") || exit 2
  eval "$(exports_for "$MODE")"
else
  COMMON=""
  eval "$(exports_for native)"   # the agreement runs use vLLM as the native runs do
fi
JOB=${SLURM_JOB_ID:-local$$}
NODE=${SLURMD_NODENAME:-$(hostname)}
mkdir -p "$O/runs" "$O/logs"

tags_of(){ sed -nE 's/(^|.* )--tag ([^ ]+).*/\2/p' "$1" | tr '\n' ' '; }

write_slot_meta(){ # slot list other_list
  local st
  {
    echo "commit=$(git rev-parse HEAD 2>&1)"
    echo "job=$JOB"; echo "slot=$1"; echo "node=$NODE"; echo "mode=$MODE"
    echo "list=$2"; echo "tags=$(tags_of "$2")"
    if [ -n "$3" ]; then echo "other_list=$3"; echo "other_tags=$(tags_of "$3")"; else echo "other_list=-"; fi
    # the kit's own output (results/s8, untracked) is left out; the pathspec equals s8_common.STATUS_PATHSPEC.
    # status_rc is git's exit code: package_runs.py reads tree_clean=unknown unless it is 0, as git_tree_clean does
    if st=$(git status --short -- . ':(exclude)results/s8' 2>&1); then echo "status_rc=0"; else echo "status_rc=$?"; fi
    echo "status_short_begin"; [ -z "$st" ] || printf '%s\n' "$st"; echo "status_short_end"
  } > "$O/logs/run_meta_${JOB}_$1.txt"
}

# exit code of a v2_smoke run: the wrapper, then v2_smoke.py, then the simulation it launched
smoke_exit(){ # rc log outdir
  local rc=$1 done_rc sim_rc
  [ "$rc" -ne 0 ] && { echo "$rc"; return; }
  done_rc=$(sed -nE 's/^=== V2_SMOKE_DONE exit=([0-9]+) ===$/\1/p' "$2" | tail -1)
  [ -n "$done_rc" ] && [ "$done_rc" -ne 0 ] && { echo "$done_rc"; return; }
  [ -f "$3/smoke_summary.json" ] || { echo 98; return; }
  # smoke_summary.json is json.dumps(rows, indent=1): one '"exit": <code>' per run
  sim_rc=$(grep -oE '"exit": -?[0-9]+' "$3/smoke_summary.json" | awk '{c=$2<0?-$2:$2; if(c>m)m=c; n++} END{if(n)print m+0}')
  echo "${sim_rc:-98}"
}

run_list(){ # list devices slot
  local line tag out log rc start end
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    tag=$(sed -nE 's/(^|.* )--tag ([A-Za-z0-9_.-]+)( .*|$)/\2/p' <<<"$line")
    case "$line" in *--out-dir*) tag="" ;; esac
    if [ -z "$tag" ]; then echo "line_without_tag exit=99"; continue; fi
    out=$O/runs/$tag; log=$out.log
    if [ -e "$out" ] || [ -e "$log" ]; then echo "$tag exit=97"; continue; fi
    mkdir -p "$out"
    start=$(date +%s)
    if [ "$MODE" = agreement ]; then
      ROCR_VISIBLE_DEVICES=$2 bash scripts/s8/python_env_s8.sh scripts/s8/agreement_by_position.py $line --out-dir "$out" > "$log" 2>&1
      rc=$?
    else
      ROCR_VISIBLE_DEVICES=$2 bash scripts/run_v2_smoke.sh $COMMON $line --out-dir "$out" > "$log" 2>&1
      rc=$(smoke_exit $? "$log" "$out")
    fi
    end=$(date +%s)
    printf 'tag=%s\nmode=%s\njob=%s\nslot=%s\nnode=%s\nstart_epoch=%s\nend_epoch=%s\nexit=%s\n' \
      "$tag" "$MODE" "$JOB" "$3" "$NODE" "$start" "$end" "$rc" > "$out.meta"
    echo "$tag exit=$rc"
  done < "$1"
}

write_slot_meta A "$LA" "$LB"
[ -n "$LB" ] && write_slot_meta B "$LB" "$LA"
run_list "$LA" 0,1,2,3 A &
sleep "${S8_SLOT_STAGGER:-20}"   # as the s7 launchers: slot B starts 20 s after slot A
[ -n "$LB" ] && run_list "$LB" 4,5,6,7 B &
wait
echo "=== SEQ_SLOTS_S8_DONE ==="
