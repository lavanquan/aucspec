#!/bin/bash
# usage: bash scripts/s8/python_env_s8.sh SCRIPT.py [args]
# Runs python3 from AUCSPEC_REPO in the environment of scripts/run_v2_smoke.sh (module, caches,
# triton overlay, offline Hugging Face), read from that file at run time so that the two cannot
# drift apart. Used for preflight.py and package_runs.py on a login node, and for the agreement runs.
# With several kit worktrees on disk, AUCSPEC_REPO must name the one this script belongs to, as in
# submit_s8.sh: else a shell that still exports another worktree would run the scripts of that one.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
[ "$(pwd -P)" = "$HERE" ] || { echo "!! AUCSPEC_REPO is $AUCSPEC_REPO but this script is in $HERE; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
ENV_LINES=$(grep -E '^(module load |PROJECT=|export |source )' scripts/run_v2_smoke.sh)
grep -q '^module load ' <<<"$ENV_LINES" && grep -q '^source scripts/setonix_vllm_env.sh' <<<"$ENV_LINES" \
  || { echo "!! environment lines not found in scripts/run_v2_smoke.sh" >&2; exit 2; }
eval "$ENV_LINES"
exec python3 "$@"
