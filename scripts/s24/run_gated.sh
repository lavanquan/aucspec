#!/bin/bash
# Checks the pilot gate (s24_first) before running a gated s24_m1 or s24_m2 job.
set -euo pipefail
STAGE="$1"; LIST="$2"
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}}"
cd "$AUCSPEC_REPO" || exit 2
bash scripts/s8/python_env_s8.sh scripts/s24/preflight_s24.py --gate || exit 0
exec bash scripts/s24/run_slots.sh "$STAGE" "$LIST"
