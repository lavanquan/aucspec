#!/bin/bash
# Checks the pilot gate (s25_first) before running s25_m3.
set -euo pipefail
STAGE="$1"; LIST="$2"
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}}"
cd "$AUCSPEC_REPO" || exit 2
bash scripts/s8/python_env_s8.sh scripts/s25/preflight_s25.py --gate || exit 0
exec bash scripts/s25/run_slots.sh "$STAGE" "$LIST"
