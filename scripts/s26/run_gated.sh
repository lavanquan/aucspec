#!/bin/bash
# Checks the pilot gate (s26_first) before running s26_main.
set -euo pipefail
STAGE="$1"; LIST="$2"
export AUCSPEC_REPO="${SLURM_SUBMIT_DIR:-${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}}"
cd "$AUCSPEC_REPO" || exit 2
bash scripts/s8/python_env_s8.sh scripts/s26/preflight_s26.py --gate || exit 0
exec bash scripts/s26/run_slots.sh "$STAGE" "$LIST"
