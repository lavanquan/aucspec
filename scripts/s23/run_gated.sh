#!/bin/bash
# Checks gate on s23_first before launching run_slots.sh for s23_loop.
set -uo pipefail
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
STAGE="$1"; LIST="$2"
cd "${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}" || exit 2
BASE="results/s23${DRY:+/dry}"
if [ -n "$DRY" ]; then
  python3 scripts/s23/preflight_s23.py --gate --base "$BASE" || exit 0
  exec bash scripts/s23/run_slots.sh --dry-run "$STAGE" "$LIST"
else
  bash scripts/s8/python_env_s8.sh scripts/s23/preflight_s23.py --gate --base "$BASE" || exit 0
  exec bash scripts/s23/run_slots.sh "$STAGE" "$LIST"
fi
