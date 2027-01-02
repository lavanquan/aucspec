#!/bin/bash
# usage: bash scripts/s24/package_s24.sh [--dry-run]
set -euo pipefail
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
cd "${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}" || exit 2
BASE="results/s24${DRY:+/dry}"
PKG="$BASE/packages"
mkdir -p "$PKG"
for stage in s24_first s24_m1 s24_m2; do
  [ -d "$BASE/$stage" ] || continue
  TAR="$PKG/s24_${stage}.tar.gz"
  tar -czf "$TAR" -C "$BASE" "$stage"
  sha256sum "$TAR" > "${TAR}.sha256" 2>/dev/null || shasum -a 256 "$TAR" > "${TAR}.sha256"
  echo "PACKED $TAR"
done
echo "PACKAGE OK"
