#!/bin/bash
# usage: bash scripts/s25/package_s25.sh [--dry-run]
set -euo pipefail
DRY=""
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
cd "${AUCSPEC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}" || exit 2
BASE="results/s25${DRY:+/dry}"
PKG="$BASE/packages"
mkdir -p "$PKG"
for stage in s25_first s25_m3 s25_32b; do
  [ -d "$BASE/$stage" ] || continue
  TAR="$PKG/s25_${stage}.tar.gz"
  tar -czf "$TAR" -C "$BASE" "$stage"
  sha256sum "$TAR" > "${TAR}.sha256" 2>/dev/null || shasum -a 256 "$TAR" > "${TAR}.sha256"
  echo "PACKED $TAR"
done
echo "PACKAGE OK"
