#!/bin/bash
# usage: bash scripts/s18/package_s18.sh STAGE
# Packs results/s18/STAGE (all run folders, logs, meta files and job outputs) into
# results/s18/packages/s18_STAGE.tar.gz and writes its sha256 beside it. An existing package is not overwritten.
STAGE=$1
case "$STAGE" in s18_first|s18_ordinary|s18_timing|s18_32b) ;; *) echo "usage: package_s18.sh s18_first|s18_ordinary|s18_timing|s18_32b" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$HERE/results/s18" 2>/dev/null && [ -d "$STAGE/runs" ] || { echo "!! no runs of $STAGE in $HERE/results/s18" >&2; exit 1; }
NAME=s18_$STAGE.tar.gz
mkdir -p packages || exit 1
for f in "packages/$NAME" "packages/$NAME.sha256"; do
  [ -e "$f" ] && { echo "!! results/s18/$f exists, not overwritten" >&2; exit 1; }
done
rm -f "packages/$NAME.partial"
tar -czf "packages/$NAME.partial" "$STAGE" || { rm -f "packages/$NAME.partial"; echo "!! tar failed; no package written" >&2; exit 1; }
mv "packages/$NAME.partial" "packages/$NAME" || exit 1
if command -v sha256sum > /dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
(cd packages && $SUM "$NAME" > "$NAME.sha256") || { echo "!! sha256 failed" >&2; exit 1; }
runs=0; ended=0
for d in "$STAGE"/runs/*/; do
  [ -d "$d" ] || continue
  runs=$((runs + 1)); grep -q '^exit=' "${d%/}.meta" 2>/dev/null && ended=$((ended + 1))
done
echo "results/s18/packages/$NAME: $runs run folders, $ended of them ended"
