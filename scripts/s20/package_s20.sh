#!/bin/bash
# usage: bash scripts/s20/package_s20.sh STAGE
STAGE=$1
ALL="s20_server_grid_7b14b|s20_server_grid_32b|s20_opencheck_ctrl|s20_opencheck_switch"
case "$STAGE" in
  s20_server_grid_7b14b|s20_server_grid_32b|s20_opencheck_ctrl|s20_opencheck_switch) ;;
  *) echo "usage: package_s20.sh $ALL" >&2; exit 2 ;;
esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
BASE=results/s20
NAME=s20_$STAGE.tar.gz
cd "$HERE/$BASE" 2>/dev/null && [ -d "$STAGE/runs" ] || { echo "!! no runs of $STAGE in $HERE/$BASE" >&2; exit 1; }
mkdir -p packages || exit 1
for f in "packages/$NAME" "packages/$NAME.sha256"; do
  [ -e "$f" ] && { echo "!! $BASE/$f exists, not overwritten" >&2; exit 1; }
done
if tar --version 2>/dev/null | grep -q GNU; then OWNER="--owner=0 --group=0 --numeric-owner"; else OWNER="--uid 0 --gid 0 --uname= --gname="; fi
tar $OWNER -czf "packages/$NAME.partial" "$STAGE" || { rm -f "packages/$NAME.partial"; exit 1; }
mv "packages/$NAME.partial" "packages/$NAME" || exit 1
if command -v sha256sum > /dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
(cd packages && $SUM "$NAME" > "$NAME.sha256") || exit 1
echo "$BASE/packages/$NAME"
echo "PACKAGE OK"
