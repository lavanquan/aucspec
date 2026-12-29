#!/bin/bash
# usage: bash scripts/s19/package_s19.sh [--dry-run] STAGE
#        bash scripts/s19/package_s19.sh [--dry-run] --check STAGE     only checks a package that is there
# Packs results/s19/STAGE (all run folders, logs, meta files and job outputs) into
# results/s19/packages/s19_STAGE.tar.gz, writes its sha256 beside it and checks the package (check_package.py). An
# existing package is not overwritten. The last line is PACKAGE OK or PACKAGE FAILED, the exit code that of
# check_package.py, or 1 if nothing was packed.
# --dry-run: the same for the output of `run_slots.sh --dry-run`, in results/s19/dry. Such a package never passes.
BASE=results/s19; ONLY_CHECK=""
[ "$1" = --dry-run ] && { BASE=results/s19/dry; shift; }
[ "$1" = --check ] && { ONLY_CHECK=1; shift; }
STAGE=$1
ALL="s19_check|s19_check7|s19_check14|s19_pilot|s19_loop|s19_today|s19_ordinary|s19_context|s19_32b_pilot|s19_32b"
case "$STAGE" in
  s19_check|s19_check7|s19_check14|s19_pilot|s19_loop|s19_today|s19_ordinary|s19_context|s19_32b_pilot|s19_32b) ;;
  *) echo "usage: package_s19.sh [--dry-run] [--check] $ALL" >&2; exit 2 ;;
esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
NAME=s19_$STAGE.tar.gz
if [ -z "$ONLY_CHECK" ]; then
  cd "$HERE/$BASE" 2>/dev/null && [ -d "$STAGE/runs" ] || { echo "!! no runs of $STAGE in $HERE/$BASE" >&2; exit 1; }
  mkdir -p packages || exit 1
  for f in "packages/$NAME" "packages/$NAME.sha256"; do
    [ -e "$f" ] && { echo "!! $BASE/$f exists, not overwritten" >&2; exit 1; }
  done
  rm -f "packages/$NAME.partial"
  # the names of the user and of the group stay out of the archive
  if tar --version 2>/dev/null | grep -q GNU; then OWNER="--owner=0 --group=0 --numeric-owner"; else OWNER="--uid 0 --gid 0 --uname= --gname="; fi
  tar $OWNER -czf "packages/$NAME.partial" "$STAGE" || { rm -f "packages/$NAME.partial"; echo "!! tar failed; no package written" >&2; exit 1; }
  mv "packages/$NAME.partial" "packages/$NAME" || exit 1
  if command -v sha256sum > /dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
  (cd packages && $SUM "$NAME" > "$NAME.sha256") || { echo "!! sha256 failed" >&2; exit 1; }
fi
cd "$HERE" || exit 1
export AUCSPEC_REPO=$HERE
echo "$BASE/packages/$NAME"
bash scripts/s8/python_env_s8.sh scripts/s19/check_package.py "$STAGE" "$BASE/packages/$NAME"
