#!/bin/bash
# usage: bash scripts/s22/package_s22.sh [--dry-run]
# Packs the output of all s22 stages, whatever there is of it (package_s22.py). The last lines say what to send or what to do.
# Exit code: 0 PACKAGE OK, 2 there is nothing to pack, 1 PACKAGE FAILED.
# --dry-run: the same for the output of the dry runs, in results/s22/dry.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
export AUCSPEC_REPO=$HERE
cd "$HERE" || { echo "PACKAGE FAILED"; exit 1; }
bash scripts/s8/python_env_s8.sh scripts/s22/package_s22.py "$@"
case $? in
  0) exit 0 ;;
  3) exit 1 ;;  # package_s22.py has said it
  4) exit 2 ;;
  *) echo "Please send this output. Nothing of the runs was changed"; echo "PACKAGE FAILED"; exit 1 ;;
esac
