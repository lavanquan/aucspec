#!/bin/bash
# usage: bash scripts/s21/package_s21.sh [--dry-run]
# Packs the output of all s21 stages, whatever there is of it (package_s21.py). The last line is PACKAGE OK or PACKAGE FAILED.
# --dry-run: the same for the output of the dry runs, in results/s21/dry.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
export AUCSPEC_REPO=$HERE
cd "$HERE" || { echo "PACKAGE FAILED"; exit 1; }
bash scripts/s8/python_env_s8.sh scripts/s21/package_s21.py "$@"
case $? in
  0) exit 0 ;;
  3) exit 1 ;;  # package_s21.py has said it
  *) echo "PACKAGE FAILED"; exit 1 ;;
esac
