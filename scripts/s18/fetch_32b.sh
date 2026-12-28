#!/bin/bash
# usage: bash scripts/s18/fetch_32b.sh
# Downloads the public weights of Qwen2.5-32B-Instruct (65.5 GB) once, on a login or data node. Needs no token.
# Does nothing if the weights are complete already. A broken download goes on where it stopped when the script runs again.
# Last line: "32B complete in <folder>" (exit code 0), or what is missing (exit code 1).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[ -n "$AUCSPEC_REPO" ] || { echo "!! AUCSPEC_REPO is not set; run: export AUCSPEC_REPO=$HERE" >&2; exit 2; }
cd "$HERE" || exit 2
bash scripts/s8/python_env_s8.sh -c '
import os, shutil, sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"  # the environment of the jobs is offline; this must come before the import below
sys.path.insert(0, "scripts/s18")
import s18_common as sc

models, cache = sc.TARGETS["32b"].models, os.environ.get("HF_HUB_CACHE")
found = sc.find_weights(models, cache)
if isinstance(found, list):
    folder = Path(models[-1])
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < 80e9:
        sys.exit(f"!! {free / 1e9:.0f} GB free in {folder}, 80 GB needed; nothing downloaded")
    from huggingface_hub import snapshot_download

    snapshot_download(models[0], local_dir=str(folder), token=False,
                      allow_patterns=["*.safetensors", "*.json", "merges.txt", "vocab.json"])
    found = sc.find_weights(models, cache)
if isinstance(found, list):
    sys.exit("!! " + found[-1])
print(f"32B complete in {found[1]}")
'
