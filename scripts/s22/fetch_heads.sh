#!/bin/bash
# usage: bash scripts/s22/fetch_heads.sh
# Loads the public weights of the five draft heads of heads.txt (4.8 GB) once, on a login node. Needs no token, no module and no Python.
# Of each repository only config.json and model.safetensors, by its revision, into /scratch/pawsey1257/$USER/s22-heads/<name>/ (S22_HEADS
# names another folder). Size and sha256 are compared. A file that is complete is not loaded again, and a broken download goes on where it
# stopped, so the same command can always be given again.
# Last line: HEADS COMPLETE (exit code 0), or HEADS NOT COMPLETE and what to do (exit code 1).
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
BASE=${S22_HEADS:-/scratch/pawsey1257/$USER/s22-heads}
HUB=${S22_HUB:-https://huggingface.co}   # a test names a folder of files here

digest(){ sha256sum "$1" 2>/dev/null | cut -d ' ' -f 1; }

get(){ # url file bytes(or -) sha256: prints the problem, if there is one
  local url=$1 file=$2 bytes=$3 want=$4 part=$2.partial have said
  [ "$(digest "$file")" = "$want" ] && return 0
  rm -f "$file"
  have=$(cat "$part" 2>/dev/null | wc -c)
  # without a known length, or longer than the file: begin anew
  if [ "$bytes" = - ] || [ "$have" -gt "$bytes" ]; then rm -f "$part"; have=0; fi
  if [ "$bytes" = - ] || [ "$have" -lt "$bytes" ]; then
    # the exit code is not asked: some versions of curl end with 0 although there was no file. Size and sha256 decide
    said=$(curl --fail --location --silent --show-error --retry 5 --retry-delay 5 --connect-timeout 30 --speed-limit 10000 --speed-time 60 \
      --continue-at - --output "$part" "$url" 2>&1)
  fi
  have=$(cat "$part" 2>/dev/null | wc -c); have=$((have))
  if [ ! -s "$part" ] || { [ "$bytes" != - ] && [ "$have" -ne "$bytes" ]; }; then
    echo "$have of $bytes bytes were loaded. $(printf '%s' "$said" | tail -n 1)"; return 1
  fi
  if [ "$(digest "$part")" != "$want" ]; then
    rm -f "$part"; echo "another sha256 than in heads.txt; the file was removed"; return 1
  fi
  mv "$part" "$file" || { echo "the file cannot be renamed"; return 1; }
}

BAD=0; COUNT=0
while IFS=$'\t' read -r name target repository revision bytes sha256 config_sha256; do
  case "$name" in \#*|'') continue ;; esac
  COUNT=$((COUNT + 1)); GOOD=1
  echo "$name: $repository"
  mkdir -p "$BASE/$name" || GOOD=0
  problem=$(get "$HUB/$repository/resolve/$revision/config.json" "$BASE/$name/config.json" - "$config_sha256") \
    || { echo "!! $name config.json: $problem"; GOOD=0; }
  problem=$(get "$HUB/$repository/resolve/$revision/model.safetensors" "$BASE/$name/model.safetensors" "$bytes" "$sha256") \
    || { echo "!! $name model.safetensors: $problem"; GOOD=0; }
  if [ "$GOOD" = 1 ]; then echo "$name: complete"; else BAD=1; fi
done < "$KIT/heads.txt"
if [ "$BAD" = 0 ] && [ "$COUNT" = 5 ]; then echo "HEADS COMPLETE"; exit 0; fi
echo "HEADS NOT COMPLETE. Please give the same command again: bash scripts/s22/fetch_heads.sh. If it ends like this twice, please send this output"
exit 1
