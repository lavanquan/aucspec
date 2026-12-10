#!/bin/bash
# usage: bash scripts/s8/submit_s8.sh STAGE [go]
# Submits the jobs of one stage of scripts/s8/stages.txt: one sbatch per row, 8 GCDs, two slots
# (seq_slots_s8.sh). Stages marked "go" are submitted only with the word go, after a go message.
# Runs preflight.py on the stage first and submits nothing if it fails.
# Output: results/s8/<STAGE>/ (runs/, logs/, jobs/<stage>_<job>_<jobid>.out).
STAGE=$1; GO=${2:-}
[ -n "$STAGE" ] || { echo "usage: submit_s8.sh STAGE [go]" >&2; exit 2; }
[ -n "$AUCSPEC_REPO" ] || { echo "!! set AUCSPEC_REPO to the kit worktree" >&2; exit 2; }
cd "$AUCSPEC_REPO" || exit 2
K=scripts/s8
ROWS=$(awk -v s="$STAGE" '$1 !~ /^#/ && $1 == s' $K/stages.txt)
[ -n "$ROWS" ] || { echo "!! unknown stage $STAGE; stages: $(awk '$1 !~ /^#/ {print $1}' $K/stages.txt | sort -u | tr '\n' ' ')" >&2; exit 2; }
if awk '{print $5}' <<<"$ROWS" | grep -qx go && [ "$GO" != go ]; then
  echo "!! stage $STAGE runs only after a go message: bash $K/submit_s8.sh $STAGE go" >&2; exit 2
fi
bash $K/python_env_s8.sh $K/preflight.py --stage "$STAGE" || { echo "!! preflight failed; nothing submitted" >&2; exit 1; }
O=results/s8/$STAGE
mkdir -p "$O/jobs"
while read -r stage job mode time gate la lb; do
  LISTB=""; [ "$lb" != "-" ] && LISTB=$K/lists/$lb
  sbatch --parsable --partition="${S8_PARTITION:-gpu}" --account="${S8_ACCOUNT:-pawsey1257-gpu}" --gres=gpu:8 \
    --time="$time" --job-name="s8_${stage}_$job" --output="$O/jobs/${stage}_${job}_%j.out" \
    $K/seq_slots_s8.sh "$mode" "$O" "$K/lists/$la" $LISTB \
    || { echo "!! sbatch failed for $stage job $job" >&2; exit 1; }
done <<<"$ROWS"
