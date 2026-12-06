#!/bin/bash
# B23: validate verify_mode=v1_native against prefix_fanout on a fixed greedy trace, and profile both in situ
# (7B and 14B targets, 1 GCD). Worktree /scratch/pawsey1257/quanla/wt_native (branch s7-native-verify).
set -x
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_native
cd $AUCSPEC_REPO
module load pawseyenv/2025.08 pytorch/2.7.1-rocm6.3.3
PROJECT=/software/projects/pawsey1257/quanla/aucspec
export PYTHONUSERBASE="$PROJECT/.pythonuserbase-rocm-vllm"
export PYTHONPYCACHEPREFIX="/scratch/pawsey1257/quanla/.pycache"
export TRITON_CACHE_DIR="$PROJECT/.triton-cache"
export XDG_CACHE_HOME="$PROJECT/.cache"
export HF_HOME="$PROJECT/.hf-home"
export HF_HUB_CACHE="$PROJECT/models"
export HF_DATASETS_CACHE="$PROJECT/.hf-datasets-cache"
export TRANSFORMERS_CACHE="$PROJECT/models"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT/.torchinductor-cache"
export PYTHONUNBUFFERED=1
export VLLM_NO_USAGE_STATS=1
source scripts/setonix_vllm_env.sh
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
O=results/s7_b23_native_check
M14=/software/projects/pawsey1257/quanla/specplan-models/huggingface/Qwen2.5-14B-Instruct
for spec in "7b:Qwen/Qwen2.5-7B-Instruct" "14b:$M14"; do
  tag=${spec%%:*}; model=${spec#*:}
  VLLM_USE_V1=0 python3 /scratch/pawsey1257/quanla/native_check.py prefix_fanout $O/$tag $model || echo "!! fanout $tag failed"
  VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 python3 /scratch/pawsey1257/quanla/native_check.py v1_native $O/$tag $model || echo "!! native $tag failed"
done
grep -h "^CHECK" $O/*/../*.log 2>/dev/null
echo "=== B23_DONE ==="
