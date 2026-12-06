#!/bin/bash
# B22: native vs fan-out verification micro-benchmark on one GCD (review comment p.12).
cd /software/projects/pawsey1257/quanla/aucspec
module load pawseyenv/2025.08 pytorch/2.7.1-rocm6.3.3
PROJECT=/software/projects/pawsey1257/quanla/aucspec
export PYTHONUSERBASE="$PROJECT/.pythonuserbase-rocm-vllm"
export HF_HOME="$PROJECT/.hf-home"; export HF_HUB_CACHE="$PROJECT/models"; export TRANSFORMERS_CACHE="$PROJECT/models"
export HF_HUB_OFFLINE=1; export PYTHONUNBUFFERED=1
mkdir -p results/s6_b22_verify_bench
ROCR_VISIBLE_DEVICES=0 python3 /scratch/pawsey1257/quanla/verify_bench.py Qwen/Qwen2.5-7B-Instruct results/s6_b22_verify_bench/native_vs_fanout.csv
