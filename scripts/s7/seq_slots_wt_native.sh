#!/bin/bash
# usage: seq_slots.sh OUTDIR listA [listB]; each list file = one v2_smoke arg line per run, run sequentially per slot (4 GPUs each)
cd /scratch/pawsey1257/quanla/wt_native
export AUCSPEC_REPO=/scratch/pawsey1257/quanla/wt_native
export VLLM_USE_V1=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export WISP_SERVICE_MS=${WISP_SERVICE_MS:-148}
O=$1
COMMON="--config configs/capacity_frontier_v2_screen.yaml --measurement-seconds 120 --warmup-seconds 30 --set simulation.draft_execution_mode=device_model --set verification_batching.dispatch_mode=continuous --set simulation.population_n_max=64 --set simulation.questions_per_client=20 --set verification_batching.causal_release_bound=true --set controller.capacity_dpp.acceptance_estimate=ucb --set controller.device_service_accounting=spread --set verification_batching.theta_f_signal=fixed --set verification_batching.theta_f_fixed_ms=0.03 --set models.target_verify_mode=v1_native --set verification_batching.capacity_scheduler_theta_f=false --set verification_batching.server_queue_work=backlog --set controller.capacity_dpp.quadratic_drift_weight=1.0 --set controller.capacity_dpp.z_weight=50 --set models.draft_devices=[cuda:1,cuda:2,cuda:3] --out-dir $O"
COMMON=${COMMON/\/$O}
mkdir -p $O/logs
run_list(){ i=0; while IFS= read -r line; do [ -z "$line" ] && continue; i=$((i+1)); ROCR_VISIBLE_DEVICES=$2 bash scripts/run_v2_smoke.sh $COMMON $line > $O/logs/${SLURM_JOB_ID}_$3_$i.log 2>&1; done < "$1"; }
run_list "$2" 0,1,2,3 A &
sleep 20
[ -n "$3" ] && run_list "$3" 4,5,6,7 B &
wait
grep -h "^SMOKE" $O/logs/${SLURM_JOB_ID}_*.log
echo "=== SEQ_SLOTS_DONE ==="
