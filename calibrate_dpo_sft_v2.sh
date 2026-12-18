#!/usr/bin/env bash
# v2 lambda0 on 32 fixed batches, then initial gradient diagnostics.
# Writes lambda0_v2.json. Does not overwrite historical lambda0.json.
# No optimizer step. Rank 0 uses one GPU.

set -euo pipefail

detect_mpi_rank() {
  for v in \
    OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_LOCAL_RANK \
    PMI_RANK PMIX_RANK \
    SLURM_PROCID SLURM_LOCALID \
    RANK LOCAL_RANK
  do
    if [[ -n "${!v:-}" ]]; then
      echo "${!v}"
      return 0
    fi
  done
  echo "0"
}

detect_mpi_size() {
  for v in \
    OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_SIZE \
    PMI_SIZE \
    SLURM_NTASKS SLURM_NPROCS SLURM_NTASKS_PER_NODE \
    WORLD_SIZE
  do
    if [[ -n "${!v:-}" ]] && [[ "${!v}" != "0" ]]; then
      echo "${!v}"
      return 0
    fi
  done
  echo "1"
}

ROOT="/home/jovyan/kruzhilov/soft_dpo"
EXP="$ROOT/experiments/dpo_sft_coupling"
DONE="$EXP/.calibrate_dpo_sft_v2.done"
LOG_ROOT="/home/jovyan/kruzhilov/logs"

MPI_RANK="$(detect_mpi_rank)"
MPI_SIZE="$(detect_mpi_size)"
if [[ "$MPI_SIZE" -gt 1 && "$MPI_RANK" -ne 0 ]]; then
  echo "calibrate: rank ${MPI_RANK} waits for rank 0"
  sleep 15
  for _ in $(seq 1 1080); do
    if [[ -f "$DONE" ]]; then
      echo "calibrate: rank ${MPI_RANK} sees rank 0 finished"
      exit 0
    fi
    sleep 20
  done
  echo "calibrate: rank ${MPI_RANK} timed out"
  exit 1
fi

if [[ -f /home/jovyan/kruzhilov/env.sh ]]; then
  # shellcheck source=/dev/null
  source /home/jovyan/kruzhilov/env.sh
fi

unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK ROLE
unset OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_RANK
unset OMPI_COMM_WORLD_LOCAL_SIZE OMPI_MCA_orte_hnp_uri
unset PMI_RANK PMI_SIZE PMIX_RANK PMIX_NAMESPACE
unset SLURM_PROCID SLURM_LOCALID SLURM_NTASKS SLURM_NPROCS
unset SLURM_STEP_ID SLURM_STEP_NUM_TASKS SLURM_STEP_GPUS
unset TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

n_visible=0
if command -v nvidia-smi >/dev/null 2>&1; then
  n_visible="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
fi
if [[ "$n_visible" -gt 1 ]]; then
  export CUDA_VISIBLE_DEVICES=0
fi

mkdir -p "$LOG_ROOT" "$EXP" "$EXP/diagnostics_v2"
rm -f "$DONE"
LOGFILE="$LOG_ROOT/calibrate_dpo_sft_v2_$$.log"

set +e
{
  echo "calibrate output: $EXP/lambda0_v2.json"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} visible_gpus=$n_visible"
  cd "$ROOT"
  python3 experiments/dpo_sft_coupling/calibrate_lambda.py --beta0 0.1 --batch-size 24 --n-batches 32 --base-model 4b --seed 43 --logprob-precision fp32 \
    && python3 experiments/dpo_sft_coupling/diagnose_gradients.py --n-batches 32 --base-model 4b --lr 1e-6 --seed 43 --logprob-precision fp32 --lambda0-json experiments/dpo_sft_coupling/lambda0_v2.json
} 2>&1 | tee "$LOGFILE"
status=${PIPESTATUS[0]}
set -e
touch "$DONE"
exit "$status"
