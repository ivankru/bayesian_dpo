#!/usr/bin/env bash
# DPO+SFT multi-seed launcher. Does not edit universal.sh or the seed-43 v2 scripts.
# Dry-run of all 16 new commands:
#   DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_multiseed.sh
# One 4-GPU wave:
#   TRAIN_SEED=44 POINT_OFFSET=0 bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_multiseed.sh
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

MPI_RANK="$(detect_mpi_rank)"
MPI_SIZE="$(detect_mpi_size)"
POINT_OFFSET="${POINT_OFFSET:-0}"
DRY_RUN="${DRY_RUN:-0}"
TRAIN_SEED="${TRAIN_SEED:-}"
CALIBRATION_MODEL_SEED="${CALIBRATION_MODEL_SEED:-43}"
ALL_SEEDS_DRY_RUN="${ALL_SEEDS_DRY_RUN:-0}"

on_signal() {
  echo "Received $1: stopping child trainings." >&2
}
CHILD_PIDS=()
cleanup() {
  local pid
  for pid in "${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"}"; do
    if kill -0 "$pid" 2>/dev/null; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
}
trap 'on_signal SIGTERM; cleanup' TERM
trap 'on_signal SIGINT; cleanup' INT
trap cleanup EXIT

REPO_ROOT="/home/jovyan/kruzhilov"
SOFT_DPO="$REPO_ROOT/soft_dpo"
STEER="$SOFT_DPO/dpo_sft_steer.py"
LAMBDA_JSON="$SOFT_DPO/experiments/dpo_sft_coupling/lambda0_v2.json"
LOG_ROOT="$REPO_ROOT/logs"
OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/dpo_sft_coupling_v2"

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/env.sh"
fi

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$LOG_ROOT"
if [[ "$DRY_RUN" != "1" ]]; then
  exec >"$LOG_ROOT/universal_batch_dpo_sft_multiseed_$$.log" 2>&1
fi
echo "Started: $(date -Is)"
echo "MPI_RANK=$MPI_RANK MPI_SIZE=$MPI_SIZE POINT_OFFSET=$POINT_OFFSET DRY_RUN=$DRY_RUN TRAIN_SEED=${TRAIN_SEED:-} CALIBRATION_MODEL_SEED=$CALIBRATION_MODEL_SEED"

pick_python() {
  local candidate
  for candidate in "${PYTHON:-}" python3 /home/jovyan/.mlspace/envs/deepspeed/bin/python3; do
    [[ -z "$candidate" ]] && continue
    if ! command -v "$candidate" >/dev/null 2>&1; then
      continue
    fi
    if "$candidate" -c "import torch" >/dev/null 2>&1; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

clear_distributed_env() {
  unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK ROLE
  unset OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_RANK
  unset OMPI_COMM_WORLD_LOCAL_SIZE OMPI_MCA_orte_hnp_uri
  unset PMI_RANK PMI_SIZE PMIX_RANK PMIX_NAMESPACE
  unset SLURM_PROCID SLURM_LOCALID SLURM_NTASKS SLURM_NPROCS
  unset SLURM_STEP_ID SLURM_STEP_NUM_TASKS SLURM_STEP_GPUS
  unset TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT
}

PYTHON="$(pick_python || true)"
if [[ -z "${PYTHON}" ]]; then
  echo "ERROR: python with torch was not found" >&2
  exit 1
fi

POINTS=(
  "--loss-mode standard_sft --beta 0.01"
  "--loss-mode normalized_sft --beta 0.01"
  "--loss-mode standard_sft --beta 0.5"
  "--loss-mode normalized_sft --beta 0.5"
  "--loss-mode corrected_sft --beta 0.01"
  "--loss-mode corrected_sft --beta 0.5"
  "--loss-mode standard_sft --beta 0.1"
  "--loss-mode pure_sft --beta 0.1"
)

if [[ ! -f "$LAMBDA_JSON" ]]; then
  echo "ERROR: missing $LAMBDA_JSON. Do not recalibrate; restore the seed-43 file." >&2
  exit 1
fi

SFT_WEIGHT="$("$PYTHON" -c 'import json,sys
p=json.load(open(sys.argv[1]))
assert p.get("logprob_precision")=="fp32", p.get("logprob_precision")
assert int(p.get("model_seed", -1))==int(sys.argv[2]), (p.get("model_seed"), sys.argv[2])
assert abs(float(p.get("beta0", 0.1)) - 0.1) < 1e-12
assert int(p.get("batch_size", 24))==24
assert int(p.get("calibration_seed", -1))==12345
lam=float(p["lambda0"])
assert lam==lam and lam>0
print(lam)' "$LAMBDA_JSON" "$CALIBRATION_MODEL_SEED")"
echo "sft_weight=$SFT_WEIGHT calibration_model_seed=$CALIBRATION_MODEL_SEED"

output_dir_for() {
  local seed="$1"
  local line="$2"
  # shellcheck disable=SC2086
  "$PYTHON" "$STEER" --print-output-dir --sft-weight "$SFT_WEIGHT" \
    --lr 1e-6 --batch-size 24 --seed "$seed" --max-steps 500 --base-model 4b \
    --output-root "$SOFT_DPO" --calibration-model-seed "$CALIBRATION_MODEL_SEED" $line
}

print_command() {
  local seed="$1"
  local gpu="$2"
  local point="$3"
  local line="$4"
  local out_dir
  out_dir="$(output_dir_for "$seed" "$line")"
  if [[ "$out_dir" == *"_seed_43" ]]; then
    echo "ERROR: refusing seed-43 output dir $out_dir" >&2
    exit 1
  fi
  echo "seed=$seed gpu=$gpu point=$point output=$out_dir lambda0=$SFT_WEIGHT"
  echo "CMD: $PYTHON $STEER --sft-weight $SFT_WEIGHT --lambda0-json $LAMBDA_JSON --calibration-model-seed $CALIBRATION_MODEL_SEED --lr 1e-6 --batch-size 24 --seed $seed --max-steps 500 --base-model 4b --output-root $SOFT_DPO --output-dir $out_dir --logprob-precision fp32 --save-every 50 --save-adapter-steps 200,300,500 --min-free-disk-gb 8 --checkpoint-keep-last 1 $line"
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry-run: no model load and no training"
  "$PYTHON" "$SOFT_DPO/experiments/dpo_sft_coupling/disk_budget.py" --runs 16 --concurrent 4
  echo "lambda json: $LAMBDA_JSON"
  "$PYTHON" -c 'import json,sys; p=json.load(open(sys.argv[1])); print("lambda0", p.get("lambda0"), "precision", p.get("logprob_precision"), "model_seed", p.get("model_seed"), "calibration_seed", p.get("calibration_seed"))' "$LAMBDA_JSON"
  seeds=()
  if [[ "$ALL_SEEDS_DRY_RUN" == "1" || -z "$TRAIN_SEED" ]]; then
    seeds=(44 45)
  else
    seeds=("$TRAIN_SEED")
  fi
  for seed in "${seeds[@]}"; do
    if [[ "$seed" == "43" ]]; then
      echo "ERROR: seed 43 is already finished and is not relaunched" >&2
      exit 1
    fi
    idx=0
    for line in "${POINTS[@]}"; do
      gpu=$((idx % 4))
      print_command "$seed" "$gpu" "$idx" "$line"
      idx=$((idx + 1))
    done
  done
  echo "output root: $OUT_ROOT"
  echo "seed 43 directories are left unchanged"
  trap - EXIT
  exit 0
fi

if [[ -z "$TRAIN_SEED" ]]; then
  echo "ERROR: TRAIN_SEED is required for a real launch" >&2
  exit 1
fi
if [[ "$TRAIN_SEED" == "43" ]]; then
  echo "ERROR: seed 43 results must stay unchanged" >&2
  exit 1
fi

launch_point() {
  local line="$1"
  local out_dir
  out_dir="$(output_dir_for "$TRAIN_SEED" "$line")"
  echo "OUTPUT_DIR: $out_dir"
  if [[ "$out_dir" == *"_seed_43"* ]]; then
    echo "ERROR: refusing to write a seed-43 directory" >&2
    exit 1
  fi
  if [[ -f "$out_dir/train.log" ]] && grep -q "Run status: SUCCESS" "$out_dir/train.log"; then
    echo "skip SUCCESS: $out_dir"
    return 0
  fi
  local -a cmd=(
    "$PYTHON" "$STEER"
    --sft-weight "$SFT_WEIGHT"
    --lambda0-json "$LAMBDA_JSON"
    --calibration-model-seed "$CALIBRATION_MODEL_SEED"
    --lr 1e-6
    --batch-size 24
    --seed "$TRAIN_SEED"
    --max-steps 500
    --base-model 4b
    --output-root "$SOFT_DPO"
    --output-dir "$out_dir"
    --logprob-precision fp32
    --save-every 50
    --save-adapter-steps 200,300,500
    --min-free-disk-gb 8
    --checkpoint-keep-last 1
  )
  # shellcheck disable=SC2206
  local extra=( $line )
  cmd+=("${extra[@]}")
  if [[ -f "$out_dir/latest/trainer_state.pt" ]]; then
    if [[ -f "$out_dir/latest/optimizer.pt" ]]; then
      cmd+=(--resume "$out_dir")
      echo "resume $out_dir"
    else
      echo "ERROR: $out_dir has latest/trainer_state.pt but no optimizer.pt; cannot resume. Remove the incomplete run directory to start over." >&2
      exit 1
    fi
  fi
  echo "CMD: ${cmd[*]}"
  clear_distributed_env
  exec "${cmd[@]}"
}

n_points="${#POINTS[@]}"
n_visible=0
if command -v nvidia-smi >/dev/null 2>&1; then
  n_visible="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
fi
echo "visible_gpus=$n_visible points=$n_points train_seed=$TRAIN_SEED"

if [[ "$MPI_SIZE" -le 1 && "$n_visible" -ge 1 ]]; then
  echo "mode: local-fork"
  start="$POINT_OFFSET"
  last=$((start + n_visible - 1))
  if [[ "$last" -ge "$n_points" ]]; then
    last=$((n_points - 1))
  fi
  gpu=0
  for ((idx=start; idx<=last; idx++)); do
    line="${POINTS[$idx]}"
    echo "[GPU $gpu] point $idx: $line"
    (
      trap - EXIT TERM INT
      export CUDA_VISIBLE_DEVICES="$gpu"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      launch_point "$line"
    ) &
    CHILD_PIDS+=("$!")
    gpu=$((gpu + 1))
  done
  if [[ "${#CHILD_PIDS[@]}" -eq 0 ]]; then
    echo "nothing to launch"
    trap - EXIT
    exit 0
  fi
  fail=0
  set +e
  for pid in "${CHILD_PIDS[@]}"; do
    wait "$pid"
    rc=$?
    echo "child pid=$pid exit=$rc"
    if [[ "$rc" -ne 0 ]]; then
      fail=1
    fi
  done
  set -e
  CHILD_PIDS=()
  trap - EXIT
  if [[ "$last" -lt $((n_points - 1)) ]]; then
    echo "WARNING: launched points ${start}-${last} only. Remaining points need POINT_OFFSET=$((last + 1))."
  fi
  exit "$fail"
fi

echo "mode: one-point-per-process"
point_idx=$((MPI_RANK + POINT_OFFSET))
if [[ "$point_idx" -ge "$n_points" ]]; then
  echo "rank $MPI_RANK offset $POINT_OFFSET is past the last point. exit 0."
  trap - EXIT
  exit 0
fi
if [[ "$n_visible" -gt 1 ]]; then
  export CUDA_VISIBLE_DEVICES="$MPI_RANK"
  echo "pin CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi
set +e
launch_point "${POINTS[$point_idx]}"
rc=$?
set -e
trap - EXIT
exit "$rc"
