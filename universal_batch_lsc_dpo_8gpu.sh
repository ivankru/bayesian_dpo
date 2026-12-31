#!/usr/bin/env bash
# Dynamic DPO vs Dynamic Normalized DPO. One process per GPU, paired beta IPC.
# Dry-run:
#   DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Two-GPU smoke of seed 43:
#   SMOKE=1 SMOKE_GPUS=2 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Full 8-GPU launch:
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Resume unfinished pairs from the last mutually confirmed checkpoint:
#   RESUME=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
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
SMOKE="${SMOKE:-0}"
SMOKE_GPUS="${SMOKE_GPUS:-2}"
RESUME="${RESUME:-0}"
IPC_TIMEOUT_SEC="${IPC_TIMEOUT_SEC:-7200}"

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
STEER="$SOFT_DPO/lsc_dpo_steer.py"
LOG_ROOT="$REPO_ROOT/logs"
OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1"
if [[ "${SMOKE:-0}" == "1" ]]; then
  OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1_smoke"
fi

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/env.sh"
fi

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$LOG_ROOT"
if [[ "$DRY_RUN" != "1" && "${SHARE_RUN_ID_TEST:-0}" != "1" ]]; then
  exec >"$LOG_ROOT/universal_batch_lsc_dpo_8gpu_$$.log" 2>&1
fi
echo "Started: $(date -Is)"
echo "MPI_RANK=$MPI_RANK MPI_SIZE=$MPI_SIZE POINT_OFFSET=$POINT_OFFSET DRY_RUN=$DRY_RUN SMOKE=$SMOKE RESUME=$RESUME"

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
  unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK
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

# GPU map: even = B, odd = C, seeds 43-46.
POINTS=(
  "B 43"
  "C 43"
  "B 44"
  "C 44"
  "B 45"
  "C 45"
  "B 46"
  "C 46"
)

MAX_STEPS=500
SAVE_EVERY=50
VAL_EVERY=100
SKIP_KL_FLAG=()
MAX_VAL_FLAG=()
RUN_PREFIX="lsc"
if [[ "$SMOKE" == "1" ]]; then
  MAX_STEPS=3
  SAVE_EVERY=1
  VAL_EVERY=3
  SKIP_KL_FLAG=(--skip-kl)
  MAX_VAL_FLAG=(--max-val-pairs 24)
  RUN_PREFIX="lsc_smoke"
  POINTS=(
    "B 43"
    "C 43"
  )
fi

resolve_run_id() {
  if [[ -n "${RUN_ID:-}" ]]; then
    return 0
  fi
  # Dry-run and a single local process can mint an id alone. MPI ranks must
  # share one id: $$ is the per-rank PID and made B/C ignore each other.
  if [[ "$DRY_RUN" == "1" || "$MPI_SIZE" -le 1 ]]; then
    RUN_ID="${RUN_PREFIX}_$(date +%Y%m%dT%H%M%S)_$$"
    return 0
  fi
  mkdir -p "$OUT_ROOT"
  local pub="$OUT_ROOT/.shared_run_id"
  local gen="$OUT_ROOT/.shared_run_id.gen"
  local started
  started="$(date +%s)"
  if [[ "$MPI_RANK" == "0" ]]; then
    RUN_ID="${RUN_PREFIX}_$(date +%Y%m%dT%H%M%S)_shared"
    printf '%s\n' "$RUN_ID" > "${pub}.tmp"
    mv -f "${pub}.tmp" "$pub"
    printf '%s\n' "$started" > "${gen}.tmp"
    mv -f "${gen}.tmp" "$gen"
    return 0
  fi
  local i gen_ts candidate
  for i in $(seq 1 600); do
    if [[ -s "$pub" && -s "$gen" ]]; then
      gen_ts="$(tr -d '[:space:]' < "$gen")"
      candidate="$(tr -d '[:space:]' < "$pub")"
      if [[ -n "$candidate" && "$gen_ts" =~ ^[0-9]+$ && "$gen_ts" -ge $((started - 120)) ]]; then
        RUN_ID="$candidate"
        return 0
      fi
    fi
    sleep 0.1
  done
  echo "ERROR: rank $MPI_RANK timed out waiting for shared run_id" >&2
  exit 1
}

resolve_run_id

if [[ "${SHARE_RUN_ID_TEST:-0}" == "1" ]]; then
  echo "run_id=$RUN_ID"
  trap - EXIT
  exit 0
fi

point_role() { echo "$1" | awk '{print $1}'; }
point_seed() { echo "$1" | awk '{print $2}'; }

output_dir_for() {
  local role="$1"
  local seed="$2"
  local mode="dynamic_dpo"
  if [[ "$role" == "C" ]]; then
    mode="dynamic_normalized_dpo"
  fi
  echo "$OUT_ROOT/hsteer_4b_batch24_lr1e6_${mode}_seed_${seed}"
}

pair_dir_for() {
  local seed="$1"
  echo "$OUT_ROOT/pair_seed_${seed}"
}

confirmed_step_for() {
  local seed="$1"
  "$PYTHON" - "$SOFT_DPO" "$OUT_ROOT" "$seed" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from utils.lsc_dpo_checkpoint import confirmed_pair_step
root, seed = sys.argv[2], int(sys.argv[3])
dir_b = f"{root}/hsteer_4b_batch24_lr1e6_dynamic_dpo_seed_{seed}"
dir_c = f"{root}/hsteer_4b_batch24_lr1e6_dynamic_normalized_dpo_seed_{seed}"
print(confirmed_pair_step(dir_b, dir_c))
PY
}

print_command() {
  local gpu="$1"
  local point="$2"
  local role seed out_dir pair_dir
  role="$(point_role "$point")"
  seed="$(point_seed "$point")"
  out_dir="$(output_dir_for "$role" "$seed")"
  pair_dir="$(pair_dir_for "$seed")"
  echo "gpu=$gpu role=$role seed=$seed output=$out_dir pair=$pair_dir run_id=$RUN_ID"
  echo "CMD: $PYTHON $STEER --role $role --seed $seed --run-id $RUN_ID --pair-dir $pair_dir --output-dir $out_dir --output-root $SOFT_DPO --beta0 0.1 --z-target 0.4 --gain 0.1 --tau-start 0.45 --lr 1e-6 --batch-size 24 --max-steps $MAX_STEPS --base-model 4b --logprob-precision fp32 --save-every $SAVE_EVERY --save-adapter-steps 200,300,500 --min-free-disk-gb 8 --checkpoint-keep-last 2 --ipc-timeout-sec $IPC_TIMEOUT_SEC --weight-decay 0.01 --adam-eps 1e-8 --grad-clip-norm 0 ${SKIP_KL_FLAG[*]-} ${MAX_VAL_FLAG[*]-}"
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry-run: no model load and no training"
  "$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/disk_budget.py" --runs 8 --concurrent 8
  echo "output root: $OUT_ROOT"
  echo "static A controls stay in checkpoints/hsteer/4b/dpo_sft_coupling_v2 and are not relaunched"
  idx=0
  for point in "${POINTS[@]}"; do
    print_command "$idx" "$point"
    idx=$((idx + 1))
  done
  trap - EXIT
  exit 0
fi

launch_point() {
  local point="$1"
  local role seed out_dir pair_dir confirmed
  role="$(point_role "$point")"
  seed="$(point_seed "$point")"
  out_dir="$(output_dir_for "$role" "$seed")"
  pair_dir="$(pair_dir_for "$seed")"
  echo "OUTPUT_DIR: $out_dir"
  if [[ -f "$out_dir/train.log" ]] && grep -q "Run status: SUCCESS" "$out_dir/train.log"; then
    echo "skip SUCCESS: $out_dir"
    return 0
  fi
  local -a cmd=(
    "$PYTHON" "$STEER"
    --role "$role"
    --seed "$seed"
    --run-id "$RUN_ID"
    --pair-dir "$pair_dir"
    --output-dir "$out_dir"
    --output-root "$SOFT_DPO"
    --beta0 0.1
    --z-target 0.4
    --gain 0.1
    --tau-start 0.45
    --lr 1e-6
    --batch-size 24
    --max-steps "$MAX_STEPS"
    --base-model 4b
    --logprob-precision fp32
    --save-every "$SAVE_EVERY"
    --save-adapter-steps 200,300,500
    --min-free-disk-gb 8
    --checkpoint-keep-last 2
    --ipc-timeout-sec "$IPC_TIMEOUT_SEC"
    --weight-decay 0.01
    --adam-eps 1e-8
    --grad-clip-norm 0
    --val-every "$VAL_EVERY"
  )
  if [[ "$SMOKE" == "1" ]]; then
    cmd+=(--skip-kl --max-val-pairs 24)
  fi
  confirmed="$(confirmed_step_for "$seed")"
  if [[ "$RESUME" == "1" || "$confirmed" -gt 0 ]]; then
    if [[ "$confirmed" -le 0 ]]; then
      echo "ERROR: resume requested but pair seed $seed has no mutually confirmed checkpoint" >&2
      exit 1
    fi
    cmd+=(--resume --resume-step "$confirmed")
    echo "resume seed=$seed from confirmed step $confirmed"
  elif [[ -f "$out_dir/latest/trainer_state.pt" ]]; then
    echo "ERROR: $out_dir has a checkpoint but the pair is not mutually confirmed. Relaunch with RESUME=1 after both sides share a checkpoint, or remove the incomplete pair directories." >&2
    exit 1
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
echo "visible_gpus=$n_visible points=$n_points run_id=$RUN_ID"

if [[ "$MPI_SIZE" -le 1 && "$n_visible" -ge 1 ]]; then
  echo "mode: local-fork"
  start="$POINT_OFFSET"
  last=$((start + n_visible - 1))
  if [[ "$SMOKE" == "1" && "$n_visible" -gt "$SMOKE_GPUS" ]]; then
    last=$((start + SMOKE_GPUS - 1))
  fi
  if [[ "$last" -ge "$n_points" ]]; then
    last=$((n_points - 1))
  fi
  # Keep B/C pairs together: refuse an odd leftover GPU.
  launched=$((last - start + 1))
  if [[ $((launched % 2)) -ne 0 ]]; then
    echo "ERROR: pair launch needs an even GPU count, got $launched" >&2
    exit 1
  fi
  gpu=0
  for ((idx=start; idx<=last; idx++)); do
    point="${POINTS[$idx]}"
    echo "[GPU $gpu] point $idx: $point"
    (
      trap - EXIT TERM INT
      export CUDA_VISIBLE_DEVICES="$gpu"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      launch_point "$point"
    ) &
    CHILD_PIDS+=("$!")
    gpu=$((gpu + 1))
  done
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
