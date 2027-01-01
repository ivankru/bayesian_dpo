#!/usr/bin/env bash
# Dynamic DPO vs Dynamic Normalized DPO. One process per GPU, paired beta IPC.
# Dry-run:
#   DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Two-GPU smoke of seed 43:
#   SMOKE=1 SMOKE_GPUS=2 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Forced-activation smoke:
#   SMOKE=1 SMOKE_ACTIVE=1 SMOKE_GPUS=2 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Full 8-GPU launch:
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
# Two 4-GPU waves:
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4a.sh
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4b.sh
# Resume unfinished pairs from the last mutually confirmed checkpoint:
#   RESUME=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
set -euo pipefail

detect_mpi_rank() {
  for v in \
    OMPI_COMM_WORLD_RANK \
    PMI_RANK PMIX_RANK \
    SLURM_PROCID \
    RANK
  do
    if [[ -n "${!v:-}" ]]; then
      echo "${!v}"
      return 0
    fi
  done
  echo "0"
}

detect_mpi_local_rank() {
  for v in \
    OMPI_COMM_WORLD_LOCAL_RANK \
    SLURM_LOCALID \
    LOCAL_RANK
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
    OMPI_COMM_WORLD_SIZE \
    PMI_SIZE \
    SLURM_NTASKS SLURM_NPROCS \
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
MPI_LOCAL_RANK="$(detect_mpi_local_rank)"
MPI_SIZE="$(detect_mpi_size)"
POINT_OFFSET="${POINT_OFFSET:-0}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
SMOKE_ACTIVE="${SMOKE_ACTIVE:-0}"
SMOKE_GPUS="${SMOKE_GPUS:-2}"
RESUME="${RESUME:-0}"
IPC_TIMEOUT_SEC="${IPC_TIMEOUT_SEC:-7200}"
DIAG_EVERY="${DIAG_EVERY:-50}"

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

REPO_ROOT="${LSC_REPO_ROOT:-${REPO_ROOT:-/home/jovyan/kruzhilov}}"
SOFT_DPO="${SOFT_DPO:-$REPO_ROOT/soft_dpo}"
STEER="$SOFT_DPO/lsc_dpo_steer.py"
LOG_ROOT="${LOG_ROOT:-$REPO_ROOT/logs}"
EXPERIMENT_ID="${EXPERIMENT_ID:-lsc_dpo_v1}"
OUT_ROOT="${OUT_ROOT:-$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1}"
if [[ "${SMOKE:-0}" == "1" ]]; then
  EXPERIMENT_ID="${EXPERIMENT_ID_SMOKE:-lsc_dpo_v1_smoke}"
  if [[ "$SMOKE_ACTIVE" == "1" ]]; then
    EXPERIMENT_ID="${EXPERIMENT_ID_SMOKE_ACTIVE:-lsc_dpo_v1_smoke_active}"
  fi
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
echo "MPI_RANK=$MPI_RANK MPI_LOCAL_RANK=$MPI_LOCAL_RANK MPI_SIZE=$MPI_SIZE POINT_OFFSET=$POINT_OFFSET DRY_RUN=$DRY_RUN SMOKE=$SMOKE SMOKE_ACTIVE=$SMOKE_ACTIVE RESUME=$RESUME"
echo "hostname=$(hostname 2>/dev/null || true)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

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
TAU_START=0.45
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
  DIAG_EVERY=1
  POINTS=(
    "B 43"
    "C 43"
  )
  if [[ "$SMOKE_ACTIVE" == "1" ]]; then
    TAU_START=0.5
    RUN_PREFIX="lsc_smoke_active"
  fi
fi

new_attempt_id() {
  "$PYTHON" - <<'PY'
import uuid, time
print(f"attempt_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:12]}")
PY
}

safe_attempt_token() {
  local raw="$1"
  if [[ "$raw" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "$raw"
    return 0
  fi
  "$PYTHON" -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:16])' "$raw"
}

lm_mpi_job_uuid() {
  local host
  host="${LSC_JOB_HOSTNAME:-}"
  if [[ -z "$host" ]]; then
    host="$(hostname 2>/dev/null || true)"
  fi
  if [[ "$host" =~ lm-mpi-job-([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}) ]]; then
    echo "${BASH_REMATCH[1]}" | tr 'A-F' 'a-f'
    return 0
  fi
  return 1
}

resolve_attempt_id() {
  local token=""
  ATTEMPT_ID_SOURCE=""
  if [[ -n "${ATTEMPT_ID:-}" ]]; then
    ATTEMPT_ID_SOURCE="env"
    return 0
  fi
  if [[ -n "${RUN_ID:-}" && "$MPI_SIZE" -le 1 ]]; then
    ATTEMPT_ID="$RUN_ID"
    ATTEMPT_ID_SOURCE="run_id"
    return 0
  fi
  if [[ "$DRY_RUN" == "1" || "$MPI_SIZE" -le 1 ]]; then
    ATTEMPT_ID="$(new_attempt_id)"
    ATTEMPT_ID_SOURCE="local"
    return 0
  fi
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    token="$(safe_attempt_token "$SLURM_JOB_ID")"
    ATTEMPT_ID="${RUN_PREFIX}_slurm_${token}"
    ATTEMPT_ID_SOURCE="slurm"
    return 0
  fi
  if [[ -n "${PBS_JOBID:-}" ]]; then
    token="$(safe_attempt_token "$PBS_JOBID")"
    ATTEMPT_ID="${RUN_PREFIX}_pbs_${token}"
    ATTEMPT_ID_SOURCE="pbs"
    return 0
  fi
  if [[ -n "${PMIX_NAMESPACE:-}" ]]; then
    token="$(safe_attempt_token "$PMIX_NAMESPACE")"
    ATTEMPT_ID="${RUN_PREFIX}_pmix_${token}"
    ATTEMPT_ID_SOURCE="pmix"
    return 0
  fi
  if [[ -n "${PMI_JOBID:-}" ]]; then
    token="$(safe_attempt_token "$PMI_JOBID")"
    ATTEMPT_ID="${RUN_PREFIX}_pmi_${token}"
    ATTEMPT_ID_SOURCE="pmi"
    return 0
  fi
  if [[ -n "${OMPI_MCA_ess_base_jobid:-}" ]]; then
    token="$(safe_attempt_token "$OMPI_MCA_ess_base_jobid")"
    ATTEMPT_ID="${RUN_PREFIX}_ompi_${token}"
    ATTEMPT_ID_SOURCE="ompi_jobid"
    return 0
  fi
  if [[ -n "${OMPI_MCA_orte_hnp_uri:-}" ]]; then
    token="$(safe_attempt_token "$OMPI_MCA_orte_hnp_uri")"
    ATTEMPT_ID="${RUN_PREFIX}_hnp_${token}"
    ATTEMPT_ID_SOURCE="hnp"
    return 0
  fi
  if token="$(lm_mpi_job_uuid)"; then
    ATTEMPT_ID="${RUN_PREFIX}_lmmijob_${token}"
    ATTEMPT_ID_SOURCE="hostname"
    return 0
  fi
  echo "ERROR: MPI launch needs a shared ATTEMPT_ID, scheduler job id, PMIx namespace, or lm-mpi-job hostname UUID" >&2
  exit 1
}

resolve_attempt_id
if [[ "$SMOKE" == "1" && -z "${OUT_ROOT_SET:-}" && "$OUT_ROOT" == "$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1" ]]; then
  if [[ "$SMOKE_ACTIVE" == "1" ]]; then
    OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1_smoke_active/${ATTEMPT_ID}"
  else
    OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1_smoke/${ATTEMPT_ID}"
  fi
fi
if [[ -n "${OUT_ROOT_OVERRIDE:-}" ]]; then
  OUT_ROOT="$OUT_ROOT_OVERRIDE"
fi

if [[ "${SHARE_RUN_ID_TEST:-0}" == "1" ]]; then
  echo "experiment_id=$EXPERIMENT_ID"
  echo "attempt_id=$ATTEMPT_ID"
  echo "attempt_id_source=$ATTEMPT_ID_SOURCE"
  echo "run_id=$EXPERIMENT_ID"
  trap - EXIT
  exit 0
fi

if [[ $((POINT_OFFSET % 2)) -ne 0 ]]; then
  echo "ERROR: POINT_OFFSET must be even so B/C pairs stay together, got $POINT_OFFSET" >&2
  exit 1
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

run_status() {
  local log_path="$1/train.log"
  if [[ ! -f "$log_path" ]]; then
    echo "missing"
    return 0
  fi
  if grep -q "Run status: SUCCESS" "$log_path"; then
    echo "success"
    return 0
  fi
  if grep -q "Run status: FAIL" "$log_path"; then
    echo "failed"
    return 0
  fi
  echo "incomplete"
}

confirmed_step_for() {
  local seed="$1"
  "$PYTHON" - "$SOFT_DPO" "$OUT_ROOT" "$seed" "$EXPERIMENT_ID" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from utils.lsc_dpo_checkpoint import validated_pair_step
root, seed, experiment_id = sys.argv[2], int(sys.argv[3]), sys.argv[4]
dir_b = f"{root}/hsteer_4b_batch24_lr1e6_dynamic_dpo_seed_{seed}"
dir_c = f"{root}/hsteer_4b_batch24_lr1e6_dynamic_normalized_dpo_seed_{seed}"
print(validated_pair_step(dir_b, dir_c, seed=seed, experiment_id=experiment_id))
PY
}

build_train_cmd() {
  local role="$1"
  local seed="$2"
  local out_dir pair_dir confirmed status_b status_c
  out_dir="$(output_dir_for "$role" "$seed")"
  pair_dir="$(pair_dir_for "$seed")"
  TRAIN_CMD=(
    "$PYTHON" "$STEER"
    --role "$role"
    --seed "$seed"
    --run-id "$EXPERIMENT_ID"
    --experiment-id "$EXPERIMENT_ID"
    --attempt-id "$ATTEMPT_ID"
    --pair-dir "$pair_dir"
    --output-dir "$out_dir"
    --output-root "$SOFT_DPO"
    --beta0 0.1
    --z-target 0.4
    --gain 0.1
    --tau-start "$TAU_START"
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
    --diag-every "$DIAG_EVERY"
  )
  if [[ "$SMOKE" == "1" ]]; then
    TRAIN_CMD+=(--skip-kl --max-val-pairs 24)
  fi
  status_b="$(run_status "$(output_dir_for B "$seed")")"
  status_c="$(run_status "$(output_dir_for C "$seed")")"
  if [[ "$status_b" == "success" && "$status_c" == "success" ]]; then
    TRAIN_ACTION="skip"
    return 0
  fi
  if [[ "$status_b" == "success" || "$status_c" == "success" ]]; then
    echo "ERROR: seed $seed has mixed SUCCESS state B=$status_b C=$status_c" >&2
    exit 1
  fi
  confirmed="$(confirmed_step_for "$seed")"
  if [[ "$RESUME" == "1" || "$confirmed" -gt 0 ]]; then
    if [[ "$confirmed" -le 0 ]]; then
      echo "ERROR: resume requested but pair seed $seed has no intact mutually confirmed checkpoint" >&2
      exit 1
    fi
    TRAIN_CMD+=(--resume --resume-step "$confirmed")
    TRAIN_ACTION="resume"
    return 0
  fi
  if [[ -f "$out_dir/latest/trainer_state.pt" ]]; then
    echo "ERROR: $out_dir has a checkpoint but the pair is not mutually confirmed. Relaunch with RESUME=1 after both sides share a checkpoint, or keep the incomplete pair directories untouched." >&2
    exit 1
  fi
  TRAIN_ACTION="run"
}

print_command() {
  local gpu="$1"
  local point="$2"
  local role seed out_dir pair_dir
  role="$(point_role "$point")"
  seed="$(point_seed "$point")"
  out_dir="$(output_dir_for "$role" "$seed")"
  pair_dir="$(pair_dir_for "$seed")"
  echo "gpu=$gpu role=$role seed=$seed output=$out_dir pair=$pair_dir experiment_id=$EXPERIMENT_ID attempt_id=$ATTEMPT_ID"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "CMD: $PYTHON $STEER --role $role --seed $seed --run-id $EXPERIMENT_ID --experiment-id $EXPERIMENT_ID --attempt-id $ATTEMPT_ID --pair-dir $pair_dir --output-dir $out_dir --output-root $SOFT_DPO --beta0 0.1 --z-target 0.4 --gain 0.1 --tau-start $TAU_START --lr 1e-6 --batch-size 24 --max-steps $MAX_STEPS --base-model 4b --logprob-precision fp32 --save-every $SAVE_EVERY --save-adapter-steps 200,300,500 --min-free-disk-gb 8 --checkpoint-keep-last 2 --ipc-timeout-sec $IPC_TIMEOUT_SEC --weight-decay 0.01 --adam-eps 1e-8 --grad-clip-norm 0 --val-every $VAL_EVERY --diag-every $DIAG_EVERY ${SKIP_KL_FLAG[*]-} ${MAX_VAL_FLAG[*]-}"
    return 0
  fi
  build_train_cmd "$role" "$seed"
  echo "CMD: ${TRAIN_CMD[*]}"
}

visible_gpu_list() {
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n'
    return 0
  fi
  local n=0
  if command -v nvidia-smi >/dev/null 2>&1; then
    n="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
  fi
  local i
  for ((i=0; i<n; i++)); do
    echo "$i"
  done
}

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry-run: no model load and no training"
  "$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/disk_budget.py" --runs 8 --concurrent 8 --root "$OUT_ROOT"
  echo "output root: $OUT_ROOT"
  echo "static A controls stay in checkpoints/hsteer/4b/dpo_sft_coupling_v2 and are not relaunched"
  dry_start="$POINT_OFFSET"
  dry_end=$(( ${#POINTS[@]} - 1 ))
  if [[ -n "${WAVE_GPUS:-}" ]]; then
    dry_end=$((POINT_OFFSET + WAVE_GPUS - 1))
  fi
  if [[ "$dry_end" -ge "${#POINTS[@]}" ]]; then
    dry_end=$(( ${#POINTS[@]} - 1 ))
  fi
  if [[ "$dry_start" -gt "$dry_end" ]]; then
    echo "ERROR: dry-run POINT_OFFSET=$POINT_OFFSET is past the last point" >&2
    exit 1
  fi
  echo "dry-run points ${dry_start}-${dry_end}"
  idx="$dry_start"
  while [[ "$idx" -le "$dry_end" ]]; do
    print_command "$idx" "${POINTS[$idx]}"
    idx=$((idx + 1))
  done
  trap - EXIT
  exit 0
fi

launch_point() {
  local point="$1"
  local role seed out_dir
  role="$(point_role "$point")"
  seed="$(point_seed "$point")"
  out_dir="$(output_dir_for "$role" "$seed")"
  echo "OUTPUT_DIR: $out_dir"
  build_train_cmd "$role" "$seed"
  if [[ "$TRAIN_ACTION" == "skip" ]]; then
    echo "skip SUCCESS pair seed=$seed"
    return 0
  fi
  if [[ "$TRAIN_ACTION" == "resume" ]]; then
    echo "resume seed=$seed"
  fi
  echo "CMD: ${TRAIN_CMD[*]}"
  clear_distributed_env
  exec "${TRAIN_CMD[@]}"
}

n_points="${#POINTS[@]}"
mapfile -t VISIBLE_GPUS < <(visible_gpu_list)
n_visible="${#VISIBLE_GPUS[@]}"
if [[ "$n_visible" -eq 1 && -z "${VISIBLE_GPUS[0]:-}" ]]; then
  n_visible=0
fi
echo "visible_gpus=$n_visible points=$n_points experiment_id=$EXPERIMENT_ID attempt_id=$ATTEMPT_ID"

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
  launched=$((last - start + 1))
  if [[ $((launched % 2)) -ne 0 ]]; then
    echo "ERROR: pair launch needs an even GPU count, got $launched" >&2
    exit 1
  fi
  if [[ "$launched" -lt 2 ]]; then
    echo "ERROR: refusing to launch one B without its paired C GPU" >&2
    exit 1
  fi
  gpu_slot=0
  for ((idx=start; idx<=last; idx++)); do
    point="${POINTS[$idx]}"
    gpu="${VISIBLE_GPUS[$gpu_slot]}"
    echo "[GPU $gpu] point $idx: $point"
    (
      trap - EXIT TERM INT
      export CUDA_VISIBLE_DEVICES="$gpu"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      launch_point "$point"
    ) &
    CHILD_PIDS+=("$!")
    gpu_slot=$((gpu_slot + 1))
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
  if [[ "$SMOKE" == "1" && "$fail" -eq 0 ]]; then
    "$PYTHON" - "$OUT_ROOT" "$SMOKE_ACTIVE" <<'PY'
import csv, math, os, sys
root, active = sys.argv[1], sys.argv[2] == "1"
def rows(role):
    mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
    path = os.path.join(root, f"hsteer_4b_batch24_lr1e6_{mode}_seed_43", "train_steps.csv")
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
b, c = rows("B"), rows("C")
if len(b) != 3 or len(c) != 3:
    raise SystemExit(f"smoke expected 3 steps, got B={len(b)} C={len(c)}")
for rb, rc in zip(b, c):
    if abs(float(rb["beta_t"]) - float(rc["beta_t"])) > 1e-12:
        raise SystemExit("smoke B/C beta_t mismatch")
    if rb["batch_hash"] != rc["batch_hash"]:
        raise SystemExit("smoke B/C batch_hash mismatch")
if active:
    expected = 0.1 * math.exp(0.04)
    if abs(float(b[0]["beta_t"]) - expected) > 1e-9:
        raise SystemExit(f"forced smoke first beta {b[0]['beta_t']} != {expected}")
    if abs(float(b[0]["beta_t"]) - 0.1) <= 1e-12:
        raise SystemExit("forced smoke did not change beta")
    print(f"forced smoke beta_t={b[0]['beta_t']} match=1")
else:
    if any(int(float(row["controller_active"])) != 0 for row in b):
        raise SystemExit("inactive smoke activated the controller")
    print("inactive smoke controller stayed off")
PY
  fi
  if [[ "$last" -lt $((n_points - 1)) ]]; then
    echo "WARNING: launched points ${start}-${last} only. Remaining points need POINT_OFFSET=$((last + 1))."
  fi
  exit "$fail"
fi

echo "mode: one-point-per-process"
if [[ "$SMOKE" != "1" && $((POINT_OFFSET + MPI_SIZE)) -lt "$n_points" ]]; then
  echo "WARNING: this job covers points ${POINT_OFFSET}-$((POINT_OFFSET + MPI_SIZE - 1)) only. Remaining seeds need another 4-GPU wave."
fi
point_idx=$((MPI_RANK + POINT_OFFSET))
if [[ "$point_idx" -ge "$n_points" ]]; then
  echo "rank $MPI_RANK offset $POINT_OFFSET is past the last point. exit 0."
  trap - EXIT
  exit 0
fi
if [[ $((point_idx % 2)) -eq 0 ]]; then
  partner_idx=$((point_idx + 1))
else
  partner_idx=$((point_idx - 1))
fi
if [[ "$partner_idx" -ge "$n_points" || "$partner_idx" -lt 0 ]]; then
  echo "ERROR: rank $MPI_RANK point $point_idx has no paired partner" >&2
  exit 1
fi
if [[ "$n_visible" -eq 1 ]]; then
  echo "keeping CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${VISIBLE_GPUS[0]}}"
elif [[ "$n_visible" -gt 1 ]]; then
  if [[ "$MPI_LOCAL_RANK" -ge "$n_visible" ]]; then
    echo "ERROR: local rank $MPI_LOCAL_RANK has no GPU in the visible list" >&2
    exit 1
  fi
  export CUDA_VISIBLE_DEVICES="${VISIBLE_GPUS[$MPI_LOCAL_RANK]}"
  echo "pin CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES from local rank $MPI_LOCAL_RANK"
fi
set +e
launch_point "${POINTS[$point_idx]}"
rc=$?
set -e
trap - EXIT
exit "$rc"
