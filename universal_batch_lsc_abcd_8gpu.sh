#!/usr/bin/env bash
# Synchronous A/B/C/D dynamic-beta DPO. One process per GPU. Strict only.
# Dry-run:
#   DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_8gpu.sh
# Notebook waves have no required arguments:
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1.sh
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2.sh
# Two independent 4-GPU jobs, one quartet each:
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_seed43.sh
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_seed44.sh
set -euo pipefail

detect_mpi_rank() {
  for v in OMPI_COMM_WORLD_RANK PMI_RANK PMIX_RANK SLURM_PROCID RANK; do
    if [[ -n "${!v:-}" ]]; then
      echo "${!v}"
      return 0
    fi
  done
  echo "0"
}

detect_mpi_local_rank() {
  for v in OMPI_COMM_WORLD_LOCAL_RANK SLURM_LOCALID LOCAL_RANK; do
    if [[ -n "${!v:-}" ]]; then
      echo "${!v}"
      return 0
    fi
  done
  echo "0"
}

detect_mpi_size() {
  for v in OMPI_COMM_WORLD_SIZE PMI_SIZE SLURM_NTASKS SLURM_NPROCS WORLD_SIZE; do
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
SMOKE_ONLINE="${SMOKE_ONLINE:-0}"
RESUME="${RESUME:-0}"
IPC_TIMEOUT_SEC="${IPC_TIMEOUT_SEC:-7200}"
DETERMINISM_MODE="strict"
DIAG_LEVEL="${DIAG_LEVEL:-light}"
SKIP_VALIDATION="${SKIP_VALIDATION:-0}"
WAVE="${WAVE:-all}"
TAU_START="${TAU_START:-0.45}"
BETA_SCHEDULE="${BETA_SCHEDULE:-}"
STUB_TRAIN="${STUB_TRAIN:-0}"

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
STEER="$SOFT_DPO/lsc_abcd_steer.py"
LOG_ROOT="${LOG_ROOT:-$REPO_ROOT/logs}"
PROTOCOL="lsc_abcd_strict_v1"
EXPERIMENT_ID="${EXPERIMENT_ID:-$PROTOCOL}"
OUT_ROOT="${OUT_ROOT:-$SOFT_DPO/checkpoints/hsteer/4b/$PROTOCOL/$EXPERIMENT_ID}"

if [[ "$SMOKE" == "1" ]]; then
  EXPERIMENT_ID="${EXPERIMENT_ID_SMOKE:-lsc_abcd_strict_smoke}"
  SKIP_VALIDATION=1
  DIAG_LEVEL="${DIAG_LEVEL_SMOKE:-heavy}"
  WAVE="smoke"
  BETA_SCHEDULE="${BETA_SCHEDULE:-0.1,0.1,0.3,0.3}"
fi
if [[ "$SMOKE_ONLINE" == "1" ]]; then
  SMOKE=1
  EXPERIMENT_ID="${EXPERIMENT_ID_SMOKE:-lsc_abcd_online_strict_smoke}"
  SKIP_VALIDATION="${SKIP_VALIDATION_ONLINE:-1}"
  DIAG_LEVEL="${DIAG_LEVEL_SMOKE:-heavy}"
  WAVE="smoke"
  TAU_START=0.5
  BETA_SCHEDULE=""
fi

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/env.sh"
fi

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

mkdir -p "$LOG_ROOT"
if [[ "$DRY_RUN" != "1" && "${SHARE_RUN_ID_TEST:-0}" != "1" && "$STUB_TRAIN" != "1" ]]; then
  exec >"$LOG_ROOT/universal_batch_lsc_abcd_8gpu_$$.log" 2>&1
fi
echo "Started: $(date -Is)"
echo "MPI_RANK=$MPI_RANK MPI_LOCAL_RANK=$MPI_LOCAL_RANK MPI_SIZE=$MPI_SIZE POINT_OFFSET=$POINT_OFFSET DRY_RUN=$DRY_RUN SMOKE=$SMOKE SMOKE_ONLINE=$SMOKE_ONLINE RESUME=$RESUME"
echo "protocol=$PROTOCOL determinism_mode=$DETERMINISM_MODE diag_level=$DIAG_LEVEL tau_start=$TAU_START beta_schedule=${BETA_SCHEDULE:-controller}"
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

MAX_STEPS=500
STOP_AFTER=0
SAVE_EVERY=50
VAL_EVERY=100
RUN_PREFIX="lsc_abcd"
if [[ "$SMOKE" == "1" ]]; then
  STOP_AFTER=4
  SAVE_EVERY=1
  VAL_EVERY=4
  RUN_PREFIX="lsc_abcd_smoke"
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
if [[ "$SMOKE" == "1" ]]; then
  if [[ -z "${OUT_ROOT_SET:-}" ]]; then
    OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/${PROTOCOL}_smoke/${EXPERIMENT_ID}/${ATTEMPT_ID}"
  fi
fi
if [[ -n "${OUT_ROOT_OVERRIDE:-}" ]]; then
  OUT_ROOT="$OUT_ROOT_OVERRIDE"
fi

if [[ "${SHARE_RUN_ID_TEST:-0}" == "1" ]]; then
  echo "experiment_id=$EXPERIMENT_ID"
  echo "attempt_id=$ATTEMPT_ID"
  echo "attempt_id_source=$ATTEMPT_ID_SOURCE"
  trap - EXIT
  exit 0
fi

if [[ $((POINT_OFFSET % 4)) -ne 0 ]]; then
  echo "ERROR: POINT_OFFSET must be a multiple of 4 so quartets stay together, got $POINT_OFFSET" >&2
  exit 1
fi

output_dir_for() {
  echo "$OUT_ROOT/seed_${2}/${1}"
}

group_dir_for() {
  echo "$OUT_ROOT/seed_${1}/ipc"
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

identity_ok() {
  local seed="$1"
  local role="$2"
  local out_dir
  out_dir="$(output_dir_for "$role" "$seed")"
  "$PYTHON" - "$out_dir" "$role" "$seed" "$EXPERIMENT_ID" "$PROTOCOL" "$TAU_START" "$MAX_STEPS" <<'PY'
import json, os, sys
path, role, seed, experiment_id, protocol, tau_start, max_steps = sys.argv[1:]
cfg_path = os.path.join(path, "config.json")
if not os.path.isfile(cfg_path):
    raise SystemExit(1)
cfg = json.load(open(cfg_path, encoding="utf-8"))
checks = {
    "protocol": protocol,
    "determinism_mode": "strict",
    "role": role,
    "seed": int(seed),
    "experiment_id": experiment_id,
    "max_steps": int(max_steps),
    "batch_size": 24,
    "beta0": 0.1,
    "sft_weight": 0.0,
    "model": "Qwen/Qwen3-4B-Instruct-2507",
}
for key, expected in checks.items():
    if key not in cfg:
        raise SystemExit(1)
    left = cfg.get(key)
    if isinstance(expected, float) or isinstance(left, float):
        if abs(float(left) - float(expected)) > 1e-12:
            raise SystemExit(1)
    elif str(left) != str(expected) and left != expected:
        raise SystemExit(1)
if abs(float(cfg.get("tau_start", -1)) - float(tau_start)) > 1e-12:
    raise SystemExit(1)
if abs(float(cfg.get("lr", -1)) - 1e-6) > 1e-18:
    raise SystemExit(1)
print("ok")
PY
}

confirmed_step_for() {
  local seed="$1"
  "$PYTHON" - "$SOFT_DPO" "$OUT_ROOT" "$seed" "$EXPERIMENT_ID" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from utils.lsc_dpo_checkpoint import validated_group_step
root, seed, experiment_id = sys.argv[2], int(sys.argv[3]), sys.argv[4]
dirs = {role: f"{root}/seed_{seed}/{role}" for role in ("A", "B", "C", "D")}
print(validated_group_step(dirs, seed=seed, experiment_id=experiment_id))
PY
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

mapfile -t VISIBLE_GPUS < <(visible_gpu_list)
n_visible="${#VISIBLE_GPUS[@]}"
if [[ "$n_visible" -eq 1 && -z "${VISIBLE_GPUS[0]:-}" ]]; then
  n_visible=0
fi
if [[ "$DRY_RUN" == "1" && "$n_visible" -eq 0 ]]; then
  if [[ -n "${WAVE_GPUS:-}" ]]; then
    n_visible="$WAVE_GPUS"
  elif [[ "$WAVE" == "smoke" ]]; then
    n_visible=4
  elif [[ "$WAVE" == "1" || "$WAVE" == "2" ]]; then
    n_visible=8
  else
    n_visible=8
  fi
  VISIBLE_GPUS=()
  for ((i=0; i<n_visible; i++)); do
    VISIBLE_GPUS+=("$i")
  done
fi

PLAN_VISIBLE="$n_visible"
if [[ -n "${WAVE_GPUS:-}" ]]; then
  PLAN_VISIBLE="$WAVE_GPUS"
fi
PLAN_JSON="$("$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/plan_abcd.py" --wave "$WAVE" --offset "$POINT_OFFSET" --wave-gpus "${WAVE_GPUS:-0}" --visible "$PLAN_VISIBLE" --gpus "$(IFS=,; echo "${VISIBLE_GPUS[*]}")")"
mapfile -t POINTS < <("$PYTHON" - "$PLAN_JSON" <<'PY'
import json, sys
payload = json.loads(sys.argv[1])
for item in payload.get("assignment") or []:
    print(f"{item['role']} {item['seed']} {item['gpu']}")
if not payload.get("assignment"):
    for item in payload["points"]:
        print(f"{item['role']} {item['seed']}")
PY
)

point_role() { echo "$1" | awk '{print $1}'; }
point_seed() { echo "$1" | awk '{print $2}'; }
point_gpu() { echo "$1" | awk '{print $3}'; }

build_train_cmd() {
  local role="$1"
  local seed="$2"
  local out_dir group_dir confirmed
  local status_a status_b status_c status_d
  out_dir="$(output_dir_for "$role" "$seed")"
  group_dir="$(group_dir_for "$seed")"
  TRAIN_CMD=(
    "$PYTHON" "$STEER"
    --role "$role"
    --seed "$seed"
    --run-id "$EXPERIMENT_ID"
    --experiment-id "$EXPERIMENT_ID"
    --attempt-id "$ATTEMPT_ID"
    --group-dir "$group_dir"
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
    --determinism-mode strict
    --diag-level "$DIAG_LEVEL"
  )
  if [[ "$STOP_AFTER" -gt 0 ]]; then
    TRAIN_CMD+=(--stop-after-steps "$STOP_AFTER")
  fi
  if [[ "$SKIP_VALIDATION" == "1" ]]; then
    TRAIN_CMD+=(--skip-validation --skip-kl)
  fi
  if [[ -n "$BETA_SCHEDULE" ]]; then
    TRAIN_CMD+=(--beta-schedule "$BETA_SCHEDULE")
  fi
  status_a="$(run_status "$(output_dir_for A "$seed")")"
  status_b="$(run_status "$(output_dir_for B "$seed")")"
  status_c="$(run_status "$(output_dir_for C "$seed")")"
  status_d="$(run_status "$(output_dir_for D "$seed")")"
  if [[ "$status_a" == "success" && "$status_b" == "success" && "$status_c" == "success" && "$status_d" == "success" ]]; then
    if identity_ok "$seed" A >/dev/null && identity_ok "$seed" B >/dev/null && identity_ok "$seed" C >/dev/null && identity_ok "$seed" D >/dev/null; then
      TRAIN_ACTION="skip"
      return 0
    fi
    echo "ERROR: seed $seed has SUCCESS logs but incompatible protocol/config; refusing to skip or overwrite" >&2
    exit 1
  fi
  if [[ "$status_a" == "success" || "$status_b" == "success" || "$status_c" == "success" || "$status_d" == "success" ]]; then
    echo "ERROR: seed $seed has mixed SUCCESS state A=$status_a B=$status_b C=$status_c D=$status_d" >&2
    exit 1
  fi
  confirmed="$(confirmed_step_for "$seed" || echo 0)"
  if [[ "$RESUME" == "1" || "$confirmed" -gt 0 ]]; then
    for check_role in A B C D; do
      check_dir="$(output_dir_for "$check_role" "$seed")"
      if [[ -f "$check_dir/config.json" ]] && ! identity_ok "$seed" "$check_role" >/dev/null; then
        echo "ERROR: seed $seed role $check_role has an incompatible checkpoint; refusing resume" >&2
        exit 1
      fi
    done
    if [[ "$confirmed" -le 0 ]]; then
      echo "ERROR: resume requested but seed $seed has no intact mutually confirmed checkpoint" >&2
      exit 1
    fi
    TRAIN_CMD+=(--resume --resume-step "$confirmed")
    TRAIN_ACTION="resume"
    return 0
  fi
  if [[ -f "$out_dir/latest/trainer_state.pt" ]]; then
    echo "ERROR: $out_dir has a checkpoint but the quartet is not mutually confirmed." >&2
    exit 1
  fi
  TRAIN_ACTION="run"
}

print_command() {
  local point="$1"
  local role seed gpu out_dir group_dir
  role="$(point_role "$point")"
  seed="$(point_seed "$point")"
  gpu="$(point_gpu "$point")"
  out_dir="$(output_dir_for "$role" "$seed")"
  group_dir="$(group_dir_for "$seed")"
  echo "gpu=$gpu role=$role seed=$seed output=$out_dir group=$group_dir experiment_id=$EXPERIMENT_ID attempt_id=$ATTEMPT_ID protocol=$PROTOCOL determinism_mode=$DETERMINISM_MODE beta_source=$([[ -n "$BETA_SCHEDULE" ]] && echo synthetic || echo controller) resume=$RESUME"
  extra=""
  if [[ "$STOP_AFTER" -gt 0 ]]; then
    extra="$extra --stop-after-steps $STOP_AFTER"
  fi
  if [[ "$SKIP_VALIDATION" == "1" ]]; then
    extra="$extra --skip-validation --skip-kl"
  fi
  if [[ -n "$BETA_SCHEDULE" ]]; then
    extra="$extra --beta-schedule $BETA_SCHEDULE"
  fi
  if [[ "$RESUME" == "1" ]]; then
    extra="$extra --resume"
  fi
  echo "CMD: $PYTHON $STEER --role $role --seed $seed --run-id $EXPERIMENT_ID --experiment-id $EXPERIMENT_ID --attempt-id $ATTEMPT_ID --group-dir $group_dir --output-dir $out_dir --output-root $SOFT_DPO --beta0 0.1 --tau-start $TAU_START --lr 1e-6 --batch-size 24 --max-steps $MAX_STEPS --save-every $SAVE_EVERY --val-every $VAL_EVERY --determinism-mode strict --diag-level $DIAG_LEVEL$extra"
}

echo "visible_gpus=$n_visible points=${#POINTS[@]} experiment_id=$EXPERIMENT_ID attempt_id=$ATTEMPT_ID"
echo "plan=$PLAN_JSON"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "dry-run: no model load and no training"
  "$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/disk_budget.py" --runs "${#POINTS[@]}" --concurrent "${#POINTS[@]}" --root "$OUT_ROOT" || true
  echo "output root: $OUT_ROOT"
  echo "old lsc_dpo_v1, lsc_scale_ad_v1, and dpo_sft_coupling_v2 stay untouched"
  idx=0
  while [[ "$idx" -lt "${#POINTS[@]}" ]]; do
    print_command "${POINTS[$idx]}"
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
  if [[ "$STUB_TRAIN" == "1" ]]; then
    mkdir -p "$out_dir"
    echo "STUB role=$role seed=$seed gpu=$(point_gpu "$point")"
    TRAIN_ACTION="run"
    return 0
  fi
  build_train_cmd "$role" "$seed"
  if [[ "$TRAIN_ACTION" == "skip" ]]; then
    echo "skip SUCCESS quartet seed=$seed"
    return 0
  fi
  echo "CMD: ${TRAIN_CMD[*]}"
  clear_distributed_env
  "${TRAIN_CMD[@]}"
}

wait_smoke_quartet() {
  local deadline=$((SECONDS + ${SMOKE_CHECK_TIMEOUT_SEC:-1800}))
  local role st
  while (( SECONDS < deadline )); do
    local pending=0
    for role in A B C D; do
      st="$(run_status "$(output_dir_for "$role" 43)")"
      if [[ "$st" == "failed" ]]; then
        echo "ERROR: smoke role $role failed" >&2
        return 1
      fi
      if [[ "$st" != "success" ]]; then
        pending=1
      fi
    done
    if [[ "$pending" -eq 0 ]]; then
      return 0
    fi
    sleep 2
  done
  echo "ERROR: timeout waiting for A/B/C/D smoke SUCCESS" >&2
  return 1
}

run_smoke_check() {
  local mode="synthetic"
  if [[ "$SMOKE_ONLINE" == "1" ]]; then
    mode="online"
  fi
  wait_smoke_quartet
  "$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/compare_abcd_diag.py" \
    --root "$OUT_ROOT" --seed 43 --expected-steps "$STOP_AFTER" --mode "$mode" --device gpu
}

if [[ "$MPI_SIZE" -le 1 && "$n_visible" -ge 1 ]]; then
  echo "mode: local-fork"
  if [[ "${#POINTS[@]}" -lt 4 ]]; then
    echo "ERROR: launch plan is empty or incomplete" >&2
    exit 1
  fi
  if [[ "$n_visible" -lt "${#POINTS[@]}" ]]; then
    echo "ERROR: need ${#POINTS[@]} GPUs, visible $n_visible" >&2
    exit 1
  fi
  for point in "${POINTS[@]}"; do
    gpu="$(point_gpu "$point")"
    echo "[GPU $gpu] $point"
    (
      trap - EXIT TERM INT
      export CUDA_VISIBLE_DEVICES="$gpu"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      launch_point "$point"
    ) &
    CHILD_PIDS+=("$!")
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
  if [[ "$SMOKE" == "1" && "$fail" -eq 0 && "$STUB_TRAIN" != "1" ]]; then
    set +e
    run_smoke_check
    check_rc=$?
    set -e
    if [[ "$check_rc" -ne 0 ]]; then
      fail=1
    fi
  fi
  trap - EXIT
  exit "$fail"
fi

echo "mode: one-point-per-process"
if [[ "$MPI_RANK" -ge "${#POINTS[@]}" ]]; then
  echo "rank $MPI_RANK is past the last point. exit 0."
  trap - EXIT
  exit 0
fi
point="${POINTS[$MPI_RANK]}"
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
launch_point "$point"
rc=$?
set -e
if [[ "$SMOKE" == "1" && "$rc" -eq 0 && "$STUB_TRAIN" != "1" && "$MPI_RANK" -eq 0 ]]; then
  set +e
  run_smoke_check
  rc=$?
  set -e
fi
trap - EXIT
exit "$rc"
