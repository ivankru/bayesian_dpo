#!/usr/bin/env bash
# Static DPO (A) vs scale-only DPO (D), plus A/A diagnostics.
# One process per GPU. Combat A/D defaults to legacy determinism.
# Dry-run:
#   DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh
# A/A legacy, seed 43, 20 steps, scheduler horizon 500:
#   PAIR_KIND=aa DETERMINISM_MODE=legacy bash /home/jovyan/kruzhilov/smoke_lsc_scale_aa_legacy.sh
# A/A strict:
#   bash /home/jovyan/kruzhilov/smoke_lsc_scale_aa_strict.sh
# Short A/D smoke with a local synthetic scale:
#   bash /home/jovyan/kruzhilov/smoke_lsc_scale_ad.sh
# Full 8-GPU A/D:
#   bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh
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
AA="${AA:-0}"
RESUME="${RESUME:-0}"
IPC_TIMEOUT_SEC="${IPC_TIMEOUT_SEC:-7200}"
PAIR_KIND="${PAIR_KIND:-ad}"
DETERMINISM_MODE="${DETERMINISM_MODE:-legacy}"
DIAG_LEVEL="${DIAG_LEVEL:-light}"
SKIP_VALIDATION="${SKIP_VALIDATION:-0}"
SYNTHETIC_REPLAY="${SYNTHETIC_REPLAY:-0}"

if [[ "$AA" == "1" ]]; then
  PAIR_KIND="aa"
fi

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
STEER="$SOFT_DPO/lsc_scale_ad_steer.py"
LOG_ROOT="${LOG_ROOT:-$REPO_ROOT/logs}"
EXPERIMENT_ID="${EXPERIMENT_ID:-lsc_scale_ad_v1}"
OUT_ROOT="${OUT_ROOT:-$SOFT_DPO/checkpoints/hsteer/4b/lsc_scale_ad_v1/$EXPERIMENT_ID}"
REPLAY_ROOT="${REPLAY_ROOT:-$SOFT_DPO/checkpoints/hsteer/4b/lsc_dpo_v1}"
REPLAY_CSV="${REPLAY_CSV:-}"

if [[ "$SMOKE" == "1" && "$PAIR_KIND" == "ad" ]]; then
  EXPERIMENT_ID="${EXPERIMENT_ID_SMOKE:-lsc_scale_ad_smoke}"
  SYNTHETIC_REPLAY=1
  SKIP_VALIDATION=1
fi
if [[ "$PAIR_KIND" == "aa" ]]; then
  EXPERIMENT_ID="${EXPERIMENT_ID_AA:-lsc_scale_aa_${DETERMINISM_MODE}}"
  DIAG_LEVEL="${DIAG_LEVEL_AA:-heavy}"
  SKIP_VALIDATION="${SKIP_VALIDATION_AA:-1}"
fi

if [[ -f "$REPO_ROOT/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$REPO_ROOT/env.sh"
fi

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ "$DETERMINISM_MODE" == "strict" ]]; then
  export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
fi

mkdir -p "$LOG_ROOT"
if [[ "$DRY_RUN" != "1" && "${SHARE_RUN_ID_TEST:-0}" != "1" ]]; then
  exec >"$LOG_ROOT/universal_batch_lsc_scale_ad_8gpu_$$.log" 2>&1
fi
echo "Started: $(date -Is)"
echo "MPI_RANK=$MPI_RANK MPI_LOCAL_RANK=$MPI_LOCAL_RANK MPI_SIZE=$MPI_SIZE POINT_OFFSET=$POINT_OFFSET DRY_RUN=$DRY_RUN SMOKE=$SMOKE AA=$AA RESUME=$RESUME"
echo "pair_kind=$PAIR_KIND determinism_mode=$DETERMINISM_MODE diag_level=$DIAG_LEVEL synthetic_replay=$SYNTHETIC_REPLAY"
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
  "A A 43"
  "D D 43"
  "A A 44"
  "D D 44"
  "A A 45"
  "D D 45"
  "A A 46"
  "D D 46"
)
MAX_STEPS=500
STOP_AFTER=0
SAVE_EVERY=50
VAL_EVERY=100
RUN_PREFIX="lsc_scale"
if [[ "$PAIR_KIND" == "aa" ]]; then
  POINTS=(
    "A A0 43"
    "A A1 43"
  )
  STOP_AFTER=20
  SAVE_EVERY=20
  VAL_EVERY=20
  RUN_PREFIX="lsc_scale_aa"
fi
if [[ "$SMOKE" == "1" && "$PAIR_KIND" == "ad" ]]; then
  POINTS=(
    "A A 43"
    "D D 43"
  )
  STOP_AFTER=4
  SAVE_EVERY=1
  VAL_EVERY=4
  RUN_PREFIX="lsc_scale_smoke"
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
if [[ "$SMOKE" == "1" || "$PAIR_KIND" == "aa" ]]; then
  if [[ -z "${OUT_ROOT_SET:-}" ]]; then
    OUT_ROOT="$SOFT_DPO/checkpoints/hsteer/4b/lsc_scale_ad_v1/${EXPERIMENT_ID}/${ATTEMPT_ID}"
  fi
fi
if [[ -n "${OUT_ROOT_OVERRIDE:-}" ]]; then
  OUT_ROOT="$OUT_ROOT_OVERRIDE"
fi
# Keep OUT_ROOT as the experiment directory that contains seed_* and pair_seed_*.
if [[ "$OUT_ROOT" != *"/${EXPERIMENT_ID}" && "$SMOKE" != "1" && "$PAIR_KIND" != "aa" ]]; then
  :
fi

if [[ "${SHARE_RUN_ID_TEST:-0}" == "1" ]]; then
  echo "experiment_id=$EXPERIMENT_ID"
  echo "attempt_id=$ATTEMPT_ID"
  echo "attempt_id_source=$ATTEMPT_ID_SOURCE"
  trap - EXIT
  exit 0
fi

if [[ $((POINT_OFFSET % 2)) -ne 0 ]]; then
  echo "ERROR: POINT_OFFSET must be even so pairs stay together, got $POINT_OFFSET" >&2
  exit 1
fi

point_role() { echo "$1" | awk '{print $1}'; }
point_worker() { echo "$1" | awk '{print $2}'; }
point_seed() { echo "$1" | awk '{print $3}'; }

output_dir_for() {
  local worker="$1"
  local seed="$2"
  echo "$OUT_ROOT/seed_${seed}/${worker}"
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

identity_ok() {
  local worker="$1"
  local seed="$2"
  local out_dir
  out_dir="$(output_dir_for "$worker" "$seed")"
  "$PYTHON" - "$out_dir" "$worker" "$seed" "$EXPERIMENT_ID" "$DETERMINISM_MODE" "$PAIR_KIND" "$MAX_STEPS" <<'PY'
import json, os, sys
path, worker, seed, experiment_id, mode, pair_kind, max_steps = sys.argv[1:]
cfg_path = os.path.join(path, "config.json")
if not os.path.isfile(cfg_path):
    raise SystemExit(1)
cfg = json.load(open(cfg_path, encoding="utf-8"))
protocol = "lsc_scale_ad_strict" if mode == "strict" else "lsc_scale_ad_legacy"
if str(cfg.get("protocol") or "") != protocol:
    raise SystemExit(1)
saved_mode = (cfg.get("determinism") or {}).get("determinism_mode") or cfg.get("determinism_mode")
if saved_mode != mode:
    raise SystemExit(1)
role = "A" if worker in ("A0", "A1") else worker
if str(cfg.get("role") or "") != role:
    raise SystemExit(1)
if str(cfg.get("worker_id") or worker) != worker:
    raise SystemExit(1)
if int(cfg.get("seed", -1)) != int(seed):
    raise SystemExit(1)
if str(cfg.get("experiment_id") or cfg.get("run_id") or "") != str(experiment_id):
    raise SystemExit(1)
if int(cfg.get("max_steps", -1)) != int(max_steps):
    raise SystemExit(1)
if str(cfg.get("pair_kind") or "") != str(pair_kind):
    raise SystemExit(1)
print("ok")
PY
}

confirmed_step_for() {
  local seed="$1"
  local left right
  if [[ "$PAIR_KIND" == "aa" ]]; then
    left="A0"
    right="A1"
  else
    left="A"
    right="D"
  fi
  "$PYTHON" - "$SOFT_DPO" "$OUT_ROOT" "$seed" "$EXPERIMENT_ID" "$left" "$right" "$PAIR_KIND" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from utils.lsc_dpo_checkpoint import validated_pair_step
root, seed, experiment_id, left, right, pair_kind = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
dir_l = f"{root}/seed_{seed}/{left}"
dir_r = f"{root}/seed_{seed}/{right}"
print(validated_pair_step(
    dir_l, dir_r, seed=seed, experiment_id=experiment_id,
    role_b="A", role_c=("A" if pair_kind == "aa" else "D"),
    worker_b=left, worker_c=right, require_controller=False,
))
PY
}

replay_flags() {
  REPLAY_FLAGS=()
  if [[ "$SYNTHETIC_REPLAY" == "1" ]]; then
    REPLAY_FLAGS+=(--synthetic-replay --synthetic-first-active 3 --synthetic-beta 0.3)
    echo "replay_source=synthetic_scale"
    return 0
  fi
  if [[ -n "$REPLAY_CSV" ]]; then
    REPLAY_FLAGS+=(--replay-csv "$REPLAY_CSV")
  fi
  REPLAY_FLAGS+=(--replay-root "$REPLAY_ROOT")
  echo "replay_root=$REPLAY_ROOT"
  echo "replay_csv=${REPLAY_CSV:-none}"
  local seed
  for seed in 43 44 45 46; do
    if [[ ! -f "$REPLAY_ROOT/hsteer_4b_batch24_lr1e6_dynamic_dpo_seed_${seed}/train_steps.csv" && -z "$REPLAY_CSV" ]]; then
      echo "ERROR: combat replay is missing for seed $seed under $REPLAY_ROOT" >&2
      return 1
    fi
  done
}

build_train_cmd() {
  local role="$1"
  local worker="$2"
  local seed="$3"
  local out_dir pair_dir confirmed status_l status_r left right
  out_dir="$(output_dir_for "$worker" "$seed")"
  pair_dir="$(pair_dir_for "$seed")"
  TRAIN_CMD=(
    "$PYTHON" "$STEER"
    --role "$role"
    --worker-id "$worker"
    --pair-kind "$PAIR_KIND"
    --seed "$seed"
    --run-id "$EXPERIMENT_ID"
    --experiment-id "$EXPERIMENT_ID"
    --attempt-id "$ATTEMPT_ID"
    --pair-dir "$pair_dir"
    --output-dir "$out_dir"
    --output-root "$SOFT_DPO"
    --beta0 0.1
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
    --determinism-mode "$DETERMINISM_MODE"
    --diag-level "$DIAG_LEVEL"
  )
  if [[ "$STOP_AFTER" -gt 0 ]]; then
    TRAIN_CMD+=(--stop-after-steps "$STOP_AFTER")
  fi
  if [[ "$SKIP_VALIDATION" == "1" ]]; then
    TRAIN_CMD+=(--skip-validation --skip-kl)
  fi
  replay_flags >/dev/null
  TRAIN_CMD+=("${REPLAY_FLAGS[@]}")
  if [[ "$PAIR_KIND" == "aa" ]]; then
    left="A0"
    right="A1"
  else
    left="A"
    right="D"
  fi
  status_l="$(run_status "$(output_dir_for "$left" "$seed")")"
  status_r="$(run_status "$(output_dir_for "$right" "$seed")")"
  if [[ "$status_l" == "success" && "$status_r" == "success" ]]; then
    if identity_ok "$left" "$seed" >/dev/null && identity_ok "$right" "$seed" >/dev/null; then
      TRAIN_ACTION="skip"
      return 0
    fi
    echo "ERROR: seed $seed has SUCCESS logs but incompatible protocol/determinism/config; refusing to skip or overwrite" >&2
    exit 1
  fi
  if [[ "$status_l" == "success" || "$status_r" == "success" ]]; then
    echo "ERROR: seed $seed has mixed SUCCESS state $left=$status_l $right=$status_r" >&2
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
  local role worker seed out_dir pair_dir
  role="$(point_role "$point")"
  worker="$(point_worker "$point")"
  seed="$(point_seed "$point")"
  out_dir="$(output_dir_for "$worker" "$seed")"
  pair_dir="$(pair_dir_for "$seed")"
  echo "gpu=$gpu role=$role worker_id=$worker seed=$seed output=$out_dir pair=$pair_dir experiment_id=$EXPERIMENT_ID attempt_id=$ATTEMPT_ID mode=$DETERMINISM_MODE pair_kind=$PAIR_KIND"
  replay_flags
  extra=""
  if [[ "$SKIP_VALIDATION" == "1" ]]; then
    extra="--skip-validation --skip-kl"
  fi
  echo "CMD: $PYTHON $STEER --role $role --worker-id $worker --pair-kind $PAIR_KIND --seed $seed --run-id $EXPERIMENT_ID --experiment-id $EXPERIMENT_ID --attempt-id $ATTEMPT_ID --pair-dir $pair_dir --output-dir $out_dir --output-root $SOFT_DPO --beta0 0.1 --lr 1e-6 --batch-size 24 --max-steps $MAX_STEPS --stop-after-steps $STOP_AFTER --save-every $SAVE_EVERY --val-every $VAL_EVERY --determinism-mode $DETERMINISM_MODE --diag-level $DIAG_LEVEL $extra ${REPLAY_FLAGS[*]}"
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
  "$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/disk_budget.py" --runs 8 --concurrent 8 --no-shadow --root "$OUT_ROOT"
  echo "output root: $OUT_ROOT"
  echo "historical A_old, B, and C stay in their original trees and are not relaunched"
  echo "do not mix legacy and strict determinism in one experiment_id"
  dry_start="$POINT_OFFSET"
  dry_end=$(( ${#POINTS[@]} - 1 ))
  if [[ -n "${WAVE_GPUS:-}" ]]; then
    dry_end=$((POINT_OFFSET + WAVE_GPUS - 1))
  fi
  # The same WAVE_GPUS bound is applied to the real local-fork and MPI launch.
  if [[ "$dry_end" -ge "${#POINTS[@]}" ]]; then
    dry_end=$(( ${#POINTS[@]} - 1 ))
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
  local role worker seed out_dir
  role="$(point_role "$point")"
  worker="$(point_worker "$point")"
  seed="$(point_seed "$point")"
  out_dir="$(output_dir_for "$worker" "$seed")"
  echo "OUTPUT_DIR: $out_dir"
  build_train_cmd "$role" "$worker" "$seed"
  if [[ "$TRAIN_ACTION" == "skip" ]]; then
    echo "skip SUCCESS pair seed=$seed"
    return 0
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
  if [[ -n "${WAVE_GPUS:-}" ]]; then
    last=$((start + WAVE_GPUS - 1))
  fi
  if [[ "$PAIR_KIND" == "aa" && "$n_visible" -gt 2 ]]; then
    last=$((start + 1))
  fi
  if [[ "$SMOKE" == "1" && "$n_visible" -gt 2 ]]; then
    last=$((start + 1))
  fi
  if [[ "$last" -ge "$n_points" ]]; then
    last=$((n_points - 1))
  fi
  launched=$((last - start + 1))
  if [[ $((launched % 2)) -ne 0 ]]; then
    echo "ERROR: pair launch needs an even GPU count, got $launched" >&2
    exit 1
  fi
  gpu_slot=0
  for ((idx=start; idx<=last; idx++)); do
    gpu="${VISIBLE_GPUS[$gpu_slot]}"
    echo "[GPU $gpu] point $idx: ${POINTS[$idx]}"
    (
      trap - EXIT TERM INT
      export CUDA_VISIBLE_DEVICES="$gpu"
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      launch_point "${POINTS[$idx]}"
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
  if [[ "$PAIR_KIND" == "aa" && "$fail" -eq 0 ]]; then
    "$PYTHON" "$SOFT_DPO/experiments/lsc_dpo/compare_aa_diag.py" \
      --dir-a0 "$(output_dir_for A0 43)" \
      --dir-a1 "$(output_dir_for A1 43)"
  fi
  exit "$fail"
fi

echo "mode: one-point-per-process"
point_idx=$((MPI_RANK + POINT_OFFSET))
if [[ -n "${WAVE_GPUS:-}" && "$MPI_RANK" -ge "$WAVE_GPUS" ]]; then
  echo "rank $MPI_RANK is past WAVE_GPUS=$WAVE_GPUS. exit 0."
  trap - EXIT
  exit 0
fi
if [[ "$point_idx" -ge "$n_points" ]]; then
  echo "rank $MPI_RANK offset $POINT_OFFSET is past the last point. exit 0."
  trap - EXIT
  exit 0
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
