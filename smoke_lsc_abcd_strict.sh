#!/usr/bin/env bash
# Four-GPU synthetic strict A/B/C/D smoke, seed 43, 4 steps, scheduler horizon 500.
# Notebook: kruzhilov/smoke_lsc_abcd_strict.sh
set -euo pipefail
export SMOKE=1
export SMOKE_ONLINE=0
export WAVE=smoke
export WAVE_GPUS=4
export DETERMINISM_MODE=strict
export DIAG_LEVEL=heavy
export SKIP_VALIDATION=1
export BETA_SCHEDULE=0.1,0.1,0.3,0.3
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_abcd_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_abcd_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_8gpu.sh
