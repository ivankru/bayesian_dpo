#!/usr/bin/env bash
# 8-GPU A/B/C/D wave 1: seeds 43 and 44.
# Notebook: kruzhilov/universal_batch_lsc_abcd_wave1.sh
set -euo pipefail
export WAVE=1
export WAVE_GPUS=8
export POINT_OFFSET=0
export RESUME="${RESUME:-0}"
export DETERMINISM_MODE=strict
export TAU_START=0.45
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_abcd_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_abcd_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_8gpu.sh
