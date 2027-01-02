#!/usr/bin/env bash
# 4-GPU A/B/C/D wave 1, seed 44.
# Notebook: kruzhilov/universal_batch_lsc_abcd_wave1_seed44.sh
# Independent pair: launch together with wave1_seed43.sh on a second 4-GPU job.
# GPU map in this job: 0=A, 1=B, 2=C, 3=D, all seed 44.
set -euo pipefail
export WAVE=1
export WAVE_GPUS=4
export POINT_OFFSET=4
export RESUME="${RESUME:-0}"
export DETERMINISM_MODE=strict
export TAU_START=0.45
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_abcd_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_abcd_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_8gpu.sh
