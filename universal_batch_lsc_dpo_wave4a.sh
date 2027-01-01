#!/usr/bin/env bash
# 4-GPU wave A: seeds 43 and 44, roles B/C.
# Notebook: kruzhilov/universal_batch_lsc_dpo_wave4a.sh
# Dry-run: DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4a.sh
# GPU map in this job: 0/1 seed 43 B/C, 2/3 seed 44 B/C.
set -euo pipefail
export POINT_OFFSET=0
export WAVE_GPUS=4
export RESUME="${RESUME:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_dpo_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_dpo_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
