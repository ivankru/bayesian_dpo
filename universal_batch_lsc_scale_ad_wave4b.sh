#!/usr/bin/env bash
# 4-GPU A/D wave B: seeds 45 and 46.
# Notebook: kruzhilov/universal_batch_lsc_scale_ad_wave4b.sh
set -euo pipefail
export POINT_OFFSET=4
export WAVE_GPUS=4
export RESUME="${RESUME:-0}"
export PAIR_KIND=ad
export DETERMINISM_MODE="${DETERMINISM_MODE:-legacy}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_scale_ad_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_scale_ad_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh
