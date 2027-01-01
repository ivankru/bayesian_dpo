#!/usr/bin/env bash
# Short A/D smoke, seed 43, synthetic scale != 1 from step 3, scheduler horizon 500.
# Notebook: kruzhilov/smoke_lsc_scale_ad.sh
# Writes to checkpoints/hsteer/4b/lsc_scale_ad_v1/lsc_scale_ad_smoke/<attempt_id>/
set -euo pipefail
export SMOKE=1
export PAIR_KIND=ad
export DETERMINISM_MODE="${DETERMINISM_MODE:-legacy}"
export SYNTHETIC_REPLAY=1
export SKIP_VALIDATION=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_scale_ad_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_scale_ad_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh
