#!/usr/bin/env bash
# Two-GPU A/A diagnostic, seed 43, 20 steps, scheduler horizon 500, legacy mode.
# Notebook: kruzhilov/smoke_lsc_scale_aa_legacy.sh
set -euo pipefail
export AA=1
export PAIR_KIND=aa
export DETERMINISM_MODE=legacy
export DIAG_LEVEL=heavy
export SKIP_VALIDATION=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_scale_ad_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_scale_ad_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh
