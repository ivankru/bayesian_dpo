#!/usr/bin/env bash
# Two-GPU smoke that forces controller activation with tau_start=0.5.
# Notebook: kruzhilov/smoke_lsc_dpo_active.sh
# On a zero initial delta the first beta must be 0.1*exp(0.04), and B/C must match.
# Writes to checkpoints/hsteer/4b/lsc_dpo_v1_smoke_active/<attempt_id>/.
set -euo pipefail
export SMOKE=1
export SMOKE_GPUS=2
export SMOKE_ACTIVE=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_dpo_8gpu.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_dpo_8gpu.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
