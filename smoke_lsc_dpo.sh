#!/usr/bin/env bash
# Two-GPU smoke of Dynamic DPO vs Dynamic Normalized DPO, seed 43, 3 steps.
# Notebook: kruzhilov/smoke_lsc_dpo.sh
# Dry-run: DRY_RUN=1 bash /home/jovyan/kruzhilov/smoke_lsc_dpo.sh
# Writes to checkpoints/hsteer/4b/lsc_dpo_v1_smoke/ and does not touch lsc_dpo_v1.
set -euo pipefail
export SMOKE=1
export SMOKE_GPUS=2
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
