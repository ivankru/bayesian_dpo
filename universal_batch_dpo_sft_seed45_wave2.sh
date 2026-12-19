#!/usr/bin/env bash
# Seed 45, wave 2: points 4-7.
set -euo pipefail
export TRAIN_SEED=45
export POINT_OFFSET=4
export CALIBRATION_MODEL_SEED=43
exec bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_multiseed.sh
