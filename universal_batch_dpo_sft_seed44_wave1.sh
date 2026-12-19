#!/usr/bin/env bash
# Seed 44, wave 1: points 0-3.
set -euo pipefail
export TRAIN_SEED=44
export POINT_OFFSET=0
export CALIBRATION_MODEL_SEED=43
exec bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_multiseed.sh
