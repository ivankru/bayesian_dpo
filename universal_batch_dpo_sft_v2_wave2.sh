#!/usr/bin/env bash
# Second 4-GPU wave: points 4-7 of universal_batch_dpo_sft_v2.sh.
set -euo pipefail
export POINT_OFFSET=4
exec bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_v2.sh
