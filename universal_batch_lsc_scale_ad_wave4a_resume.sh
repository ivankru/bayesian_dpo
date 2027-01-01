#!/usr/bin/env bash
# Resume 4-GPU A/D wave A from the last mutually confirmed checkpoint.
# Notebook: kruzhilov/universal_batch_lsc_scale_ad_wave4a_resume.sh
set -euo pipefail
export RESUME=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_scale_ad_wave4a.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_scale_ad_wave4a.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_wave4a.sh
