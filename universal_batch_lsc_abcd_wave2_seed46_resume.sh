#!/usr/bin/env bash
# Resume A/B/C/D wave 2 seed 46 from the last mutually confirmed group checkpoint.
# Notebook: kruzhilov/universal_batch_lsc_abcd_wave2_seed46_resume.sh
set -euo pipefail
export RESUME=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/universal_batch_lsc_abcd_wave2_seed46.sh" ]]; then
  exec bash "$SCRIPT_DIR/universal_batch_lsc_abcd_wave2_seed46.sh"
fi
exec bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2_seed46.sh
