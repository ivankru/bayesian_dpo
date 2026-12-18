# -*- coding: utf-8 -*-
"""Dry-run disk budget for the eight DPO+SFT v2 runs. Does not load a model."""
from __future__ import annotations

import argparse
import os
import shutil


ADAPTER = 132187888
OPTIMIZER = 264666938
TOKENIZER = 15871340
TRAINER_STATE = 64 * 1024


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--concurrent", type=int, default=4)
    parser.add_argument(
        "--root",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling_v2",
    )
    args = parser.parse_args(argv)
    latest = ADAPTER + OPTIMIZER + TRAINER_STATE
    adapters = 3 * (ADAPTER + 4096)
    per_run = latest + adapters + TOKENIZER + 8 * 1024 * 1024
    peak_temp = int(args.concurrent) * latest
    total = int(args.runs) * per_run + peak_temp
    parent = args.root if os.path.isdir(args.root) else os.path.dirname(args.root)
    usage = shutil.disk_usage(parent if os.path.exists(parent) else "/")
    gb = 1024 ** 3
    print(f"runs={args.runs} concurrent_writers={args.concurrent}")
    print(f"latest_bytes={latest}")
    print(f"adapter_snapshots_bytes={adapters}")
    print(f"tokenizer_bytes={TOKENIZER}")
    print(f"per_run_bytes={per_run}")
    print(f"peak_temporary_latest_bytes={peak_temp}")
    print(f"eight_run_budget_bytes={total}")
    print(f"eight_run_budget_gib={total / gb:.2f}")
    print(f"free_gib={usage.free / gb:.2f}")
    print(f"fits={usage.free > total}")


if __name__ == "__main__":
    main()
