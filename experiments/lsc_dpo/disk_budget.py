# -*- coding: utf-8 -*-
"""Disk budget for the Dynamic DPO pair experiment. Does not load a model."""
from __future__ import annotations

import argparse
import os
import shutil

ADAPTER = 132187888
TOKENIZER = 15871340
OPTIMIZER = 264666938
SHADOW = 264666938
TRAINER_STATE = 128 * 1024


def tree_bytes(path: str) -> int:
    total = 0
    if not os.path.isdir(path):
        return 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--concurrent", type=int, default=8)
    parser.add_argument(
        "--root",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/lsc_dpo_v1",
    )
    args = parser.parse_args(argv)
    latest_c = ADAPTER + OPTIMIZER + TRAINER_STATE
    latest_b = latest_c + SHADOW
    # Four B runs and four C runs.
    n_b = int(args.runs) // 2
    n_c = int(args.runs) - n_b
    adapters = 3 * (ADAPTER + 4096)
    keep_ckpts = 2
    per_b = keep_ckpts * latest_b + adapters + TOKENIZER + 16 * 1024 * 1024
    per_c = keep_ckpts * latest_c + adapters + TOKENIZER + 16 * 1024 * 1024
    peak_temp = (n_b * latest_b + n_c * latest_c)
    new_bytes = n_b * per_b + n_c * per_c + peak_temp
    occupied = tree_bytes(args.root)
    parent = args.root if os.path.isdir(args.root) else os.path.dirname(args.root)
    usage = shutil.disk_usage(parent if os.path.exists(parent) else "/")
    gb = 1024 ** 3
    print(f"runs={args.runs} concurrent_writers={args.concurrent}")
    print(f"latest_b_bytes={latest_b}")
    print(f"latest_c_bytes={latest_c}")
    print(f"per_b_bytes={per_b}")
    print(f"per_c_bytes={per_c}")
    print(f"peak_temporary_latest_bytes={peak_temp}")
    print(f"occupied_bytes={occupied}")
    print(f"occupied_gib={occupied / gb:.2f}")
    print(f"new_run_budget_bytes={new_bytes}")
    print(f"new_run_budget_gib={new_bytes / gb:.2f}")
    print(f"free_gib={usage.free / gb:.2f}")
    print(f"fits={usage.free > new_bytes}")


if __name__ == "__main__":
    main()
