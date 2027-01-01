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
LOGS = 16 * 1024 * 1024
MIN_FREE_GB = 8.0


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


def target_filesystem(path: str) -> str:
    current = os.path.abspath(path)
    while current and not os.path.exists(current):
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return current or "/"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--concurrent", type=int, default=8)
    parser.add_argument(
        "--root",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/lsc_dpo_v1",
    )
    parser.add_argument("--min-free-disk-gb", type=float, default=MIN_FREE_GB)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--snapshots", type=int, default=3)
    parser.add_argument(
        "--no-shadow",
        action="store_true",
        help="A/D and A/A checkpoints do not store shadow AdamW state.",
    )
    args = parser.parse_args(argv)

    latest_c = ADAPTER + OPTIMIZER + TRAINER_STATE
    latest_b = latest_c if args.no_shadow else latest_c + SHADOW
    n_b = int(args.runs) // 2
    n_c = int(args.runs) - n_b
    adapters = int(args.snapshots) * (ADAPTER + 4096)
    keep = int(args.keep_last)

    def steady(latest: int) -> int:
        # live latest + retained step checkpoints + snapshots + tokenizer + logs
        return latest + keep * latest + adapters + TOKENIZER + LOGS

    def rotation_temp(latest: int) -> int:
        # latest.tmp + latest.prev during replace, plus ckpt tmp copy
        return latest + latest + latest

    steady_b = steady(latest_b)
    steady_c = steady(latest_c)
    temp_b = rotation_temp(latest_b)
    temp_c = rotation_temp(latest_c)
    occupied_peak = n_b * (steady_b + temp_b) + n_c * (steady_c + temp_c)
    next_write = int(args.concurrent) * (latest_b + latest_b) + ADAPTER
    require_need = max(int(float(args.min_free_disk_gb) * (1024 ** 3)), next_write)
    occupied = tree_bytes(args.root)
    fs_path = target_filesystem(args.root)
    usage = shutil.disk_usage(fs_path)
    inode_stats = os.statvfs(fs_path)
    gb = 1024 ** 3
    need_free = occupied_peak + require_need
    print(f"runs={args.runs} concurrent_writers={args.concurrent}")
    print(f"target_filesystem={fs_path}")
    print(f"latest_b_bytes={latest_b}")
    print(f"latest_c_bytes={latest_c}")
    print(f"steady_b_bytes={steady_b}")
    print(f"steady_c_bytes={steady_c}")
    print(f"rotation_temp_b_bytes={temp_b}")
    print(f"rotation_temp_c_bytes={temp_c}")
    print(f"peak_occupied_bytes={occupied_peak}")
    print(f"peak_occupied_gib={occupied_peak / gb:.2f}")
    print(f"require_free_space_bytes={require_need}")
    print(f"require_free_space_gib={require_need / gb:.2f}")
    print(f"occupied_bytes={occupied}")
    print(f"occupied_gib={occupied / gb:.2f}")
    print(f"new_run_budget_bytes={need_free}")
    print(f"new_run_budget_gib={need_free / gb:.2f}")
    print(f"free_gib={usage.free / gb:.2f}")
    print(f"free_inodes={int(inode_stats.f_favail)}")
    print(f"fits={usage.free > need_free and int(inode_stats.f_favail) >= 128}")


if __name__ == "__main__":
    main()
