# -*- coding: utf-8 -*-
"""Fixed index splits that do not consume the training RNG.

Training order uses ``torch.Generator`` seeded with the run seed.
Calibration and diagnostics use a different seed and are stored on disk.
"""
from __future__ import annotations

import fcntl
import json
import os
import uuid
from typing import List, Sequence

import torch

CALIBRATION_SEED = 12345
VAL_SPLIT_SEED = 7
N_CALIBRATION_BATCHES = 32


def train_permutation(n_train: int, seed: int) -> List[int]:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return torch.randperm(int(n_train), generator=generator).tolist()


def calibration_batches(
    n_train: int,
    *,
    batch_size: int = 24,
    n_batches: int = N_CALIBRATION_BATCHES,
    seed: int = CALIBRATION_SEED,
) -> List[List[int]]:
    need = int(n_batches) * int(batch_size)
    if need > int(n_train):
        raise ValueError(f"Need {need} train rows, dataset has {n_train}")
    perm = train_permutation(n_train, seed)
    rows = perm[:need]
    return [
        rows[i * batch_size : (i + 1) * batch_size] for i in range(int(n_batches))
    ]


def validation_indices(n_val: int, n_subset: int, seed: int = VAL_SPLIT_SEED) -> List[int]:
    if n_subset > n_val:
        raise ValueError(f"val subset {n_subset} exceeds val size {n_val}")
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    perm = torch.randperm(int(n_val), generator=generator).tolist()
    return perm[: int(n_subset)]


def save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_fixed_splits(path: str) -> dict:
    """Read an existing split file. Never creates or rewrites it."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing fixed split file {path}")
    payload = load_json(path)
    required = ("n_train", "n_val", "batch_size", "train_batches", "val_subset", "kl_prompts")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    return payload


def ensure_fixed_splits(
    path: str,
    *,
    n_train: int,
    n_val: int,
    batch_size: int,
    n_calib_batches: int = N_CALIBRATION_BATCHES,
    val_subset: int = 512,
    kl_prompts: int = 128,
) -> dict:
    """Create the shared split file if needed. Recompute if the dataset size changed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lock_path = path + ".lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        payload = None
        if os.path.isfile(path):
            payload = load_json(path)
            if (
                payload.get("n_train") != int(n_train)
                or payload.get("n_val") != int(n_val)
                or payload.get("batch_size") != int(batch_size)
            ):
                payload = None
        if payload is None:
            batches = calibration_batches(
                n_train, batch_size=batch_size, n_batches=n_calib_batches
            )
            val_idx = validation_indices(n_val, val_subset)
            payload = {
                "calibration_seed": CALIBRATION_SEED,
                "val_split_seed": VAL_SPLIT_SEED,
                "n_train": int(n_train),
                "n_val": int(n_val),
                "batch_size": int(batch_size),
                "train_batches": batches,
                "val_subset": val_idx,
                "kl_prompts": val_idx[: int(kl_prompts)],
            }
            save_json(path, payload)
        return payload
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def rows_to_batch(dataset, indices: Sequence[int]) -> dict:
    rows = dataset[list(indices)]
    return {
        "prompt": list(rows["prompt"]),
        "chosen": list(rows["chosen"]),
        "rejected": list(rows["rejected"]),
    }
