# -*- coding: utf-8 -*-
"""Disk checks and atomic latest/ replacement for DPO+SFT runs."""
from __future__ import annotations

import json
import os
import shutil
from typing import Iterable, List, Optional


REQUIRED_LATEST = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "trainer_state.pt",
)


def disk_snapshot(path: str) -> dict:
    usage = shutil.disk_usage(path if os.path.exists(path) else os.path.dirname(path) or ".")
    run_bytes = 0
    if os.path.isdir(path):
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    run_bytes += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    latest = os.path.join(path, "latest")
    latest_bytes = 0
    if os.path.isdir(latest):
        for root, _dirs, files in os.walk(latest):
            for name in files:
                try:
                    latest_bytes += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    return {
        "free_bytes": int(usage.free),
        "used_bytes": int(usage.used),
        "total_bytes": int(usage.total),
        "run_bytes": int(run_bytes),
        "latest_bytes": int(latest_bytes),
    }


def format_disk(snapshot: dict, next_write_bytes: int) -> str:
    gb = 1024 ** 3
    return (
        f"disk free={snapshot['free_bytes'] / gb:.2f}GiB "
        f"used={snapshot['used_bytes'] / gb:.2f}GiB "
        f"run={snapshot['run_bytes'] / gb:.3f}GiB "
        f"latest={snapshot['latest_bytes'] / gb:.3f}GiB "
        f"next_write_estimate={next_write_bytes / gb:.3f}GiB"
    )


def estimate_next_write_bytes(latest_bytes: int, adapter_bytes: int, concurrent_writers: int = 4) -> int:
    """Temporary latest plus the live latest, times concurrent writers, plus one adapter."""
    live = max(int(latest_bytes), int(adapter_bytes) + 280 * 1024 * 1024)
    return int(concurrent_writers) * (live + live) + int(adapter_bytes)


def require_free_space(path: str, min_free_gb: float, next_write_bytes: int) -> dict:
    snapshot = disk_snapshot(path)
    need = max(float(min_free_gb) * (1024 ** 3), float(next_write_bytes))
    if snapshot["free_bytes"] < need:
        raise OSError(
            f"not enough free disk for the next checkpoint: "
            f"free={snapshot['free_bytes']} need={int(need)}"
        )
    return snapshot


def latest_is_readable(directory: str) -> bool:
    for name in REQUIRED_LATEST:
        path = os.path.join(directory, name)
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
    try:
        import torch

        torch.load(os.path.join(directory, "trainer_state.pt"), map_location="cpu", weights_only=False)
        torch.load(os.path.join(directory, "optimizer.pt"), map_location="cpu", weights_only=False)
    except Exception:
        return False
    return True


def replace_latest(output_dir: str, write_fn) -> str:
    """Write a new latest checkpoint without destroying the previous one on failure.

    ``write_fn(tmp_dir)`` must create the checkpoint files. The previous latest
    is removed only after the new directory is readable.
    """
    latest = os.path.join(output_dir, "latest")
    tmp = os.path.join(output_dir, "latest.tmp")
    prev = os.path.join(output_dir, "latest.prev")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp, exist_ok=True)
    try:
        write_fn(tmp)
        if not latest_is_readable(tmp):
            raise RuntimeError(f"incomplete checkpoint in {tmp}")
        if os.path.isdir(prev):
            shutil.rmtree(prev)
        if os.path.isdir(latest):
            os.replace(latest, prev)
        os.replace(tmp, latest)
        if os.path.isdir(prev):
            shutil.rmtree(prev)
    except Exception:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        if not os.path.isdir(latest) and os.path.isdir(prev):
            os.replace(prev, latest)
        raise
    return latest


def save_adapter_snapshot(policy, output_dir: str, step: int, metadata: dict) -> str:
    dest = os.path.join(output_dir, "adapters", f"step_{int(step):06d}")
    tmp = dest + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp, exist_ok=True)
    policy.save_pretrained(tmp)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        stale = os.path.join(tmp, name)
        if os.path.isfile(stale):
            os.remove(stale)
    with open(os.path.join(tmp, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.replace(tmp, dest)
    return dest


def parse_step_list(text: str) -> List[int]:
    if text is None or str(text).strip() == "":
        return []
    steps = []
    for piece in str(text).split(","):
        piece = piece.strip()
        if not piece:
            continue
        steps.append(int(piece))
    return steps
