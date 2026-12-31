# -*- coding: utf-8 -*-
"""Full checkpoints for the dynamic DPO experiment. Old DPO+SFT saves stay unchanged."""
from __future__ import annotations

import json
import os
import shutil
from typing import Iterable, List, Optional

import torch

from utils.dpo_sft_checkpoint import latest_is_readable, replace_latest, save_adapter_snapshot

REQUIRED_LSC_LATEST = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "trainer_state.pt",
    "optimizer.pt",
)


def lsc_latest_is_readable(directory: str, *, require_shadow: bool = False) -> bool:
    names = list(REQUIRED_LSC_LATEST)
    if require_shadow:
        names.append("shadow_adam.pt")
    for name in names:
        path = os.path.join(directory, name)
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
    try:
        torch.load(os.path.join(directory, "trainer_state.pt"), map_location="cpu", weights_only=False)
        torch.load(os.path.join(directory, "optimizer.pt"), map_location="cpu", weights_only=False)
        if require_shadow:
            torch.load(os.path.join(directory, "shadow_adam.pt"), map_location="cpu", weights_only=False)
    except Exception:
        return False
    return True


def replace_lsc_latest(output_dir: str, write_fn, *, require_shadow: bool = False) -> str:
    latest = os.path.join(output_dir, "latest")
    tmp = os.path.join(output_dir, "latest.tmp")
    prev = os.path.join(output_dir, "latest.prev")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp, exist_ok=True)
    try:
        write_fn(tmp)
        if not lsc_latest_is_readable(tmp, require_shadow=require_shadow):
            raise RuntimeError(f"incomplete LSC checkpoint in {tmp}")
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


def step_ckpt_dir(output_dir: str, step: int) -> str:
    return os.path.join(output_dir, "ckpt", f"step_{int(step):06d}")


def save_step_checkpoint(output_dir: str, step: int, latest_dir: str, keep_last: int = 2) -> str:
    dest = step_ckpt_dir(output_dir, step)
    tmp = dest + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(latest_dir, tmp)
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.replace(tmp, dest)
    prune_step_checkpoints(output_dir, keep_last=keep_last)
    return dest


def list_step_checkpoints(output_dir: str) -> List[int]:
    root = os.path.join(output_dir, "ckpt")
    if not os.path.isdir(root):
        return []
    steps = []
    for name in os.listdir(root):
        if not name.startswith("step_"):
            continue
        try:
            steps.append(int(name.split("_", 1)[1]))
        except ValueError:
            continue
    return sorted(steps)


def prune_step_checkpoints(output_dir: str, keep_last: int = 2) -> None:
    steps = list_step_checkpoints(output_dir)
    extra = steps[: max(0, len(steps) - int(keep_last))]
    for step in extra:
        path = step_ckpt_dir(output_dir, step)
        if os.path.isdir(path):
            shutil.rmtree(path)


def confirmed_pair_step(dir_b: str, dir_c: str) -> int:
    common = set(list_step_checkpoints(dir_b)) & set(list_step_checkpoints(dir_c))
    return max(common) if common else 0


def write_pair_confirmed(pair_dir: str, step: int, run_id: str, seed: int) -> None:
    os.makedirs(pair_dir, exist_ok=True)
    path = os.path.join(pair_dir, "confirmed.json")
    tmp = path + ".tmp"
    payload = {"global_step": int(step), "run_id": str(run_id), "seed": int(seed)}
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def read_pair_confirmed(pair_dir: str) -> Optional[dict]:
    path = os.path.join(pair_dir, "confirmed.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def tokenizer_names() -> Iterable[str]:
    return (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    )


# Re-export the old helper so callers can still check DPO+SFT latest dirs.
__all__ = [
    "REQUIRED_LSC_LATEST",
    "confirmed_pair_step",
    "latest_is_readable",
    "list_step_checkpoints",
    "lsc_latest_is_readable",
    "read_pair_confirmed",
    "replace_latest",
    "replace_lsc_latest",
    "save_adapter_snapshot",
    "save_step_checkpoint",
    "step_ckpt_dir",
    "write_pair_confirmed",
]
