# -*- coding: utf-8 -*-
"""Full checkpoints for the dynamic DPO experiment. Old DPO+SFT saves stay unchanged."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from typing import Iterable, List, Optional

import torch

from utils.dpo_sft_checkpoint import latest_is_readable, replace_latest, save_adapter_snapshot

REQUIRED_LSC_LATEST = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "trainer_state.pt",
    "optimizer.pt",
)


def _unique_tmp(path: str) -> str:
    return f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def _load_adapter(directory: str) -> None:
    path = os.path.join(directory, "adapter_model.safetensors")
    try:
        from safetensors.torch import load_file

        tensors = load_file(path)
        if not tensors:
            raise RuntimeError(f"empty adapter in {directory}")
        return
    except Exception:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob is None:
            raise RuntimeError(f"unreadable adapter in {directory}")


def lsc_latest_is_readable(directory: str, *, require_shadow: bool = False) -> bool:
    names = list(REQUIRED_LSC_LATEST)
    if require_shadow:
        names.append("shadow_adam.pt")
    for name in names:
        path = os.path.join(directory, name)
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
    try:
        _load_adapter(directory)
        torch.load(os.path.join(directory, "trainer_state.pt"), map_location="cpu", weights_only=False)
        torch.load(os.path.join(directory, "optimizer.pt"), map_location="cpu", weights_only=False)
        if require_shadow:
            torch.load(os.path.join(directory, "shadow_adam.pt"), map_location="cpu", weights_only=False)
    except Exception:
        return False
    return True


def validate_lsc_checkpoint(
    directory: str,
    *,
    role: str,
    seed: int,
    experiment_id: str,
    expected_step: Optional[int] = None,
    train_order_sha256: Optional[str] = None,
    require_shadow: Optional[bool] = None,
    require_controller: Optional[bool] = None,
    replay_sha256: Optional[str] = None,
    worker_id: Optional[str] = None,
) -> dict:
    """Read one checkpoint and check identity, optimizer, scheduler, and controller."""
    role = str(role).upper()
    need_shadow = bool(role == "B" if require_shadow is None else require_shadow)
    need_controller = bool(role in ("B", "C") if require_controller is None else require_controller)
    if not lsc_latest_is_readable(directory, require_shadow=need_shadow):
        raise RuntimeError(f"unreadable LSC checkpoint in {directory}")
    blob = torch.load(os.path.join(directory, "trainer_state.pt"), map_location="cpu", weights_only=False)
    optimizer = torch.load(os.path.join(directory, "optimizer.pt"), map_location="cpu", weights_only=False)
    if str(blob.get("role", "")).upper() != role:
        raise RuntimeError(f"{directory} role {blob.get('role')!r} != {role}")
    if worker_id is not None and str(blob.get("worker_id") or blob.get("role") or "") != str(worker_id):
        raise RuntimeError(f"{directory} worker_id {blob.get('worker_id')!r} != {worker_id}")
    if int(blob.get("seed", -1)) != int(seed):
        raise RuntimeError(f"{directory} seed {blob.get('seed')!r} != {seed}")
    stored_experiment = str(blob.get("experiment_id") or blob.get("run_id") or "")
    if stored_experiment != str(experiment_id):
        raise RuntimeError(
            f"{directory} experiment_id {stored_experiment!r} != {experiment_id!r}"
        )
    step = int(blob.get("global_step", -1))
    if expected_step is not None and step != int(expected_step):
        raise RuntimeError(f"{directory} global_step {step} != {expected_step}")
    if train_order_sha256 is not None and blob.get("train_order_sha256") != train_order_sha256:
        raise RuntimeError(f"{directory} train_order hash mismatch")
    if replay_sha256 is not None and blob.get("replay_sha256") != replay_sha256:
        raise RuntimeError(f"{directory} replay hash mismatch")
    if "scheduler" not in blob:
        raise RuntimeError(f"{directory} is missing scheduler state")
    if need_controller and "controller" not in blob:
        raise RuntimeError(f"{directory} is missing scheduler or controller state")
    if not isinstance(optimizer, dict) or "state" not in optimizer:
        raise RuntimeError(f"{directory} optimizer state is incomplete")
    if need_shadow:
        shadow = torch.load(
            os.path.join(directory, "shadow_adam.pt"), map_location="cpu", weights_only=False
        )
        if "exp_avg" not in shadow or "exp_avg_sq" not in shadow:
            raise RuntimeError(f"{directory} shadow AdamW state is incomplete")
        blob["shadow"] = shadow
    if need_controller:
        controller = blob["controller"]
        for key in ("beta0", "beta_prev", "z_target", "gain", "tau_start", "active"):
            if key not in controller:
                raise RuntimeError(f"{directory} controller is missing {key}")
    blob["optimizer"] = optimizer
    blob["directory"] = directory
    return blob


def replace_lsc_latest(output_dir: str, write_fn, *, require_shadow: bool = False) -> str:
    latest = os.path.join(output_dir, "latest")
    tmp = _unique_tmp(os.path.join(output_dir, "latest"))
    prev = os.path.join(output_dir, "latest.prev")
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


def _snapshot_latest(latest_dir: str, dest_dir: str) -> None:
    """Keep an immutable step snapshot. Hardlinks avoid a second inode/block copy."""
    os.makedirs(dest_dir, exist_ok=True)
    for name in os.listdir(latest_dir):
        src = os.path.join(latest_dir, name)
        dst = os.path.join(dest_dir, name)
        if os.path.isdir(src) and not os.path.islink(src):
            shutil.copytree(src, dst)
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def free_inode_count(path: str) -> int:
    probe = os.path.abspath(path)
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    stats = os.statvfs(probe or ".")
    return int(stats.f_favail)


def require_free_inodes(path: str, minimum: int = 128) -> int:
    free = free_inode_count(path)
    if free < int(minimum):
        raise OSError(f"not enough free inodes for the next checkpoint: free={free} need={int(minimum)}")
    return free


def save_step_checkpoint(output_dir: str, step: int, latest_dir: str, keep_last: int = 2) -> str:
    dest = step_ckpt_dir(output_dir, step)
    tmp = _unique_tmp(dest)
    try:
        _snapshot_latest(latest_dir, tmp)
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        os.replace(tmp, dest)
    except Exception:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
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


def validated_pair_step(
    dir_b: str,
    dir_c: str,
    *,
    seed: int,
    experiment_id: str,
    train_order_sha256: Optional[str] = None,
    role_b: str = "B",
    role_c: str = "C",
    worker_b: Optional[str] = None,
    worker_c: Optional[str] = None,
    replay_sha256: Optional[str] = None,
    require_controller: Optional[bool] = None,
) -> int:
    """Highest step whose pair checkpoints both validate. Names alone are not enough."""
    common = sorted(set(list_step_checkpoints(dir_b)) & set(list_step_checkpoints(dir_c)), reverse=True)
    errors = []
    for step in common:
        try:
            blob_b = validate_lsc_checkpoint(
                step_ckpt_dir(dir_b, step),
                role=role_b,
                seed=seed,
                experiment_id=experiment_id,
                expected_step=step,
                train_order_sha256=train_order_sha256,
                replay_sha256=replay_sha256,
                worker_id=worker_b,
                require_controller=require_controller,
            )
            blob_c = validate_lsc_checkpoint(
                step_ckpt_dir(dir_c, step),
                role=role_c,
                seed=seed,
                experiment_id=experiment_id,
                expected_step=step,
                train_order_sha256=train_order_sha256,
                replay_sha256=replay_sha256,
                worker_id=worker_c,
                require_controller=require_controller,
            )
            if blob_b.get("train_order_sha256") != blob_c.get("train_order_sha256"):
                raise RuntimeError(f"pair step {step} train_order hashes differ")
            if require_controller is False or (
                require_controller is None and str(role_b).upper() not in ("B", "C")
            ):
                if blob_b.get("replay_sha256") != blob_c.get("replay_sha256"):
                    raise RuntimeError(f"pair step {step} replay hashes differ")
            else:
                ctrl_b = blob_b["controller"]
                ctrl_c = blob_c["controller"]
                if abs(float(ctrl_b["beta_prev"]) - float(ctrl_c["beta_prev"])) > 1e-12:
                    raise RuntimeError(f"pair step {step} controller beta differs")
            for blob in (blob_b, blob_c):
                for key in ("torch_rng", "py_rng", "np_rng"):
                    if key not in blob:
                        raise RuntimeError(f"pair step {step} is missing {key}")
            if str(role_b).upper() == str(role_c).upper():
                left = blob_b["torch_rng"]
                right = blob_c["torch_rng"]
                if hasattr(left, "equal") and not left.equal(right):
                    raise RuntimeError(f"pair step {step} torch_rng differs")
            return int(step)
        except Exception as exc:
            errors.append(f"step {step}: {exc}")
            continue
    if common and errors:
        raise RuntimeError(
            "no intact mutually confirmed pair checkpoint: " + "; ".join(errors)
        )
    return 0


def validated_group_step(
    role_dirs: dict,
    *,
    seed: int,
    experiment_id: str,
    train_order_sha256: Optional[str] = None,
    require_controller_role: str = "B",
) -> int:
    """Highest step whose A/B/C/D checkpoints all validate."""
    roles = ("A", "B", "C", "D")
    missing = [role for role in roles if role not in role_dirs]
    if missing:
        raise RuntimeError(f"group checkpoint is missing roles {missing}")
    common = None
    for role in roles:
        steps = set(list_step_checkpoints(role_dirs[role]))
        common = steps if common is None else (common & steps)
    common = sorted(common or [], reverse=True)
    errors = []
    for step in common:
        try:
            blobs = {}
            for role in roles:
                blobs[role] = validate_lsc_checkpoint(
                    step_ckpt_dir(role_dirs[role], step),
                    role=role,
                    seed=seed,
                    experiment_id=experiment_id,
                    expected_step=step,
                    train_order_sha256=train_order_sha256,
                    worker_id=role,
                    require_shadow=(role == "B"),
                    require_controller=(role == require_controller_role),
                )
            orders = {blobs[role].get("train_order_sha256") for role in roles}
            if len(orders) != 1:
                raise RuntimeError(f"group step {step} train_order hashes differ")
            rngs = [blobs[role].get("torch_rng") for role in roles]
            first = rngs[0]
            for other in rngs[1:]:
                if hasattr(first, "equal") and not first.equal(other):
                    raise RuntimeError(f"group step {step} torch_rng differs")
            for blob in blobs.values():
                for key in ("torch_rng", "py_rng", "np_rng"):
                    if key not in blob:
                        raise RuntimeError(f"group step {step} is missing {key}")
            return int(step)
        except Exception as exc:
            errors.append(f"step {step}: {exc}")
            continue
    if common and errors:
        raise RuntimeError(
            "no intact mutually confirmed group checkpoint: " + "; ".join(errors)
        )
    return 0


def write_pair_confirmed(
    pair_dir: str,
    step: int,
    experiment_id: str,
    seed: int,
    *,
    attempt_id: Optional[str] = None,
    writer: str = "B",
    protocol: Optional[str] = None,
    roles: Optional[Iterable[str]] = None,
) -> None:
    os.makedirs(pair_dir, exist_ok=True)
    path = os.path.join(pair_dir, "confirmed.json")
    prev = os.path.join(pair_dir, "confirmed.prev.json")
    if os.path.isfile(path):
        shutil.copy2(path, prev)
    tmp = _unique_tmp(path)
    payload = {
        "global_step": int(step),
        "experiment_id": str(experiment_id),
        "run_id": str(experiment_id),
        "seed": int(seed),
        "attempt_id": None if attempt_id is None else str(attempt_id),
        "writer": str(writer),
    }
    if protocol:
        payload["protocol"] = str(protocol)
    if roles:
        payload["roles"] = [str(item) for item in roles]
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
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
    "free_inode_count",
    "replace_latest",
    "replace_lsc_latest",
    "require_free_inodes",
    "save_adapter_snapshot",
    "save_step_checkpoint",
    "step_ckpt_dir",
    "validate_lsc_checkpoint",
    "validated_pair_step",
    "write_pair_confirmed",
]
