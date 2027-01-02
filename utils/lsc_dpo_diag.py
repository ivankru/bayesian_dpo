# -*- coding: utf-8 -*-
"""Stable diagnostic hashes and provenance. Hashing does not touch RNG or autograd."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_digest(tensor: torch.Tensor) -> dict:
    detached = tensor.detach()
    cpu = detached.to(device="cpu").contiguous()
    payload = cpu.numpy().tobytes()
    return {
        "dtype": str(cpu.dtype).replace("torch.", ""),
        "shape": list(cpu.shape),
        "sha256": _sha256_bytes(payload),
    }


def named_tensor_digests(named: Iterable) -> Dict[str, dict]:
    out = {}
    for name, tensor in named:
        if tensor is None:
            out[str(name)] = {"grad": None}
            continue
        out[str(name)] = tensor_digest(tensor)
    return out


def hash_mapping(payload: dict) -> str:
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _sha256_bytes(blob)


def rng_digests() -> dict:
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu = torch.get_rng_state().cpu().numpy().tobytes()
    cuda = None
    if torch.cuda.is_available():
        cuda = torch.cuda.get_rng_state().cpu().numpy().tobytes()
    np_blob = json.dumps(
        {
            "name": np_state[0],
            "keys_sha256": _sha256_bytes(np.asarray(np_state[1]).tobytes()),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    py_blob = json.dumps(py_state, default=str, separators=(",", ":")).encode("utf-8")
    return {
        "python": _sha256_bytes(py_blob),
        "numpy": _sha256_bytes(np_blob),
        "torch_cpu": _sha256_bytes(cpu),
        "torch_cuda": None if cuda is None else _sha256_bytes(cuda),
    }


def lora_digests(model) -> Dict[str, dict]:
    named = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            named.append((name, param))
    return named_tensor_digests(named)


def grad_digests(model) -> dict:
    named = []
    none_names = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            none_names.append(name)
            named.append((name, None))
        else:
            named.append((name, param.grad))
    return {"tensors": named_tensor_digests(named), "grad_none": none_names}


def optimizer_digests(optimizer: torch.optim.Optimizer) -> dict:
    named = []
    steps = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for param_index, param in enumerate(group["params"]):
            state = optimizer.state.get(param, {})
            prefix = f"g{group_index}.p{param_index}"
            if "exp_avg" in state:
                named.append((f"{prefix}.exp_avg", state["exp_avg"]))
            if "exp_avg_sq" in state:
                named.append((f"{prefix}.exp_avg_sq", state["exp_avg_sq"]))
            step = state.get("step")
            if torch.is_tensor(step):
                steps[prefix] = int(step.detach().cpu())
            elif step is not None:
                steps[prefix] = int(step)
    return {"tensors": named_tensor_digests(named), "steps": steps}


def _sequence_digest(values) -> str:
    items = list(values or [])
    if items and torch.is_tensor(items[0]):
        stacked = torch.stack([item.detach().to(device="cpu").contiguous() for item in items])
        return tensor_digest(stacked)["sha256"]
    blob = json.dumps(items, separators=(",", ":"), default=str).encode("utf-8")
    return _sha256_bytes(blob)


def batch_input_digest(batch: dict) -> dict:
    payload = {
        "n": len(batch.get("prompt") or []),
        "prompt_sha256": _sequence_digest(batch.get("prompt")),
        "chosen_sha256": _sequence_digest(batch.get("chosen")),
        "rejected_sha256": _sequence_digest(batch.get("rejected")),
    }
    for key in ("attention_mask", "chosen_mask", "rejected_mask", "input_ids"):
        value = batch.get(key)
        if torch.is_tensor(value):
            payload[key] = tensor_digest(value)
    payload["sha256"] = hash_mapping(payload)
    return payload


def file_sha256(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(repo_root: str = REPO_ROOT) -> dict:
    sha = ""
    dirty = None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True
        )
        dirty = bool(status.strip())
    except Exception:
        sha = ""
        dirty = None
    files = {
        "trainer": file_sha256(os.path.join(repo_root, "utils", "training_lsc_scale.py")),
        "trainer_bc": file_sha256(os.path.join(repo_root, "utils", "training_lsc_dpo.py")),
        "trainer_abcd": file_sha256(os.path.join(repo_root, "utils", "training_lsc_abcd.py")),
        "group_ipc": file_sha256(os.path.join(repo_root, "utils", "lsc_dpo_group_ipc.py")),
        "abcd_loss": file_sha256(os.path.join(repo_root, "utils", "lsc_abcd_loss.py")),
        "abcd_steer": file_sha256(os.path.join(repo_root, "lsc_abcd_steer.py")),
        "loss": file_sha256(os.path.join(repo_root, "utils", "losses", "dpo_sft.py")),
        "models": file_sha256(os.path.join(repo_root, "utils", "models.py")),
        "datasets": file_sha256(os.path.join(repo_root, "utils", "datasets", "helpsteer_hard.py")),
        "replay": file_sha256(os.path.join(repo_root, "utils", "lsc_dpo_replay.py")),
    }
    versions = {"torch": torch.__version__, "cuda": torch.version.cuda}
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = None
    try:
        import peft

        versions["peft"] = peft.__version__
    except Exception:
        versions["peft"] = None
    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "git_commit": sha,
        "git_dirty": dirty,
        "file_sha256": files,
        "versions": versions,
        "gpu": gpu,
    }


def apply_determinism(mode: str, seed: int, protocol: Optional[str] = None) -> dict:
    """legacy keeps historical seed.py defaults. strict fails on unsupported ops."""
    mode = str(mode or "legacy").lower()
    if mode not in ("legacy", "strict"):
        raise ValueError(f"determinism mode must be legacy or strict, got {mode!r}")
    if mode == "strict":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
        )
    from utils.seed import set_seed

    if mode == "legacy":
        set_seed(int(seed), deterministic=False)
        return {
            "determinism_mode": "legacy",
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": False,
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        }
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
    except Exception as exc:
        raise RuntimeError(
            "strict determinism could not enable torch.use_deterministic_algorithms: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return {
        "determinism_mode": "strict",
        "protocol": protocol or "lsc_scale_ad_strict",
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "warn_only": False,
    }


def first_digest_mismatch(left: dict, right: dict) -> Optional[str]:
    keys = sorted(set(left) | set(right))
    for key in keys:
        if left.get(key) != right.get(key):
            return key
    return None
