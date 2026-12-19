# -*- coding: utf-8 -*-
"""Gradient norms and a hypothetical AdamW step that does not write state.

Training math stays in the dtype of the optimizer. Diagnostic dots, norms,
and cosine similarities accumulate in float64, chunk by chunk, without
building a second full copy of every gradient.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

DIAGNOSTIC_REDUCTION = "fp64"
COSINE_MACHINE_EPS = 1e-10
REDUCTION_CHUNK = 1 << 20


def trainable_parameters(model) -> List[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def enable_dropout_free_checkpointing(model) -> List[Tuple[torch.nn.Dropout, float]]:
    """Turn dropout off without leaving train mode.

    Qwen applies gradient checkpointing only while ``module.training`` is true.
    ``eval()`` keeps the full activation graph, and one batch-24 forward then
    fills an 80GB GPU. Returned pairs restore the previous dropout probabilities.
    """
    model.train()
    saved: List[Tuple[torch.nn.Dropout, float]] = []
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            saved.append((module, float(module.p)))
            module.p = 0.0
    config = getattr(model, "config", None)
    if config is not None:
        config.use_cache = False
    return saved


def restore_dropout(saved: Sequence[Tuple[torch.nn.Dropout, float]]) -> None:
    for module, prob in saved:
        module.p = prob


def _flatten(chunks: Iterable[torch.Tensor]) -> torch.Tensor:
    parts = [chunk.reshape(-1).float().cpu() for chunk in chunks]
    if not parts:
        return torch.zeros(0)
    return torch.cat(parts)


def _flat_view(tensor: torch.Tensor) -> torch.Tensor:
    """Read-only flat view. Does not write the input tensor."""
    return tensor.detach().reshape(-1)


def _fp64_sum_squares(flat: torch.Tensor, chunk: int = REDUCTION_CHUNK) -> float:
    total = 0.0
    n = int(flat.numel())
    for start in range(0, n, int(chunk)):
        piece = flat[start : start + int(chunk)].to(dtype=torch.float64)
        total += float(torch.dot(piece, piece).cpu())
    return total


def _fp64_dot(left: torch.Tensor, right: torch.Tensor, chunk: int = REDUCTION_CHUNK) -> float:
    if int(left.numel()) != int(right.numel()):
        raise ValueError(f"dot length mismatch {left.numel()} != {right.numel()}")
    total = 0.0
    n = int(left.numel())
    for start in range(0, n, int(chunk)):
        aa = left[start : start + int(chunk)].to(dtype=torch.float64)
        bb = right[start : start + int(chunk)].to(dtype=torch.float64)
        total += float(torch.dot(aa, bb).cpu())
    return total


def l2_norm(flat: torch.Tensor) -> float:
    if flat.numel() == 0:
        return 0.0
    return math.sqrt(_fp64_sum_squares(_flat_view(flat)))


def _pair_tensors(
    left: Optional[torch.Tensor], right: Optional[torch.Tensor]
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if left is None and right is None:
        return None, None
    if left is None:
        right_flat = _flat_view(right)
        return torch.zeros_like(right_flat), right_flat
    if right is None:
        left_flat = _flat_view(left)
        return left_flat, torch.zeros_like(left_flat)
    left_flat = _flat_view(left)
    right_flat = _flat_view(right)
    if int(left_flat.numel()) != int(right_flat.numel()):
        raise ValueError("gradient tensors have different sizes")
    return left_flat, right_flat


def grad_list_norm(grads: Sequence[Optional[torch.Tensor]]) -> float:
    """L2 norm from per-parameter FP64 squares. Does not build one flat vector."""
    total = 0.0
    seen = False
    for grad in grads:
        if grad is None:
            continue
        seen = True
        total += _fp64_sum_squares(_flat_view(grad))
    if not seen:
        return 0.0
    return math.sqrt(total)


def grad_list_dot(left: Sequence[Optional[torch.Tensor]], right: Sequence[Optional[torch.Tensor]]) -> float:
    if len(left) != len(right):
        raise ValueError("gradient lists have different lengths")
    total = 0.0
    for a, b in zip(left, right):
        aa, bb = _pair_tensors(a, b)
        if aa is None:
            continue
        total += _fp64_dot(aa, bb)
    return total


def cosine_from_sums(dot: float, norm_a_sq: float, norm_b_sq: float) -> Dict[str, object]:
    """Raw FP64 cosine, then a validity flag. Zero norms stay NaN."""
    if norm_a_sq <= 0.0 or norm_b_sq <= 0.0:
        return {
            "cosine": float("nan"),
            "raw_cosine": float("nan"),
            "valid": False,
            "reason": "zero_norm",
            "precision": DIAGNOSTIC_REDUCTION,
        }
    raw = float(dot) / math.sqrt(float(norm_a_sq) * float(norm_b_sq))
    if not math.isfinite(raw):
        return {
            "cosine": float("nan"),
            "raw_cosine": raw,
            "valid": False,
            "reason": "nonfinite",
            "precision": DIAGNOSTIC_REDUCTION,
        }
    if abs(raw) > 1.0 + COSINE_MACHINE_EPS:
        return {
            "cosine": float("nan"),
            "raw_cosine": raw,
            "valid": False,
            "reason": "abs_raw_cosine_gt_1",
            "precision": DIAGNOSTIC_REDUCTION,
        }
    clamped = max(-1.0, min(1.0, raw))
    return {
        "cosine": clamped,
        "raw_cosine": raw,
        "valid": True,
        "reason": "",
        "precision": DIAGNOSTIC_REDUCTION,
    }


def cosine_report(a: torch.Tensor, b: torch.Tensor) -> Dict[str, object]:
    left = _flat_view(a)
    right = _flat_view(b)
    if int(left.numel()) != int(right.numel()):
        raise ValueError("cosine tensors have different sizes")
    return cosine_from_sums(
        _fp64_dot(left, right),
        _fp64_sum_squares(left),
        _fp64_sum_squares(right),
    )


def grad_list_cosine_report(
    left: Sequence[Optional[torch.Tensor]], right: Sequence[Optional[torch.Tensor]]
) -> Dict[str, object]:
    if len(left) != len(right):
        raise ValueError("gradient lists have different lengths")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(left, right):
        aa, bb = _pair_tensors(a, b)
        if aa is None:
            continue
        dot += _fp64_dot(aa, bb)
        na += _fp64_sum_squares(aa)
        nb += _fp64_sum_squares(bb)
    return cosine_from_sums(dot, na, nb)


def grad_list_cosine(left: Sequence[Optional[torch.Tensor]], right: Sequence[Optional[torch.Tensor]]) -> float:
    return float(grad_list_cosine_report(left, right)["cosine"])


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(cosine_report(a, b)["cosine"])


def sign_flip_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    """Active-coordinate sign flips. Double zeros are ignored."""
    left = _flat_view(a)
    right = _flat_view(b)
    if int(left.numel()) != int(right.numel()):
        raise ValueError("sign-flip tensors have different sizes")
    total = int(left.numel())
    if total == 0:
        return {
            "sign_flip_count": float("nan"),
            "sign_flip_fraction": float("nan"),
            "active_coordinates": 0,
            "total_coordinates": 0,
        }
    active_count = 0
    flip_count = 0
    for start in range(0, total, REDUCTION_CHUNK):
        aa = left[start : start + REDUCTION_CHUNK]
        bb = right[start : start + REDUCTION_CHUNK]
        active = (aa != 0) | (bb != 0)
        active_count += int(active.sum().item())
        if int(active.sum().item()) == 0:
            continue
        flipped = torch.sign(aa[active]) != torch.sign(bb[active])
        flip_count += int(flipped.sum().item())
    fraction = float("nan") if active_count == 0 else float(flip_count) / float(active_count)
    return {
        "sign_flip_count": float(flip_count),
        "sign_flip_fraction": fraction,
        "active_coordinates": int(active_count),
        "total_coordinates": int(total),
    }


def sign_flip_fraction(a: torch.Tensor, b: torch.Tensor) -> float:
    """Share of active coordinates whose signs differ.

    A coordinate is active when at least one of the two updates is nonzero.
    Coordinates that are zero in both updates are ignored.
    """
    return float(sign_flip_stats(a, b)["sign_flip_fraction"])


def _step_value(state_step) -> int:
    if state_step is None:
        return 0
    if torch.is_tensor(state_step):
        return int(state_step.item())
    return int(state_step)


def clip_coefficient(flat_grad: torch.Tensor, max_norm: float) -> float:
    """Match ``clip_grad_norm_``: 1 when max_norm <= 0 or the norm is already inside the cap."""
    if max_norm is None or max_norm <= 0:
        return 1.0
    total = l2_norm(flat_grad)
    coef = float(max_norm) / (total + 1e-6)
    return min(1.0, coef)


def scale_grad_list(
    grads: Sequence[Optional[torch.Tensor]], coef: float
) -> List[torch.Tensor]:
    scaled = []
    for grad in grads:
        if grad is None:
            scaled.append(None)
        elif coef == 1.0:
            scaled.append(grad.detach())
        else:
            scaled.append(grad.detach() * coef)
    return scaled


def adamw_hypothetical_update(
    params: Sequence[torch.nn.Parameter],
    grads: Sequence[Optional[torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
    clip_norm: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """One AdamW step as flat tensors, without writing parameters or optimizer state.

    Returns ``(adaptive_update, full_update, clip_coef, preclip_norm)``.
    ``adaptive_update`` omits decoupled weight decay. ``full_update`` includes it.
    Moments are read, advanced in locals, and discarded.
    The update itself stays in float32, matching the optimizer. Callers that
    need norms or cosines reduce those float32 updates in float64.
    """
    group = optimizer.param_groups[0]
    beta1, beta2 = group["betas"]
    eps = float(group["eps"])
    weight_decay = float(group["weight_decay"])
    raw = []
    for param, grad in zip(params, grads):
        if grad is None:
            raw.append(torch.zeros(param.numel(), dtype=torch.float32, device=param.device))
        else:
            raw.append(grad.detach().float().reshape(-1))
    flat = torch.cat(raw) if raw else torch.zeros(0)
    preclip = l2_norm(flat)
    coef = clip_coefficient(flat, clip_norm)
    adaptive_parts = []
    full_parts = []
    offset = 0
    for param, grad in zip(params, grads):
        n = param.numel()
        # AdamW skips a parameter whose grad is None, including weight decay.
        if grad is None:
            adaptive_parts.append(torch.zeros(n, dtype=torch.float32))
            full_parts.append(torch.zeros(n, dtype=torch.float32))
            offset += n
            continue
        g = flat[offset : offset + n] * coef
        offset += n
        g = g.to(device=param.device, dtype=torch.float32).view_as(param)
        state = optimizer.state.get(param, {})
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is None:
            exp_avg = torch.zeros_like(param, dtype=torch.float32)
        else:
            exp_avg = exp_avg.detach().float().clone()
        if exp_avg_sq is None:
            exp_avg_sq = torch.zeros_like(param, dtype=torch.float32)
        else:
            exp_avg_sq = exp_avg_sq.detach().float().clone()
        step = _step_value(state.get("step")) + 1
        moment = exp_avg.mul(beta1).add(g, alpha=1.0 - beta1)
        second = exp_avg_sq.mul(beta2).addcmul(g, g, value=1.0 - beta2)
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        step_size = float(lr) / bc1
        denom = second.sqrt().div(math.sqrt(bc2)).add(eps)
        adaptive = -step_size * moment / denom
        full = adaptive - float(lr) * weight_decay * param.detach().float()
        adaptive_parts.append(adaptive.reshape(-1).cpu())
        full_parts.append(full.reshape(-1).cpu())
    return torch.cat(adaptive_parts), torch.cat(full_parts), coef, preclip


def zeros_like_params(params: Sequence[torch.nn.Parameter]) -> List[torch.Tensor]:
    return [torch.zeros_like(p, dtype=torch.float32) for p in params]


def accumulate_mean(store: List[torch.Tensor], grads: Sequence[Optional[torch.Tensor]], n_seen: int) -> int:
    """Add a batch gradient into a running mean, in fp32, on the parameter device."""
    for slot, grad in zip(store, grads):
        if grad is None:
            continue
        slot.add_(grad.detach().float())
    return n_seen + 1


def finalize_mean(store: List[torch.Tensor], n_seen: int) -> List[torch.Tensor]:
    if n_seen <= 0:
        return store
    inv = 1.0 / float(n_seen)
    for slot in store:
        slot.mul_(inv)
    return store


def combine_grads(grad_dpo, grad_sft, pref_scale: float, sft_scale: float):
    combined = []
    for dpo_g, sft_g in zip(grad_dpo, grad_sft):
        total = None
        if dpo_g is not None and pref_scale != 0.0:
            total = dpo_g.detach().float() * float(pref_scale)
        if sft_g is not None and sft_scale != 0.0:
            term = sft_g.detach().float() * float(sft_scale)
            total = term if total is None else total + term
        combined.append(total)
    return combined


def flat_of(grads) -> torch.Tensor:
    chunks = []
    for grad in grads:
        if grad is None:
            continue
        chunks.append(grad.detach().float().reshape(-1).cpu())
    if not chunks:
        return torch.zeros(0)
    return torch.cat(chunks)


def old_fp32_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Previous diagnostic cosine. Kept only for the precision comparison table."""
    na = torch.linalg.vector_norm(a.float())
    nb = torch.linalg.vector_norm(b.float())
    if float(na) == 0.0 or float(nb) == 0.0:
        return float("nan")
    return float(torch.dot(a.float(), b.float()) / (na * nb))
