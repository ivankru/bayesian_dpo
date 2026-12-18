# -*- coding: utf-8 -*-
"""Gradient norms and a hypothetical AdamW step that does not write state."""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import torch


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


def l2_norm(flat: torch.Tensor) -> float:
    if flat.numel() == 0:
        return 0.0
    return float(torch.linalg.vector_norm(flat.float()))


def grad_list_norm(grads: Sequence[Optional[torch.Tensor]]) -> float:
    """L2 norm from per-parameter squares. Does not build one flat CPU vector."""
    total = None
    for grad in grads:
        if grad is None:
            continue
        piece = grad.detach().float().pow(2).sum()
        total = piece if total is None else total + piece
    if total is None:
        return 0.0
    return float(torch.sqrt(total).detach().cpu())


def grad_list_dot(left: Sequence[Optional[torch.Tensor]], right: Sequence[Optional[torch.Tensor]]) -> float:
    total = None
    for a, b in zip(left, right):
        if a is None or b is None:
            continue
        piece = (a.detach().float() * b.detach().float()).sum()
        total = piece if total is None else total + piece
    if total is None:
        return 0.0
    return float(total.detach().cpu())


def grad_list_cosine(left: Sequence[Optional[torch.Tensor]], right: Sequence[Optional[torch.Tensor]]) -> float:
    na = grad_list_norm(left)
    nb = grad_list_norm(right)
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return grad_list_dot(left, right) / (na * nb)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = torch.linalg.vector_norm(a.float())
    nb = torch.linalg.vector_norm(b.float())
    if float(na) == 0.0 or float(nb) == 0.0:
        return float("nan")
    return float(torch.dot(a.float(), b.float()) / (na * nb))


def sign_flip_fraction(a: torch.Tensor, b: torch.Tensor) -> float:
    """Share of active coordinates whose signs differ.

    A coordinate is active when at least one of the two updates is nonzero.
    Coordinates that are zero in both updates are ignored.
    """
    if a.numel() == 0:
        return float("nan")
    active = (a != 0) | (b != 0)
    if int(active.sum().item()) == 0:
        return float("nan")
    flipped = torch.sign(a[active]) != torch.sign(b[active])
    return float(flipped.float().mean())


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
