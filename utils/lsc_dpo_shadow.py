# -*- coding: utf-8 -*-
"""Shadow AdamW moments for the normalized gradient. Does not write parameters."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from utils.dpo_sft_grads import (
    DIAGNOSTIC_REDUCTION,
    REDUCTION_CHUNK,
    _flat_view,
    _fp64_dot,
    _fp64_sum_squares,
    _step_value,
    cosine_from_sums,
)

# torch.quantile refuses tensors with more than 2^24 elements. LoRA on
# Qwen3-4B has 33,030,144 trainable values, so the shadow report must not
# call torch.quantile on the concatenated second-moment vector.
TORCH_QUANTILE_MAX = 1 << 24


def _step_int(state_step) -> int:
    return _step_value(state_step)


class ShadowAdamW:
    """AdamW moments for ``g_N = scale * g_B``. Parameters stay untouched.

    Each parameter has its own step counter, matching ``torch.optim.AdamW``
    when ``grad is None``.
    """

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        *,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.params = list(params)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.steps = [0 for _ in self.params]
        self.exp_avg = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.exp_avg_sq = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]

    @property
    def step(self) -> int:
        return max(self.steps) if self.steps else 0

    def state_dict(self) -> dict:
        return {
            "steps": [int(step) for step in self.steps],
            "step": int(self.step),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "exp_avg": [t.detach().cpu() for t in self.exp_avg],
            "exp_avg_sq": [t.detach().cpu() for t in self.exp_avg_sq],
        }

    def load_state_dict(self, payload: dict) -> None:
        self.beta1 = float(payload["beta1"])
        self.beta2 = float(payload["beta2"])
        self.eps = float(payload["eps"])
        saved_avg = payload["exp_avg"]
        saved_sq = payload["exp_avg_sq"]
        if len(saved_avg) != len(self.params) or len(saved_sq) != len(self.params):
            raise RuntimeError("shadow AdamW state does not match the parameter list")
        if "steps" in payload:
            saved_steps = [int(step) for step in payload["steps"]]
            if len(saved_steps) != len(self.params):
                raise RuntimeError("shadow AdamW step counters do not match the parameter list")
            self.steps = saved_steps
        else:
            shared = int(payload.get("step", 0))
            self.steps = [shared for _ in self.params]
        self.exp_avg = [
            tensor.to(device=param.device, dtype=torch.float32)
            for tensor, param in zip(saved_avg, self.params)
        ]
        self.exp_avg_sq = [
            tensor.to(device=param.device, dtype=torch.float32)
            for tensor, param in zip(saved_sq, self.params)
        ]

    def update_moments(
        self,
        grads: Sequence[Optional[torch.Tensor]],
        *,
        scale: float,
    ) -> None:
        """Advance shadow moments. Parameters with ``grad is None`` keep their step."""
        for index, (param, grad) in enumerate(zip(self.params, grads)):
            if grad is None:
                continue
            g = grad.detach().float() * float(scale)
            self.exp_avg[index] = self.exp_avg[index].mul(self.beta1).add(g, alpha=1.0 - self.beta1)
            self.exp_avg_sq[index] = (
                self.exp_avg_sq[index].mul(self.beta2).addcmul(g, g, value=1.0 - self.beta2)
            )
            self.steps[index] = int(self.steps[index]) + 1

    def adaptive_updates(
        self,
        *,
        lr: float,
        grads: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> List[torch.Tensor]:
        """Bias-corrected adaptive update from the current shadow moments.

        If ``grads[i]`` is None, the adaptive component is zero. Accumulated
        moments and the per-parameter counter stay unchanged.
        """
        if grads is not None and len(grads) != len(self.params):
            raise ValueError("shadow adaptive updates received the wrong grad list")
        parts = []
        for index, param in enumerate(self.params):
            if grads is not None and grads[index] is None:
                parts.append(torch.zeros_like(param, dtype=torch.float32))
                continue
            step = int(self.steps[index])
            if step <= 0:
                parts.append(torch.zeros_like(param, dtype=torch.float32))
                continue
            bc1 = 1.0 - self.beta1 ** step
            bc2 = 1.0 - self.beta2 ** step
            step_size = float(lr) / bc1
            denom = self.exp_avg_sq[index].sqrt().div(math.sqrt(bc2)).add(self.eps)
            adaptive = -step_size * self.exp_avg[index] / denom
            parts.append(adaptive)
        return parts

    def hypothetical_update(
        self,
        grads: Sequence[Optional[torch.Tensor]],
        *,
        scale: float,
        lr: float,
    ) -> List[torch.Tensor]:
        """Advance shadow moments with ``scale * g`` and return per-parameter updates."""
        self.update_moments(grads, scale=scale)
        return self.adaptive_updates(lr=lr, grads=grads)


def current_grads(params: Sequence[torch.nn.Parameter]) -> List[Optional[torch.Tensor]]:
    return [None if p.grad is None else p.grad.detach() for p in params]


def adamw_adaptive_updates(
    params: Sequence[torch.nn.Parameter],
    grads: Sequence[Optional[torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
) -> List[torch.Tensor]:
    """Real AdamW adaptive update without weight decay. Does not write state."""
    group = optimizer.param_groups[0]
    beta1, beta2 = group["betas"]
    eps = float(group["eps"])
    parts = []
    for param, grad in zip(params, grads):
        if grad is None:
            parts.append(torch.zeros_like(param, dtype=torch.float32))
            continue
        g = grad.detach().float()
        state = optimizer.state.get(param, {})
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is None:
            exp_avg = torch.zeros_like(param, dtype=torch.float32)
        else:
            exp_avg = exp_avg.detach().float()
        if exp_avg_sq is None:
            exp_avg_sq = torch.zeros_like(param, dtype=torch.float32)
        else:
            exp_avg_sq = exp_avg_sq.detach().float()
        step = _step_int(state.get("step")) + 1
        moment = exp_avg.mul(beta1).add(g, alpha=1.0 - beta1)
        second = exp_avg_sq.mul(beta2).addcmul(g, g, value=1.0 - beta2)
        bc1 = 1.0 - float(beta1) ** step
        bc2 = 1.0 - float(beta2) ** step
        step_size = float(lr) / bc1
        denom = second.sqrt().div(math.sqrt(bc2)).add(eps)
        parts.append(-step_size * moment / denom)
    return parts


def adaptive_update_from_optimizer(
    params: Sequence[torch.nn.Parameter],
    grads: Sequence[Optional[torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
) -> torch.Tensor:
    parts = [
        piece.detach().reshape(-1).cpu()
        for piece in adamw_adaptive_updates(params, grads, optimizer, lr=lr)
    ]
    return torch.cat(parts) if parts else torch.zeros(0)


def _list_sum_squares(tensors: Sequence[torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors:
        total += _fp64_sum_squares(_flat_view(tensor))
    return total


def _list_dot(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> float:
    if len(left) != len(right):
        raise ValueError("update lists have different lengths")
    total = 0.0
    for a, b in zip(left, right):
        total += _fp64_dot(_flat_view(a), _flat_view(b))
    return total


def _list_sign_flip_fraction(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> float:
    active_count = 0
    flip_count = 0
    for a, b in zip(left, right):
        aa = _flat_view(a)
        bb = _flat_view(b)
        n = int(aa.numel())
        for start in range(0, n, REDUCTION_CHUNK):
            xa = aa[start : start + REDUCTION_CHUNK]
            xb = bb[start : start + REDUCTION_CHUNK]
            active = (xa != 0) | (xb != 0)
            n_active = int(active.sum().item())
            active_count += n_active
            if n_active == 0:
                continue
            flipped = torch.sign(xa[active]) != torch.sign(xb[active])
            flip_count += int(flipped.sum().item())
    if active_count == 0:
        return float("nan")
    return float(flip_count) / float(active_count)


def _fp64_quantile_stats(values: torch.Tensor) -> Dict[str, float]:
    flat = values.detach().reshape(-1).to(dtype=torch.float64).cpu()
    if flat.numel() == 0:
        nan = float("nan")
        return {"mean": nan, "p10": nan, "p50": nan, "p90": nan}
    if int(flat.numel()) <= TORCH_QUANTILE_MAX:
        qs = torch.quantile(flat, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
        p10, p50, p90 = float(qs[0]), float(qs[1]), float(qs[2])
    else:
        qs = np.quantile(flat.numpy(), [0.1, 0.5, 0.9])
        p10, p50, p90 = float(qs[0]), float(qs[1]), float(qs[2])
    return {
        "mean": float(flat.mean()),
        "p10": p10,
        "p50": p50,
        "p90": p90,
    }


def second_moment_report(
    exp_avg_sq: Sequence[torch.Tensor],
    *,
    step: int,
    beta2: float,
    eps: float,
    steps: Optional[Sequence[int]] = None,
    compute_quantiles: bool = True,
) -> Dict[str, float]:
    """Bias-corrected second-moment ratio ``sqrt(v / (1-beta2^t)) / eps``."""
    chunks = []
    le_count = 0
    total = 0
    ratio_sum = 0.0
    per_steps = list(steps) if steps is not None else [int(step)] * len(exp_avg_sq)
    if len(per_steps) != len(exp_avg_sq):
        raise ValueError("second-moment steps do not match the tensor list")
    for tensor, tensor_step in zip(exp_avg_sq, per_steps):
        flat = tensor.detach().reshape(-1).float()
        bc2 = 1.0 - float(beta2) ** int(tensor_step)
        v_hat = flat / bc2 if bc2 > 0 else flat
        ratio = v_hat.sqrt() / float(eps)
        if compute_quantiles:
            chunks.append(ratio.detach().cpu())
        ratio_sum += float(ratio.double().sum().cpu())
        le_count += int((v_hat.sqrt() <= float(eps)).sum().item())
        total += int(flat.numel())
    nan = float("nan")
    if compute_quantiles:
        cat = torch.cat(chunks) if chunks else torch.zeros(0)
        stats = _fp64_quantile_stats(cat)
    else:
        stats = {"mean": nan if total == 0 else ratio_sum / float(total), "p10": nan, "p50": nan, "p90": nan}
    stats["frac_le_eps"] = nan if total == 0 else float(le_count) / float(total)
    stats["n"] = int(total)
    stats["quantiles_computed"] = int(bool(compute_quantiles))
    return stats


def compare_adaptive_updates(
    update_b: Sequence[torch.Tensor],
    update_n: Sequence[torch.Tensor],
    *,
    lr: float,
) -> Dict[str, float]:
    if len(update_b) != len(update_n):
        raise ValueError("adaptive updates have different sizes")
    norm_b_sq = _list_sum_squares(update_b)
    norm_n_sq = _list_sum_squares(update_n)
    norm_b = math.sqrt(norm_b_sq)
    norm_n = math.sqrt(norm_n_sq)
    cosine = cosine_from_sums(_list_dot(update_b, update_n), norm_b_sq, norm_n_sq)
    flips = _list_sign_flip_fraction(update_b, update_n)
    diff_sq = 0.0
    for left, right in zip(update_b, update_n):
        delta = _flat_view(left) - _flat_view(right)
        diff_sq += _fp64_sum_squares(delta)
    diff = math.sqrt(diff_sq)
    rel = float("nan") if norm_n <= 0.0 else diff / norm_n
    ratio = float("nan") if norm_n <= 0.0 else norm_b / norm_n
    zero_update = norm_b <= 0.0 and norm_n <= 0.0
    valid = (not zero_update) and float(lr) != 0.0 and bool(cosine["valid"])
    return {
        "Q": ratio,
        "cosine_uB_uN": float(cosine["cosine"]),
        "cosine_valid": int(bool(cosine["valid"])),
        "sign_flip_fraction": float(flips),
        "relative_error": rel,
        "adaptive_update_norm_B": norm_b,
        "adaptive_update_norm_N": norm_n,
        "comparison_valid": int(bool(valid)),
        "comparison_invalid_reason": (
            ""
            if valid
            else ("zero_update_or_zero_lr" if zero_update or float(lr) == 0.0 else str(cosine.get("reason") or "invalid"))
        ),
        "diagnostic_precision": DIAGNOSTIC_REDUCTION,
    }


def shadow_diagnostics(
    *,
    params: Sequence[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    shadow: ShadowAdamW,
    grads: Sequence[Optional[torch.Tensor]],
    beta0: float,
    beta_t: float,
    lr: float,
    compute_quantiles: bool = True,
    update_shadow: bool = True,
) -> Dict[str, float]:
    """Compare real and normalized adaptive updates. No extra backward."""
    scale = float(beta0) / float(beta_t)
    update_b = adamw_adaptive_updates(params, grads, optimizer, lr=lr)
    if update_shadow:
        update_n = shadow.hypothetical_update(grads, scale=scale, lr=lr)
    else:
        update_n = shadow.adaptive_updates(lr=lr, grads=grads)
    report = compare_adaptive_updates(update_b, update_n, lr=lr)
    group = optimizer.param_groups[0]
    real_sq = []
    real_steps = []
    for param, grad in zip(params, grads):
        state = optimizer.state.get(param, {})
        sq = state.get("exp_avg_sq")
        step = _step_int(state.get("step"))
        if grad is None:
            real_sq.append(
                torch.zeros_like(param, dtype=torch.float32) if sq is None else sq.detach().float()
            )
            real_steps.append(step)
            continue
        base = torch.zeros_like(param, dtype=torch.float32) if sq is None else sq.detach().float()
        g = grad.detach().float()
        beta2 = float(group["betas"][1])
        real_sq.append(base.clone().mul(beta2).addcmul(g, g, value=1.0 - beta2))
        real_steps.append(step + 1)
    real_stats = second_moment_report(
        real_sq,
        step=max(real_steps) if real_steps else 0,
        beta2=float(group["betas"][1]),
        eps=float(group["eps"]),
        steps=real_steps,
        compute_quantiles=compute_quantiles,
    )
    shadow_stats = second_moment_report(
        shadow.exp_avg_sq,
        step=shadow.step,
        beta2=shadow.beta2,
        eps=shadow.eps,
        steps=shadow.steps,
        compute_quantiles=compute_quantiles,
    )
    report.update(
        {
            "sqrt_vhat_over_eps_B_mean": real_stats["mean"],
            "sqrt_vhat_over_eps_B_p10": real_stats["p10"],
            "sqrt_vhat_over_eps_B_p50": real_stats["p50"],
            "sqrt_vhat_over_eps_B_p90": real_stats["p90"],
            "frac_sqrt_vhat_le_eps_B": real_stats["frac_le_eps"],
            "sqrt_vhat_over_eps_N_mean": shadow_stats["mean"],
            "sqrt_vhat_over_eps_N_p10": shadow_stats["p10"],
            "sqrt_vhat_over_eps_N_p50": shadow_stats["p50"],
            "sqrt_vhat_over_eps_N_p90": shadow_stats["p90"],
            "frac_sqrt_vhat_le_eps_N": shadow_stats["frac_le_eps"],
            "grad_scale_N": scale,
            "quantiles_computed": int(bool(compute_quantiles)),
        }
    )
    return report
