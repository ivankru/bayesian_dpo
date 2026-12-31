# -*- coding: utf-8 -*-
"""Shadow AdamW moments for the normalized gradient. Does not write parameters."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from utils.dpo_sft_grads import (
    cosine_report,
    l2_norm,
    sign_flip_stats,
)

REDUCTION_CHUNK = 1 << 20
# torch.quantile refuses tensors with more than 2^24 elements. LoRA on
# Qwen3-4B has 33,030,144 trainable values, so the shadow report must not
# call torch.quantile on the concatenated second-moment vector.
TORCH_QUANTILE_MAX = 1 << 24


def _step_value(state_step) -> int:
    if state_step is None:
        return 0
    if torch.is_tensor(state_step):
        return int(state_step.item())
    return int(state_step)


class ShadowAdamW:
    """AdamW moments for ``g_N = scale * g_B``. Parameters stay untouched."""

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
        self.step = 0
        self.exp_avg = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.exp_avg_sq = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]

    def state_dict(self) -> dict:
        return {
            "step": int(self.step),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "exp_avg": [t.detach().cpu() for t in self.exp_avg],
            "exp_avg_sq": [t.detach().cpu() for t in self.exp_avg_sq],
        }

    def load_state_dict(self, payload: dict) -> None:
        self.step = int(payload["step"])
        self.beta1 = float(payload["beta1"])
        self.beta2 = float(payload["beta2"])
        self.eps = float(payload["eps"])
        saved_avg = payload["exp_avg"]
        saved_sq = payload["exp_avg_sq"]
        if len(saved_avg) != len(self.params) or len(saved_sq) != len(self.params):
            raise RuntimeError("shadow AdamW state does not match the parameter list")
        self.exp_avg = [
            tensor.to(device=param.device, dtype=torch.float32)
            for tensor, param in zip(saved_avg, self.params)
        ]
        self.exp_avg_sq = [
            tensor.to(device=param.device, dtype=torch.float32)
            for tensor, param in zip(saved_sq, self.params)
        ]

    def hypothetical_update(
        self,
        grads: Sequence[Optional[torch.Tensor]],
        *,
        scale: float,
        lr: float,
    ) -> torch.Tensor:
        """Advance shadow moments with ``scale * g`` and return the adaptive update."""
        self.step += 1
        parts = []
        for index, (param, grad) in enumerate(zip(self.params, grads)):
            n = param.numel()
            if grad is None:
                parts.append(torch.zeros(n, dtype=torch.float32))
                continue
            g = grad.detach().float() * float(scale)
            moment = self.exp_avg[index].mul(self.beta1).add(g, alpha=1.0 - self.beta1)
            second = self.exp_avg_sq[index].mul(self.beta2).addcmul(g, g, value=1.0 - self.beta2)
            self.exp_avg[index] = moment
            self.exp_avg_sq[index] = second
            bc1 = 1.0 - self.beta1 ** self.step
            bc2 = 1.0 - self.beta2 ** self.step
            step_size = float(lr) / bc1
            denom = second.sqrt().div(math.sqrt(bc2)).add(self.eps)
            adaptive = -step_size * moment / denom
            parts.append(adaptive.reshape(-1).cpu())
        return torch.cat(parts) if parts else torch.zeros(0)


def current_grads(params: Sequence[torch.nn.Parameter]) -> List[Optional[torch.Tensor]]:
    return [None if p.grad is None else p.grad.detach() for p in params]


def adaptive_update_from_optimizer(
    params: Sequence[torch.nn.Parameter],
    grads: Sequence[Optional[torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    lr: float,
) -> torch.Tensor:
    """Real AdamW adaptive update without weight decay. Does not write state."""
    from utils.dpo_sft_grads import adamw_hypothetical_update

    adaptive, _full, _coef, _pre = adamw_hypothetical_update(
        params, grads, optimizer, lr=lr, clip_norm=0.0
    )
    return adaptive


def _fp64_quantile_stats(values: torch.Tensor) -> Dict[str, float]:
    flat = values.detach().reshape(-1).to(dtype=torch.float64).cpu()
    if flat.numel() == 0:
        nan = float("nan")
        return {"mean": nan, "p10": nan, "p50": nan, "p90": nan, "frac_le_eps": nan}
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
) -> Dict[str, float]:
    chunks = []
    le_count = 0
    total = 0
    bc2 = 1.0 - float(beta2) ** int(step)
    for tensor in exp_avg_sq:
        flat = tensor.detach().reshape(-1).float()
        v_hat = flat / math.sqrt(bc2) if bc2 > 0 else flat
        ratio = v_hat.sqrt() / float(eps)
        chunks.append(ratio.cpu())
        le_count += int((v_hat.sqrt() <= float(eps)).sum().item())
        total += int(flat.numel())
    cat = torch.cat(chunks) if chunks else torch.zeros(0)
    stats = _fp64_quantile_stats(cat)
    stats["frac_le_eps"] = float("nan") if total == 0 else float(le_count) / float(total)
    stats["n"] = int(total)
    return stats


def compare_adaptive_updates(update_b: torch.Tensor, update_n: torch.Tensor) -> Dict[str, float]:
    left = update_b.detach().reshape(-1)
    right = update_n.detach().reshape(-1)
    if int(left.numel()) != int(right.numel()):
        raise ValueError("adaptive updates have different sizes")
    norm_b = l2_norm(left)
    norm_n = l2_norm(right)
    cosine = cosine_report(left, right)
    flips = sign_flip_stats(left, right)
    diff = l2_norm(left - right)
    rel = float("nan") if norm_n <= 0.0 else diff / norm_n
    ratio = float("nan") if norm_n <= 0.0 else norm_b / norm_n
    return {
        "Q": ratio,
        "cosine_uB_uN": float(cosine["cosine"]),
        "cosine_valid": int(bool(cosine["valid"])),
        "sign_flip_fraction": float(flips["sign_flip_fraction"]),
        "relative_error": rel,
        "adaptive_update_norm_B": norm_b,
        "adaptive_update_norm_N": norm_n,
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
) -> Dict[str, float]:
    """Compare real and normalized adaptive updates. No extra backward."""
    scale = float(beta0) / float(beta_t)
    update_b = adaptive_update_from_optimizer(params, grads, optimizer, lr=lr)
    update_n = shadow.hypothetical_update(grads, scale=scale, lr=lr)
    report = compare_adaptive_updates(update_b, update_n)
    group = optimizer.param_groups[0]
    real_sq = []
    real_step = 0
    for param in params:
        state = optimizer.state.get(param, {})
        sq = state.get("exp_avg_sq")
        if sq is None:
            real_sq.append(torch.zeros_like(param, dtype=torch.float32))
        else:
            real_sq.append(sq.detach().float().clone())
        real_step = max(real_step, _step_value(state.get("step")))
    # The real optimizer has not stepped yet, so the hypothetical step is +1.
    next_step = real_step + 1
    beta2 = float(group["betas"][1])
    hypo_sq = []
    for param, grad, sq in zip(params, grads, real_sq):
        if grad is None:
            hypo_sq.append(sq)
            continue
        g = grad.detach().float()
        hypo_sq.append(sq.clone().mul(beta2).addcmul(g, g, value=1.0 - beta2))
    real_stats = second_moment_report(
        hypo_sq, step=next_step, beta2=beta2, eps=float(group["eps"])
    )
    shadow_stats = second_moment_report(
        shadow.exp_avg_sq, step=shadow.step, beta2=shadow.beta2, eps=shadow.eps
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
        }
    )
    return report
