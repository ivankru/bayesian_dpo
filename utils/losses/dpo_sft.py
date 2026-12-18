# -*- coding: utf-8 -*-
"""DPO + SFT losses for the preference/supervised coupling pilot.

The existing hard/soft losses are unchanged. This module is used only by
``dpo_sft_steer.py``. Token log-probabilities come from ``get_logps`` (prompt
and padding excluded, same EOS and chat-template rules). The summed
log-probabilities are cast to fp32 before softplus and the SFT reduction.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

LOSS_MODES = (
    "standard_sft",
    "normalized_sft",
    "corrected_sft",
    "pure_dpo",
    "pure_sft",
)
LOG2 = math.log(2.0)


def _as_fp32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float32 else x.float()


def dpo_per_example(delta: torch.Tensor, beta: float) -> torch.Tensor:
    """softplus(-beta * delta), fp32. Equals -log sigmoid(beta * delta)."""
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta!r}")
    return F.softplus(-float(beta) * _as_fp32(delta))


def sft_per_example(chosen_logps: torch.Tensor, chosen_length: torch.Tensor) -> torch.Tensor:
    """Per-response NLL, -log p(y_w|x) / |y_w|. Zero-length responses contribute 0."""
    logps = _as_fp32(chosen_logps)
    length = chosen_length.to(device=logps.device)
    valid = length > 0
    denom = length.clamp(min=1).to(dtype=logps.dtype)
    nll = -logps / denom
    return torch.where(valid, nll, torch.zeros_like(nll))


def loss_scales(
    mode: str, beta: float, beta0: float, sft_weight: float
) -> Tuple[float, float]:
    """(preference_scale, sft_scale) applied to mean DPO and mean SFT.

    Normalized mode scales (DPO - log 2), not raw DPO. The gradient scale is
    still ``beta0 / beta``.
    """
    if mode not in LOSS_MODES:
        raise ValueError(f"Unknown loss mode {mode!r}. Expected one of {LOSS_MODES}")
    if beta0 <= 0:
        raise ValueError(f"beta0 must be > 0, got {beta0!r}")
    if mode == "pure_dpo":
        return 1.0, 0.0
    if mode == "pure_sft":
        return 0.0, 1.0
    if sft_weight < 0:
        raise ValueError(f"sft_weight must be >= 0, got {sft_weight!r}")
    if mode == "standard_sft":
        return 1.0, float(sft_weight)
    if mode == "normalized_sft":
        if beta <= 0:
            raise ValueError(f"beta must be > 0, got {beta!r}")
        return float(beta0) / float(beta), float(sft_weight)
    if mode == "corrected_sft":
        return 1.0, float(sft_weight) * (float(beta) / float(beta0))
    raise AssertionError(mode)


def reduce_losses(
    chosen_logps: torch.Tensor,
    rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    chosen_length: torch.Tensor,
    rejected_length: torch.Tensor,
    *,
    mode: str,
    beta: float,
    beta0: float,
    sft_weight: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Batch-mean loss and fp32 diagnostic tensors (still attached to the graph)."""
    chosen = _as_fp32(chosen_logps)
    rejected = _as_fp32(rejected_logps)
    ref_chosen = _as_fp32(ref_chosen_logps).detach()
    ref_rejected = _as_fp32(ref_rejected_logps).detach()
    delta = (chosen - rejected) - (ref_chosen - ref_rejected)
    dpo_per = dpo_per_example(delta, beta)
    sft_per = sft_per_example(chosen, chosen_length)
    rejected_nll_per = sft_per_example(rejected, rejected_length)
    dpo_mean = dpo_per.mean()
    sft_mean = sft_per.mean()
    pref_scale, sft_scale = loss_scales(mode, beta, beta0, sft_weight)
    if mode == "normalized_sft":
        pref = pref_scale * (dpo_mean - dpo_mean.new_tensor(LOG2))
    else:
        pref = dpo_mean.new_tensor(pref_scale) * dpo_mean
    loss = pref + dpo_mean.new_tensor(sft_scale) * sft_mean
    centered = (float(beta0) / float(beta)) * (dpo_mean - dpo_mean.new_tensor(LOG2))
    parts = {
        "delta": delta,
        "dpo_mean": dpo_mean,
        "sft_mean": sft_mean,
        "centered_normalized_dpo": centered,
        "chosen_logps_mean": chosen.mean(),
        "rejected_logps_mean": rejected.mean(),
        "rejected_nll_mean": rejected_nll_per.mean(),
        "accuracy": (chosen > rejected).to(dtype=torch.float32).mean(),
    }
    return loss, parts


LEGACY_NLL_CAP = -math.log(1e-12)


def pair_nll_beta1_legacy_values(
    chosen_logps: torch.Tensor, rejected_logps: torch.Tensor
) -> torch.Tensor:
    """Per-pair legacy NLL at beta_eval=1: -log(sigmoid(diff) + 1e-12)."""
    diff = _as_fp32(chosen_logps) - _as_fp32(rejected_logps)
    q = torch.sigmoid(diff)
    return -torch.log(q + 1e-12)


def pair_nll_beta1_exact_values(
    chosen_logps: torch.Tensor, rejected_logps: torch.Tensor
) -> torch.Tensor:
    """Per-pair exact NLL at beta_eval=1: softplus(-diff) = -log sigmoid(diff)."""
    diff = (_as_fp32(chosen_logps) - _as_fp32(rejected_logps)).float()
    return F.softplus(-diff)


def pair_nll_beta1(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor) -> torch.Tensor:
    """Existing validation pair NLL at beta_eval=1: mean -log sigmoid(s_c - s_r).

    Matches ``eval_pairwise_nll`` (no reference model, epsilon 1e-12 inside the log).
    The field ``pair_nll_beta1`` keeps this legacy value.
    """
    return pair_nll_beta1_legacy_values(chosen_logps, rejected_logps).mean()


def pair_nll_beta1_exact(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor) -> torch.Tensor:
    return pair_nll_beta1_exact_values(chosen_logps, rejected_logps).mean()


def theory_R(mode: str, beta: float, beta0: float = 0.1) -> float:
    """Median R at init when policy=reference, dropout is off, and lambda0 = G_dpo/G_sft at beta0."""
    if mode == "standard_sft":
        return float(beta) / float(beta0)
    if mode in ("normalized_sft", "corrected_sft"):
        return 1.0
    if mode == "pure_dpo":
        return float("inf")
    if mode == "pure_sft":
        return 0.0
    raise ValueError(mode)


def forward_pair_logps(
    batch: Dict[str, Any],
    tokenizer,
    policy_model,
    ref_model,
    device: str,
    *,
    use_chat_template: bool,
    precision: str = "fp32",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Four ``get_logps`` calls. SFT reuses the chosen policy log-probabilities."""
    from utils.metrics import get_logps
    from config.base_config import MAX_FULL_LEN, MAX_PROMPT_LEN

    prompts = batch["prompt"]
    chosen = batch["chosen"]
    rejected = batch["rejected"]
    chosen_logps, chosen_length = get_logps(
        policy_model,
        tokenizer,
        prompts,
        chosen,
        device,
        MAX_PROMPT_LEN,
        MAX_FULL_LEN,
        use_chat_template=use_chat_template,
        return_lengths=True,
        precision=precision,
    )
    rejected_logps, rejected_length = get_logps(
        policy_model,
        tokenizer,
        prompts,
        rejected,
        device,
        MAX_PROMPT_LEN,
        MAX_FULL_LEN,
        use_chat_template=use_chat_template,
        return_lengths=True,
        precision=precision,
    )
    with torch.no_grad():
        ref_chosen, _ = get_logps(
            ref_model,
            tokenizer,
            prompts,
            chosen,
            device,
            MAX_PROMPT_LEN,
            MAX_FULL_LEN,
            use_chat_template=use_chat_template,
            return_lengths=True,
            precision=precision,
        )
        ref_rejected, _ = get_logps(
            ref_model,
            tokenizer,
            prompts,
            rejected,
            device,
            MAX_PROMPT_LEN,
            MAX_FULL_LEN,
            use_chat_template=use_chat_template,
            return_lengths=True,
            precision=precision,
        )
    return chosen_logps, rejected_logps, ref_chosen, ref_rejected, chosen_length, rejected_length


def _backward_grads(loss: torch.Tensor, params, *, retain_graph: bool):
    saved = [p.grad.detach().clone() if p.grad is not None else None for p in params]
    for param in params:
        param.grad = None
    loss.backward(retain_graph=retain_graph)
    grads = tuple(None if param.grad is None else param.grad.detach().clone() for param in params)
    for param, old in zip(params, saved):
        param.grad = old
    return grads


def component_grads(
    batch,
    tokenizer,
    policy_model,
    ref_model,
    device: str,
    params,
    *,
    beta: float,
    use_chat_template: bool,
    precision: str = "fp32",
):
    """Gradients of mean DPO and mean SFT at ``beta``. Restores any previous ``.grad``."""
    chosen, rejected, ref_c, ref_r, chosen_len, rejected_len = forward_pair_logps(
        batch,
        tokenizer,
        policy_model,
        ref_model,
        device,
        use_chat_template=use_chat_template,
        precision=precision,
    )
    loss, parts = reduce_losses(
        chosen,
        rejected,
        ref_c,
        ref_r,
        chosen_len,
        rejected_len,
        mode="pure_dpo",
        beta=beta,
        beta0=beta,
        sft_weight=0.0,
    )
    del loss
    dpo_mean = parts["dpo_mean"]
    sft_mean = sft_per_example(chosen, chosen_len).mean()
    # Checkpointed Qwen layers do not return LoRA gradients through autograd.grad;
    # loss.backward is the path that training already uses.
    grad_dpo = _backward_grads(dpo_mean, params, retain_graph=True)
    grad_sft = _backward_grads(sft_mean, params, retain_graph=False)
    detached = {key: value.detach() for key, value in parts.items()}
    detached["sft_mean"] = sft_mean.detach()
    return grad_dpo, grad_sft, detached


def compute_dpo_sft_loss(
    batch,
    tokenizer,
    policy_model,
    ref_model,
    device: str,
    *,
    mode: str,
    beta: float,
    beta0: float,
    sft_weight: float,
    use_chat_template: bool,
    precision: str = "fp32",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    logps = forward_pair_logps(
        batch,
        tokenizer,
        policy_model,
        ref_model,
        device,
        use_chat_template=use_chat_template,
        precision=precision,
    )
    return reduce_losses(
        *logps,
        mode=mode,
        beta=beta,
        beta0=beta0,
        sft_weight=sft_weight,
    )
