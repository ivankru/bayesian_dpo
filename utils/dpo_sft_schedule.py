# -*- coding: utf-8 -*-
"""Run names and the existing linear warmup schedule.

``linear_decay_factor`` matches ``utils.training.train_dpo``: warmup is
``max(10, num_training_steps // 20)``, then linear decay, and LambdaLR applies
factor(0)=0 on the first optimizer step.
"""
from __future__ import annotations

import math


def warmup_steps(num_training_steps: int) -> int:
    return max(10, int(num_training_steps) // 20)


def linear_decay_factor(current_step: int, num_training_steps: int) -> float:
    warm = warmup_steps(num_training_steps)
    if current_step < warm:
        return float(current_step) / float(max(1, warm))
    progress = (float(current_step) - warm) / float(max(1, num_training_steps - warm))
    return max(0.0, 1.0 - progress)


def lr_tag(lr: float) -> str:
    value = float(lr)
    if value == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(value))))
    mant = value / (10 ** exp)
    ms = f"{mant:.10g}".rstrip("0").rstrip(".")
    eabs = str(abs(exp)).lstrip("0") or "0"
    return f"{ms}e{eabs}"


def beta_tag(beta: float) -> str:
    return f"{float(beta):g}".replace(".", "_")


def run_name(
    *,
    loss_mode: str,
    beta: float,
    lr: float,
    batch_size: int,
    seed: int,
    model_tag: str = "4b",
) -> str:
    base = f"hsteer_{model_tag}_batch{int(batch_size)}_lr{lr_tag(lr)}_{loss_mode}"
    if loss_mode != "pure_sft":
        base += f"_beta{beta_tag(beta)}"
    return f"{base}_seed_{int(seed)}"


def default_output_dir(
    repo_root: str,
    *,
    loss_mode: str,
    beta: float,
    lr: float,
    batch_size: int,
    seed: int,
    model_tag: str = "4b",
) -> str:
    name = run_name(
        loss_mode=loss_mode,
        beta=beta,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        model_tag=model_tag,
    )
    return f"{repo_root.rstrip('/')}/checkpoints/hsteer/{model_tag}/dpo_sft_coupling_v2/{name}"
