# -*- coding: utf-8 -*-
"""A/B/C/D DPO losses. Multiplier is applied to the scalar loss before backward."""
from __future__ import annotations

import math
from typing import Tuple

from utils.losses.dpo_sft import reduce_losses
from utils.training_lsc_scale import scale_only_loss

ROLES = ("A", "B", "C", "D")
DEFAULT_BETA0 = 0.1


def expected_inside_and_multiplier(role: str, beta_t: float, beta0: float = DEFAULT_BETA0) -> Tuple[float, float]:
    role = str(role).upper()
    beta_t = float(beta_t)
    beta0 = float(beta0)
    if role == "A":
        return beta0, 1.0
    if role == "B":
        return beta_t, 1.0
    if role == "C":
        return beta_t, beta0 / beta_t
    if role == "D":
        return beta0, beta_t / beta0
    raise ValueError(f"unknown ABCD role {role!r}")


def expected_total_loss(role: str, raw: float, beta_t: float, beta0: float = DEFAULT_BETA0) -> float:
    """Independent check. ``raw`` is that role's own standard_dpo_loss."""
    role = str(role).upper()
    raw = float(raw)
    beta_t = float(beta_t)
    beta0 = float(beta0)
    if role in ("A", "B"):
        return raw
    if role == "C":
        return (beta0 / beta_t) * (raw - math.log(2.0))
    if role == "D":
        return (beta_t / beta0) * raw
    raise ValueError(f"unknown ABCD role {role!r}")


def abcd_loss(role, tensors, beta_t, beta0=DEFAULT_BETA0):
    """Return (loss, parts, beta_inside, loss_multiplier).

    A and D keep beta0 inside softplus. B and C use beta_t. C keeps the
    existing log(2) centering. The outer multiplier is applied to the loss.
    """
    role = str(role).upper()
    beta_t = float(beta_t)
    beta0 = float(beta0)
    if not math.isfinite(beta_t) or beta_t <= 0:
        raise ValueError(f"invalid beta_t={beta_t}")
    if not math.isfinite(beta0) or beta0 <= 0:
        raise ValueError(f"invalid beta0={beta0}")

    if role in ("A", "D"):
        loss, parts, mult = scale_only_loss(
            *tensors,
            role=role,
            beta_replay=beta_t,
            beta0=beta0,
        )
        return loss, parts, beta0, mult

    if role not in ("B", "C"):
        raise ValueError(role)

    loss, parts = reduce_losses(
        *tensors,
        mode="pure_dpo" if role == "B" else "normalized_sft",
        beta=beta_t,
        beta0=beta0,
        sft_weight=0.0,
    )
    mult = 1.0 if role == "B" else beta0 / beta_t
    return loss, parts, beta_t, mult
