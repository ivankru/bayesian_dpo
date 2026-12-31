# -*- coding: utf-8 -*-
"""LSC-DPO beta controller. Runs outside autograd and stays on after activation."""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch

DEFAULT_BETA0 = 0.1
DEFAULT_Z_TARGET = 0.4
DEFAULT_GAIN = 0.1
DEFAULT_TAU_START = 0.45


def _as_float(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().float().cpu())
    return float(value)


class LSCController:
    """Multiplicative beta controller from LSC-DPO Algorithm 1.

    ``z`` uses ``beta_prev``. The updated ``beta_t`` is the value used on the
    current training step. After activation the controller stays on.
    """

    def __init__(
        self,
        *,
        beta0: float = DEFAULT_BETA0,
        z_target: float = DEFAULT_Z_TARGET,
        gain: float = DEFAULT_GAIN,
        tau_start: float = DEFAULT_TAU_START,
        beta_prev: Optional[float] = None,
        active: bool = False,
    ):
        if float(beta0) <= 0:
            raise ValueError(f"beta0 must be > 0, got {beta0!r}")
        self.beta0 = float(beta0)
        self.beta_prev = float(self.beta0 if beta_prev is None else beta_prev)
        self.z_target = float(z_target)
        self.gain = float(gain)
        self.tau_start = float(tau_start)
        self.active = bool(active)

    def state_dict(self) -> dict:
        return {
            "beta0": self.beta0,
            "beta_prev": self.beta_prev,
            "z_target": self.z_target,
            "gain": self.gain,
            "tau_start": self.tau_start,
            "active": bool(self.active),
        }

    def load_state_dict(self, payload: dict) -> None:
        self.beta0 = float(payload["beta0"])
        self.beta_prev = float(payload["beta_prev"])
        self.z_target = float(payload["z_target"])
        self.gain = float(payload["gain"])
        self.tau_start = float(payload["tau_start"])
        self.active = bool(payload["active"])

    def step(self, delta: torch.Tensor) -> Dict[str, float]:
        """Update beta from a detached batch margin. Does not touch autograd."""
        detached = delta.detach().float()
        margin = _as_float(detached.mean())
        beta_prev = float(self.beta_prev)
        scaled = beta_prev * margin
        signal = float(torch.sigmoid(torch.tensor(-scaled, dtype=torch.float64)))
        if signal <= self.tau_start:
            self.active = True
        if self.active:
            beta_t = beta_prev * math.exp(-self.gain * (scaled - self.z_target))
        else:
            beta_t = beta_prev
        if not math.isfinite(beta_t) or beta_t <= 0:
            raise RuntimeError(f"controller produced a non-positive beta {beta_t!r}")
        self.beta_prev = float(beta_t)
        return {
            "beta_prev": beta_prev,
            "beta_t": float(beta_t),
            "controller_active": bool(self.active),
            "controller_signal": signal,
            "scaled_margin": scaled,
            "reference_adjusted_margin": margin,
        }

    def apply_received(self, payload: dict) -> Dict[str, float]:
        """Install beta from the paired Dynamic DPO process. No local dynamics."""
        beta_t = float(payload["beta_t"])
        if not math.isfinite(beta_t) or beta_t <= 0:
            raise RuntimeError(f"received a non-positive beta {beta_t!r}")
        self.beta_prev = beta_t
        self.active = bool(payload["controller_active"])
        return {
            "beta_prev": float(payload["beta_prev"]),
            "beta_t": beta_t,
            "controller_active": bool(payload["controller_active"]),
            "controller_signal": float(payload["controller_signal"]),
            "scaled_margin": float(payload["scaled_margin"]),
            "reference_adjusted_margin": float(payload["reference_adjusted_margin"]),
        }
