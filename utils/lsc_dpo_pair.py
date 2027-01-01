# -*- coding: utf-8 -*-
"""Pair identity: mathematical role versus worker id."""
from __future__ import annotations

import os
from typing import Dict, Tuple

PAIR_BC = "bc"
PAIR_AD = "ad"
PAIR_AA = "aa"

ROLE_LOSS_MODE = {
    "A": "static_dpo",
    "B": "dynamic_dpo",
    "C": "dynamic_normalized_dpo",
    "D": "scale_only_dpo",
}

COMBAT_FIRST_ACTIVE = {43: 182, 44: 147, 45: 165, 46: 155}


def normalize_role(role: str) -> str:
    text = str(role or "").strip().upper()
    if text not in ROLE_LOSS_MODE:
        raise ValueError(f"unknown mathematical role {role!r}")
    return text


def default_pair_kind(role: str) -> str:
    role = normalize_role(role)
    if role in ("B", "C"):
        return PAIR_BC
    if role in ("A", "D"):
        return PAIR_AD
    raise ValueError(f"cannot infer pair kind from role {role!r}")


def pair_workers(pair_kind: str) -> Tuple[str, str]:
    kind = str(pair_kind).lower()
    if kind == PAIR_BC:
        return ("B", "C")
    if kind == PAIR_AD:
        return ("A", "D")
    if kind == PAIR_AA:
        return ("A0", "A1")
    raise ValueError(f"unknown pair_kind {pair_kind!r}")


def confirm_writer(pair_kind: str) -> str:
    """Only B writes B/C confirmation, A writes A/D, A0 writes A/A."""
    kind = str(pair_kind).lower()
    if kind == PAIR_BC:
        return "B"
    if kind == PAIR_AD:
        return "A"
    if kind == PAIR_AA:
        return "A0"
    raise ValueError(f"unknown pair_kind {pair_kind!r}")


def partner_worker(pair_kind: str, worker_id: str) -> str:
    left, right = pair_workers(pair_kind)
    worker = str(worker_id)
    if worker == left:
        return right
    if worker == right:
        return left
    raise ValueError(f"worker_id {worker_id!r} is not in pair {pair_kind}")


def worker_math_role(pair_kind: str, worker_id: str) -> str:
    kind = str(pair_kind).lower()
    worker = str(worker_id)
    if kind == PAIR_AA:
        if worker not in ("A0", "A1"):
            raise ValueError(f"A/A worker_id must be A0 or A1, got {worker_id!r}")
        return "A"
    if kind == PAIR_AD:
        if worker not in ("A", "D"):
            raise ValueError(f"A/D worker_id must be A or D, got {worker_id!r}")
        return worker
    if kind == PAIR_BC:
        if worker not in ("B", "C"):
            raise ValueError(f"B/C worker_id must be B or C, got {worker_id!r}")
        return worker
    raise ValueError(f"unknown pair_kind {pair_kind!r}")


def needs_shadow(role: str) -> bool:
    return normalize_role(role) == "B"


def needs_live_beta(pair_kind: str) -> bool:
    return str(pair_kind).lower() == PAIR_BC


def needs_controller_state(role: str) -> bool:
    return normalize_role(role) in ("B", "C")


def loss_mode_for_role(role: str) -> str:
    return ROLE_LOSS_MODE[normalize_role(role)]


def scale_output_dir(
    output_root: str,
    experiment_id: str,
    seed: int,
    worker_id: str,
) -> str:
    return os.path.join(
        output_root,
        "checkpoints",
        "hsteer",
        "4b",
        "lsc_scale_ad_v1",
        str(experiment_id),
        f"seed_{int(seed)}",
        str(worker_id),
    )


def scale_pair_dir(output_root: str, experiment_id: str, seed: int) -> str:
    return os.path.join(
        output_root,
        "checkpoints",
        "hsteer",
        "4b",
        "lsc_scale_ad_v1",
        str(experiment_id),
        f"pair_seed_{int(seed)}",
    )


def describe_pair(pair_kind: str) -> Dict[str, str]:
    left, right = pair_workers(pair_kind)
    return {
        "pair_kind": str(pair_kind).lower(),
        "left_worker": left,
        "right_worker": right,
        "confirm_writer": confirm_writer(pair_kind),
    }
