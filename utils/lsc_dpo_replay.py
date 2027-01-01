# -*- coding: utf-8 -*-
"""Replay a finished Dynamic DPO (role B) beta/LR/batch schedule.

Two sources are supported:
- per-seed ``train_steps.csv`` under a replay root, with config.json and train.log
- one prepared CSV with header
  seed,global_step,batch_hash,beta_t,learning_rate,controller_active

The combat checksum is verified only when the caller asks for it. Generic
test schedules are not tied to that digest.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from utils.dpo_sft_schedule import linear_decay_factor
from utils.dpo_sft_splits import train_permutation
from utils.lsc_dpo_ipc import batch_index_hash
from utils.lsc_dpo_pair import COMBAT_FIRST_ACTIVE

REPLAY_CSV_HEADER = (
    "seed",
    "global_step",
    "batch_hash",
    "beta_t",
    "learning_rate",
    "controller_active",
)
COMBAT_REPLAY_SHA256 = "3a31d3860e0edb631e7ca426f1e334c80e0aaa06bf8bec47d156b41847f406ae"
COMBAT_REPLAY_ROWS = 2000
DEFAULT_N_TRAIN = 36299
DEFAULT_BATCH = 24
DEFAULT_STEPS = 500
DEFAULT_LR = 1e-6
BETA0 = 0.1


class ReplayError(RuntimeError):
    """The replay schedule is missing, damaged, or does not match this run."""


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_seed_hash(rows: Sequence[dict]) -> str:
    payload = [
        {
            "seed": int(row["seed"]),
            "global_step": int(row["global_step"]),
            "batch_hash": str(row["batch_hash"]),
            "beta_t": float(row["beta_t"]),
            "learning_rate": float(row["learning_rate"]),
            "controller_active": int(row["controller_active"]),
        }
        for row in rows
    ]
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def expected_lr(step: int, *, max_steps: int = DEFAULT_STEPS, peak_lr: float = DEFAULT_LR) -> float:
    """LR used on optimizer step ``step`` (1-based). First step is 0."""
    return float(peak_lr) * float(linear_decay_factor(int(step) - 1, int(max_steps)))


def expected_batch_hash(
    seed: int,
    step: int,
    *,
    n_train: int = DEFAULT_N_TRAIN,
    batch_size: int = DEFAULT_BATCH,
) -> str:
    order = train_permutation(int(n_train), int(seed))
    start = int(batch_size) * (int(step) - 1)
    indices = order[start : start + int(batch_size)]
    if len(indices) != int(batch_size):
        raise ReplayError(f"seed {seed} step {step} batch is truncated")
    return batch_index_hash(indices)


def _finite_positive(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{name} is not a number: {value!r}") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ReplayError(f"{name} must be finite and positive, got {value!r}")
    return number


def _as_int_flag(value, name: str) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{name} is not an integer flag: {value!r}") from exc
    if number not in (0, 1):
        raise ReplayError(f"{name} must be 0 or 1, got {value!r}")
    return number


def _normalize_row(raw: dict, *, source: str) -> dict:
    try:
        seed = int(raw["seed"])
        step = int(raw.get("global_step", raw.get("step")))
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(f"{source} has a non-integer seed or step") from exc
    batch_hash = str(raw.get("batch_hash") or "").strip()
    if not batch_hash:
        raise ReplayError(f"{source} seed {seed} step {step} is missing batch_hash")
    beta_t = _finite_positive(raw.get("beta_t"), f"{source} seed {seed} step {step} beta_t")
    try:
        lr = float(raw.get("learning_rate"))
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{source} seed {seed} step {step} learning_rate is invalid") from exc
    if not math.isfinite(lr) or lr < 0.0:
        raise ReplayError(f"{source} seed {seed} step {step} learning_rate must be finite and >= 0")
    active = _as_int_flag(raw.get("controller_active"), f"{source} seed {seed} step {step} controller_active")
    return {
        "seed": seed,
        "global_step": step,
        "batch_hash": batch_hash,
        "beta_t": beta_t,
        "learning_rate": lr,
        "controller_active": active,
    }


def _read_csv_rows(path: str) -> List[dict]:
    if not os.path.isfile(path):
        raise ReplayError(f"missing replay CSV {path}")
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ReplayError(f"{path} has no header")
        return list(reader)


def _validate_seed_rows(
    rows: Sequence[dict],
    *,
    seed: int,
    max_steps: int,
    n_train: Optional[int],
    batch_size: int,
    peak_lr: float,
    require_batch_hash: bool,
    require_lr: bool,
    combat_activation: bool,
) -> List[dict]:
    if len(rows) != int(max_steps):
        raise ReplayError(f"seed {seed} has {len(rows)} rows, expected {max_steps}")
    ordered = sorted(rows, key=lambda row: int(row["global_step"]))
    seen = set()
    cleaned = []
    first_active = None
    for index, row in enumerate(ordered, start=1):
        step = int(row["global_step"])
        if step in seen:
            raise ReplayError(f"seed {seed} has duplicate step {step}")
        seen.add(step)
        if step != index:
            raise ReplayError(f"seed {seed} steps are not 1..{max_steps}: got {step} at position {index}")
        if int(row["seed"]) != int(seed):
            raise ReplayError(f"seed {seed} row belongs to seed {row['seed']}")
        if require_batch_hash and n_train is not None:
            expected = expected_batch_hash(seed, step, n_train=n_train, batch_size=batch_size)
            if row["batch_hash"] != expected:
                raise ReplayError(
                    f"seed {seed} step {step} batch_hash mismatch: "
                    f"got {row['batch_hash']} expected {expected}"
                )
        if require_lr:
            want = expected_lr(step, max_steps=max_steps, peak_lr=peak_lr)
            if abs(float(row["learning_rate"]) - want) > 1e-18:
                raise ReplayError(
                    f"seed {seed} step {step} learning_rate {row['learning_rate']} != scheduler {want}"
                )
        if int(row["controller_active"]) and first_active is None:
            first_active = step
        if first_active is None and abs(float(row["beta_t"]) - BETA0) > 1e-15:
            raise ReplayError(
                f"seed {seed} step {step} beta_t={row['beta_t']} before activation, expected {BETA0}"
            )
        cleaned.append(dict(row))
    if combat_activation and int(seed) in COMBAT_FIRST_ACTIVE:
        want = COMBAT_FIRST_ACTIVE[int(seed)]
        if first_active != want:
            raise ReplayError(
                f"seed {seed} first active step {first_active} != expected {want}"
            )
    return cleaned


def _b_run_dir(replay_root: str, seed: int) -> str:
    return os.path.join(
        os.path.abspath(replay_root),
        f"hsteer_4b_batch24_lr1e6_dynamic_dpo_seed_{int(seed)}",
    )


def _c_run_dir(replay_root: str, seed: int) -> str:
    return os.path.join(
        os.path.abspath(replay_root),
        f"hsteer_4b_batch24_lr1e6_dynamic_normalized_dpo_seed_{int(seed)}",
    )


def _require_b_success(run_dir: str, seed: int) -> dict:
    config_path = os.path.join(run_dir, "config.json")
    log_path = os.path.join(run_dir, "train.log")
    csv_path = os.path.join(run_dir, "train_steps.csv")
    if not os.path.isfile(csv_path):
        raise ReplayError(f"missing B train_steps.csv for seed {seed}: {csv_path}")
    if not os.path.isfile(config_path):
        raise ReplayError(f"missing B config.json for seed {seed}: {config_path}")
    if not os.path.isfile(log_path):
        raise ReplayError(f"missing B train.log for seed {seed}: {log_path}")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    if str(config.get("role", "")).upper() != "B":
        raise ReplayError(f"seed {seed} replay source role is {config.get('role')!r}, expected B")
    if str(config.get("loss_mode", "")) != "dynamic_dpo":
        raise ReplayError(
            f"seed {seed} replay source loss_mode is {config.get('loss_mode')!r}, expected dynamic_dpo"
        )
    with open(log_path, encoding="utf-8") as handle:
        text = handle.read()
    if "Run status: SUCCESS" not in text:
        raise ReplayError(f"seed {seed} B train.log is not SUCCESS")
    return config


def _rows_from_b_csv(path: str, seed: int) -> List[dict]:
    raw_rows = _read_csv_rows(path)
    rows = []
    for raw in raw_rows:
        payload = dict(raw)
        payload.setdefault("seed", seed)
        if "global_step" not in payload and "step" in payload:
            payload["global_step"] = payload["step"]
        rows.append(_normalize_row(payload, source=path))
    return rows


def _compare_c_if_present(replay_root: str, seed: int, rows_b: Sequence[dict]) -> None:
    run_c = _c_run_dir(replay_root, seed)
    csv_c = os.path.join(run_c, "train_steps.csv")
    if not os.path.isfile(csv_c):
        return
    rows_c = _rows_from_b_csv(csv_c, seed)
    if len(rows_c) != len(rows_b):
        raise ReplayError(f"seed {seed} C schedule length {len(rows_c)} != B {len(rows_b)}")
    for left, right in zip(rows_b, rows_c):
        step = int(left["global_step"])
        if left["batch_hash"] != right["batch_hash"]:
            raise ReplayError(f"seed {seed} step {step} B/C batch_hash mismatch")
        if abs(float(left["beta_t"]) - float(right["beta_t"])) > 1e-15:
            raise ReplayError(f"seed {seed} step {step} B/C beta_t mismatch")
        if abs(float(left["learning_rate"]) - float(right["learning_rate"])) > 1e-18:
            raise ReplayError(f"seed {seed} step {step} B/C learning_rate mismatch")


def load_replay_root(
    replay_root: str,
    seeds: Sequence[int],
    *,
    max_steps: int = DEFAULT_STEPS,
    n_train: int = DEFAULT_N_TRAIN,
    batch_size: int = DEFAULT_BATCH,
    peak_lr: float = DEFAULT_LR,
    combat_activation: bool = True,
) -> Dict[int, dict]:
    schedules = {}
    for seed in seeds:
        run_dir = _b_run_dir(replay_root, seed)
        _require_b_success(run_dir, seed)
        rows = _rows_from_b_csv(os.path.join(run_dir, "train_steps.csv"), seed)
        cleaned = _validate_seed_rows(
            rows,
            seed=int(seed),
            max_steps=max_steps,
            n_train=n_train,
            batch_size=batch_size,
            peak_lr=peak_lr,
            require_batch_hash=True,
            require_lr=True,
            combat_activation=combat_activation,
        )
        _compare_c_if_present(replay_root, seed, cleaned)
        schedules[int(seed)] = {
            "seed": int(seed),
            "source": os.path.abspath(run_dir),
            "source_kind": "b_logs",
            "rows": cleaned,
            "sha256": canonical_seed_hash(cleaned),
        }
    return schedules


def load_replay_csv(
    path: str,
    seeds: Sequence[int],
    *,
    max_steps: int = DEFAULT_STEPS,
    n_train: int = DEFAULT_N_TRAIN,
    batch_size: int = DEFAULT_BATCH,
    peak_lr: float = DEFAULT_LR,
    combat_activation: bool = True,
    require_sha256: Optional[str] = None,
    require_n_rows: Optional[int] = None,
) -> Dict[int, dict]:
    path = os.path.abspath(path)
    if require_sha256:
        digest = file_sha256(path)
        if digest != str(require_sha256):
            raise ReplayError(f"replay CSV sha256 {digest} != {require_sha256}")
    raw_rows = _read_csv_rows(path)
    if raw_rows:
        header = tuple(raw_rows[0].keys())
        if header != REPLAY_CSV_HEADER:
            # DictReader preserves header order on CPython 3.7+.
            missing = [name for name in REPLAY_CSV_HEADER if name not in raw_rows[0]]
            if missing:
                raise ReplayError(f"{path} is missing columns {missing}")
    if require_n_rows is not None and len(raw_rows) != int(require_n_rows):
        raise ReplayError(f"{path} has {len(raw_rows)} data rows, expected {require_n_rows}")
    grouped: Dict[int, List[dict]] = {}
    for raw in raw_rows:
        row = _normalize_row(raw, source=path)
        grouped.setdefault(int(row["seed"]), []).append(row)
    schedules = {}
    for seed in seeds:
        if int(seed) not in grouped:
            raise ReplayError(f"replay CSV {path} has no rows for seed {seed}")
        cleaned = _validate_seed_rows(
            grouped[int(seed)],
            seed=int(seed),
            max_steps=max_steps,
            n_train=n_train,
            batch_size=batch_size,
            peak_lr=peak_lr,
            require_batch_hash=True,
            require_lr=True,
            combat_activation=combat_activation,
        )
        schedules[int(seed)] = {
            "seed": int(seed),
            "source": path,
            "source_kind": "csv",
            "rows": cleaned,
            "sha256": canonical_seed_hash(cleaned),
        }
    return schedules


def compare_schedules(left: Dict[int, dict], right: Dict[int, dict], seeds: Sequence[int]) -> None:
    for seed in seeds:
        rows_l = left[int(seed)]["rows"]
        rows_r = right[int(seed)]["rows"]
        if len(rows_l) != len(rows_r):
            raise ReplayError(f"seed {seed} schedule length mismatch")
        for a, b in zip(rows_l, rows_r):
            step = int(a["global_step"])
            if a["batch_hash"] != b["batch_hash"]:
                raise ReplayError(f"seed {seed} step {step} CSV/log batch_hash mismatch")
            if abs(float(a["beta_t"]) - float(b["beta_t"])) > 0.0:
                raise ReplayError(f"seed {seed} step {step} CSV/log beta_t mismatch")
            if abs(float(a["learning_rate"]) - float(b["learning_rate"])) > 0.0:
                raise ReplayError(f"seed {seed} step {step} CSV/log learning_rate mismatch")
            if int(a["controller_active"]) != int(b["controller_active"]):
                raise ReplayError(f"seed {seed} step {step} CSV/log controller_active mismatch")


def default_replay_root(repo_root: str) -> str:
    return os.path.join(repo_root, "checkpoints", "hsteer", "4b", "lsc_dpo_v1")


def resolve_replay(
    *,
    repo_root: str,
    seeds: Sequence[int],
    replay_root: Optional[str] = None,
    replay_csv: Optional[str] = None,
    max_steps: int = DEFAULT_STEPS,
    n_train: int = DEFAULT_N_TRAIN,
    batch_size: int = DEFAULT_BATCH,
    peak_lr: float = DEFAULT_LR,
    combat: bool = True,
    allow_missing: bool = False,
) -> Dict[int, dict]:
    """Load combat or test schedules. Missing combat data is an error."""
    csv_path = None if not replay_csv else os.path.abspath(replay_csv)
    root = os.path.abspath(replay_root) if replay_root else default_replay_root(repo_root)
    csv_ok = bool(csv_path and os.path.isfile(csv_path))
    root_ok = os.path.isdir(root) and all(
        os.path.isfile(os.path.join(_b_run_dir(root, seed), "train_steps.csv")) for seed in seeds
    )
    if not csv_ok and not root_ok:
        if allow_missing:
            raise ReplayError("replay is missing; synthetic fixtures must be passed explicitly")
        raise ReplayError(
            f"combat replay is missing: csv={csv_path!r} root={root!r}"
        )
    loaded_csv = None
    loaded_root = None
    if csv_ok:
        require_sha = None
        require_rows = None
        if combat and os.path.basename(csv_path) == "replay_B_43_46.csv":
            require_sha = COMBAT_REPLAY_SHA256
            require_rows = COMBAT_REPLAY_ROWS
        loaded_csv = load_replay_csv(
            csv_path,
            seeds,
            max_steps=max_steps,
            n_train=n_train,
            batch_size=batch_size,
            peak_lr=peak_lr,
            combat_activation=combat,
            require_sha256=require_sha,
            require_n_rows=require_rows,
        )
    if root_ok:
        loaded_root = load_replay_root(
            root,
            seeds,
            max_steps=max_steps,
            n_train=n_train,
            batch_size=batch_size,
            peak_lr=peak_lr,
            combat_activation=combat,
        )
    if loaded_csv is not None and loaded_root is not None:
        compare_schedules(loaded_csv, loaded_root, seeds)
        chosen = loaded_csv
        for seed in seeds:
            chosen[int(seed)]["source_kind"] = "csv+b_logs"
            chosen[int(seed)]["log_source"] = loaded_root[int(seed)]["source"]
        return chosen
    return loaded_csv if loaded_csv is not None else loaded_root


def schedule_step(schedule: dict, step: int) -> dict:
    rows = schedule["rows"]
    index = int(step) - 1
    if index < 0 or index >= len(rows):
        raise ReplayError(f"replay has no step {step}")
    row = rows[index]
    if int(row["global_step"]) != int(step):
        raise ReplayError(f"replay step {step} is stored as {row['global_step']}")
    return row


def synthetic_scale_schedule(
    seed: int,
    *,
    max_steps: int,
    n_train: int,
    batch_size: int,
    peak_lr: float,
    first_active: int,
    active_beta: float = 0.3,
    scheduler_horizon: Optional[int] = None,
) -> dict:
    """Local smoke schedule. Does not read or rewrite combat B logs."""
    horizon = int(max_steps if scheduler_horizon is None else scheduler_horizon)
    rows = []
    for step in range(1, int(max_steps) + 1):
        active = int(step >= int(first_active))
        beta = float(active_beta) if active else BETA0
        rows.append(
            {
                "seed": int(seed),
                "global_step": step,
                "batch_hash": expected_batch_hash(
                    seed, step, n_train=n_train, batch_size=batch_size
                ),
                "beta_t": beta,
                "learning_rate": expected_lr(step, max_steps=horizon, peak_lr=peak_lr),
                "controller_active": active,
            }
        )
    return {
        "seed": int(seed),
        "source": "synthetic_scale",
        "source_kind": "synthetic",
        "rows": rows,
        "sha256": canonical_seed_hash(rows),
    }
