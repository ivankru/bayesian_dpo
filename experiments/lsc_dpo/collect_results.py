# -*- coding: utf-8 -*-
"""Compare static pure DPO (A), Dynamic DPO (B), and Dynamic Normalized DPO (C)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SEEDS = (43, 44, 45, 46)
PRIMARY = "pair_nll_beta1_exact"
EXTRA = (
    "kl_per_token",
    "margin_mean",
    "pair_accuracy",
    "reference_adjusted_accuracy",
)
MAIN_STEPS = 500
MAIN_FULL_PAIRS = 1920
PREACT_ATOL = 1e-5
PREACT_RTOL = 1e-5


class CollectError(RuntimeError):
    """The finished-run summary refused an incomplete or inconsistent pair."""


def _read_csv(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _status(run_dir: str) -> str:
    log_path = os.path.join(run_dir, "train.log")
    if not os.path.isfile(log_path):
        return "missing"
    with open(log_path, encoding="utf-8") as handle:
        text = handle.read()
    if "Run status: SUCCESS" in text:
        return "success"
    if "Run status: FAIL" in text or "Traceback" in text:
        return "failed"
    return "incomplete"


def _load_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _full_row(run_dir: str, step: int = 500) -> Optional[dict]:
    rows = _read_csv(os.path.join(run_dir, "val_metrics.csv"))
    chosen = None
    for row in rows:
        if str(row.get("split")) == "full" and int(float(row.get("global_step", -1))) == int(step):
            chosen = row
    return chosen


def _num(row: Optional[dict], key: str) -> Optional[float]:
    if not row:
        return None
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def a_dir(root_a: str, seed: int) -> str:
    return os.path.join(
        root_a, f"hsteer_4b_batch24_lr1e6_pure_dpo_beta0_1_seed_{int(seed)}"
    )


def bc_dir(root_bc: str, role: str, seed: int) -> str:
    mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
    return os.path.join(
        root_bc, f"hsteer_4b_batch24_lr1e6_{mode}_seed_{int(seed)}"
    )


def _finite(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _close(left: float, right: float, atol: float = PREACT_ATOL, rtol: float = PREACT_RTOL) -> bool:
    return abs(left - right) <= (atol + rtol * max(abs(left), abs(right)))


def paired_summary(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    std = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": std}


def _require(condition: bool, message: str, errors: List[str]) -> None:
    if not condition:
        errors.append(message)


def _steps_index(rows: Sequence[dict], path: str, errors: List[str]) -> Dict[int, dict]:
    indexed = {}
    for row in rows:
        try:
            step = int(float(row.get("global_step", "")))
        except (TypeError, ValueError):
            errors.append(f"{path} has a non-integer global_step")
            continue
        if step in indexed:
            errors.append(f"{path} has duplicate step {step}")
        indexed[step] = row
    return indexed


def _check_config(path: str, *, role: str, seed: int, max_steps: int, errors: List[str]) -> Optional[dict]:
    cfg = _load_json(os.path.join(path, "config.json"))
    if cfg is None:
        errors.append(f"missing config.json in {path}")
        return None
    expected_mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
    checks = {
        "role": role,
        "seed": int(seed),
        "loss_mode": expected_mode,
        "batch_size": 24,
        "max_steps": int(max_steps),
        "lr": 1e-6,
        "beta0": 0.1,
        "sft_weight": 0.0,
    }
    for key, expected in checks.items():
        got = cfg.get(key)
        if key in ("lr", "beta0", "sft_weight"):
            if _finite(got) is None or abs(float(got) - float(expected)) > 1e-12:
                errors.append(f"{path} config {key}={got!r} expected {expected!r}")
        elif got != expected:
            errors.append(f"{path} config {key}={got!r} expected {expected!r}")
    return cfg


def _check_a_compatible(path: str, seed: int, errors: List[str]) -> Optional[dict]:
    cfg = _load_json(os.path.join(path, "config.json"))
    if cfg is None:
        errors.append(f"missing A config.json in {path}")
        return None
    if cfg.get("loss_mode") != "pure_dpo":
        errors.append(f"{path} A loss_mode={cfg.get('loss_mode')!r} is not pure_dpo")
    if int(cfg.get("seed", -1)) != int(seed):
        errors.append(f"{path} A seed mismatch")
    if _finite(cfg.get("beta")) is None or abs(float(cfg.get("beta")) - 0.1) > 1e-12:
        errors.append(f"{path} A beta={cfg.get('beta')!r} expected 0.1")
    if _finite(cfg.get("lr")) is None or abs(float(cfg.get("lr")) - 1e-6) > 1e-18:
        errors.append(f"{path} A lr mismatch")
    if int(cfg.get("batch_size", -1)) != 24:
        errors.append(f"{path} A batch_size mismatch")
    # Historical A configs kept the calibrated sft_weight, but pure_dpo used 0.
    return cfg


def _valid_diag(row: dict, key: str) -> Optional[float]:
    flag = row.get("comparison_valid", "1")
    if str(flag) in ("0", "0.0", ""):
        return None
    return _finite(row.get(key))


def inspect_pair(
    *,
    seed: int,
    dirs: Dict[str, str],
    max_steps: int,
    require_full: bool,
    monitor: bool,
) -> Tuple[dict, List[str]]:
    errors: List[str] = []
    statuses = {role: _status(path) for role, path in dirs.items()}
    steps_b = _read_csv(os.path.join(dirs["B"], "train_steps.csv"))
    steps_c = _read_csv(os.path.join(dirs["C"], "train_steps.csv"))
    if not monitor:
        _require(statuses["B"] == "success" and statuses["C"] == "success",
                 f"seed {seed} pair is not SUCCESS: B={statuses['B']} C={statuses['C']}", errors)
        _require(bool(steps_b), f"seed {seed} B is missing train_steps.csv", errors)
        _require(bool(steps_c), f"seed {seed} C is missing train_steps.csv", errors)
    idx_b = _steps_index(steps_b, dirs["B"], errors)
    idx_c = _steps_index(steps_c, dirs["C"], errors)
    expected = list(range(1, int(max_steps) + 1))
    if not monitor:
        _require(sorted(idx_b) == expected, f"seed {seed} B steps are not 1..{max_steps}", errors)
        _require(sorted(idx_c) == expected, f"seed {seed} C steps are not 1..{max_steps}", errors)
    cfg_b = _check_config(dirs["B"], role="B", seed=seed, max_steps=max_steps, errors=errors) if not monitor else _load_json(os.path.join(dirs["B"], "config.json"))
    cfg_c = _check_config(dirs["C"], role="C", seed=seed, max_steps=max_steps, errors=errors) if not monitor else _load_json(os.path.join(dirs["C"], "config.json"))
    cfg_a = _check_a_compatible(dirs["A"], seed, errors) if not monitor else _load_json(os.path.join(dirs["A"], "config.json"))

    first_activation = None
    beta_values = []
    pre_margin = []
    pre_dpo = []
    pre_grad = []
    viol_margin, viol_dpo, viol_grad = [], [], []
    invalid_margin, invalid_dpo, invalid_grad = [], [], []
    for step in expected:
        row_b = idx_b.get(step)
        row_c = idx_c.get(step)
        if row_b is None or row_c is None:
            continue
        beta_b = _finite(row_b.get("beta_t"))
        beta_c = _finite(row_c.get("beta_t"))
        lr_b = _finite(row_b.get("learning_rate"))
        lr_c = _finite(row_c.get("learning_rate"))
        if beta_b is None or beta_c is None or abs(beta_b - beta_c) > 1e-12:
            errors.append(f"seed {seed} step {step} beta mismatch")
        if lr_b is None or lr_c is None or abs(lr_b - lr_c) > 1e-18:
            errors.append(f"seed {seed} step {step} lr mismatch")
        hash_b = row_b.get("batch_hash")
        hash_c = row_c.get("batch_hash")
        if hash_b and hash_c and hash_b != hash_c:
            errors.append(f"seed {seed} step {step} batch_hash mismatch")
        if not monitor and (not hash_b or not hash_c):
            errors.append(f"seed {seed} step {step} missing batch_hash")
        active = int(float(row_b.get("controller_active", 0) or 0))
        if first_activation is None and active:
            first_activation = step
        if beta_b is not None:
            beta_values.append(beta_b)
        if first_activation is None:
            for key, bucket, viol, invalid in (
                ("own_reference_adjusted_margin", pre_margin, viol_margin, invalid_margin),
                ("standard_dpo_loss", pre_dpo, viol_dpo, invalid_dpo),
                ("gradient_norm", pre_grad, viol_grad, invalid_grad),
            ):
                left = _finite(row_b.get(key, row_b.get("reference_adjusted_margin") if key.startswith("own_") else None))
                right = _finite(row_c.get(key, row_c.get("reference_adjusted_margin") if key.startswith("own_") else None))
                if left is None or right is None:
                    invalid.append(step)
                    errors.append(f"seed {seed} step {step} pre-activation {key} is invalid")
                    continue
                delta = abs(left - right)
                bucket.append((step, delta))
                if not _close(left, right):
                    viol.append(step)
                    errors.append(f"seed {seed} step {step} pre-activation {key} diverged")

    metrics = {role: _full_row(path, max_steps) for role, path in dirs.items()}
    if require_full and not monitor:
        for role in ("A", "B", "C"):
            row = metrics[role]
            if row is None:
                errors.append(f"seed {seed} {role} missing full validation at step {max_steps}")
                continue
            n_pairs = _finite(row.get("n_pairs"))
            exact = _finite(row.get(PRIMARY))
            if n_pairs != MAIN_FULL_PAIRS:
                errors.append(f"seed {seed} {role} full n_pairs={n_pairs} expected {MAIN_FULL_PAIRS}")
            if exact is None:
                errors.append(f"seed {seed} {role} pair_nll_beta1_exact is missing or non-finite")

    diag = {"before": {}, "after": {}}
    for phase, predicate in (
        ("before", lambda step: first_activation is None or step < first_activation),
        ("after", lambda step: first_activation is not None and step >= first_activation),
    ):
        for key in ("Q", "cosine_uB_uN", "sign_flip_fraction", "relative_error"):
            values = []
            for step, row in idx_b.items():
                if not predicate(step):
                    continue
                value = _valid_diag(row, key)
                if value is not None:
                    values.append(value)
            diag[phase][key] = paired_summary(values)

    row = {
        "seed": seed,
        "status_A": statuses["A"],
        "status_B": statuses["B"],
        "status_C": statuses["C"],
        "first_activation_step": first_activation,
        "activation_absent": first_activation is None,
        "beta_min": min(beta_values) if beta_values else None,
        "beta_max": max(beta_values) if beta_values else None,
        "pre_activation_max_abs_margin": max((item[1] for item in pre_margin), default=0.0),
        "pre_activation_max_abs_dpo": max((item[1] for item in pre_dpo), default=0.0),
        "pre_activation_max_abs_grad": max((item[1] for item in pre_grad), default=0.0),
        "pre_activation_mean_abs_margin": (
            sum(item[1] for item in pre_margin) / len(pre_margin) if pre_margin else 0.0
        ),
        "pre_activation_mean_abs_dpo": (
            sum(item[1] for item in pre_dpo) / len(pre_dpo) if pre_dpo else 0.0
        ),
        "pre_activation_mean_abs_grad": (
            sum(item[1] for item in pre_grad) / len(pre_grad) if pre_grad else 0.0
        ),
        "pre_activation_violations_margin": len(viol_margin),
        "pre_activation_violations_dpo": len(viol_dpo),
        "pre_activation_violations_grad": len(viol_grad),
        "pre_activation_first_violation_margin": viol_margin[0] if viol_margin else None,
        "pre_activation_first_violation_dpo": viol_dpo[0] if viol_dpo else None,
        "pre_activation_first_violation_grad": viol_grad[0] if viol_grad else None,
        "pre_activation_invalid_margin": invalid_margin,
        "pre_activation_invalid_dpo": invalid_dpo,
        "pre_activation_invalid_grad": invalid_grad,
        "diagnostics_B": diag,
        "monitor": bool(monitor),
        "n_steps_B": len(idx_b),
        "n_steps_C": len(idx_c),
        "config_A_sft_weight_recorded": None if cfg_a is None else cfg_a.get("sft_weight"),
        "config_A_sft_weight_effective": 0.0,
    }
    for role in ("A", "B", "C"):
        row[f"{PRIMARY}_{role}"] = _num(metrics[role], PRIMARY)
        for metric in EXTRA:
            row[f"{metric}_{role}"] = _num(metrics[role], metric)
    for metric in (PRIMARY,) + EXTRA:
        a = _num(metrics["A"], metric)
        b = _num(metrics["B"], metric)
        c = _num(metrics["C"], metric)
        row[f"{metric}_C-B"] = None if c is None or b is None else c - b
        row[f"{metric}_B-A"] = None if b is None or a is None else b - a
        row[f"{metric}_C-A"] = None if c is None or a is None else c - a
    if cfg_b and cfg_c and cfg_b.get("train_order_sha256") and cfg_c.get("train_order_sha256"):
        if cfg_b.get("train_order_sha256") != cfg_c.get("train_order_sha256"):
            errors.append(f"seed {seed} B/C train_order hashes differ")
    return row, errors


def collect(args) -> dict:
    per_seed = []
    errors: List[str] = []
    diffs = {name: [] for name in ("C-B", "B-A", "C-A")}
    extra_diffs = {metric: {name: [] for name in ("C-B", "B-A", "C-A")} for metric in EXTRA}
    monitor = bool(getattr(args, "monitor", False))
    diagnostic = bool(getattr(args, "diagnostic", False))
    require_full = int(args.step) >= MAIN_STEPS and int(getattr(args, "max_steps", MAIN_STEPS)) >= MAIN_STEPS
    for seed in SEEDS:
        dirs = {
            "A": a_dir(args.root_a, seed),
            "B": bc_dir(args.root_bc, "B", seed),
            "C": bc_dir(args.root_bc, "C", seed),
        }
        row, pair_errors = inspect_pair(
            seed=seed,
            dirs=dirs,
            max_steps=int(getattr(args, "max_steps", args.step)),
            require_full=require_full,
            monitor=monitor,
        )
        per_seed.append(row)
        errors.extend(pair_errors)
        for metric, bucket in [(PRIMARY, diffs)] + [(m, extra_diffs[m]) for m in EXTRA]:
            for name in ("C-B", "B-A", "C-A"):
                value = row.get(f"{metric}_{name}")
                if value is not None:
                    bucket[name].append(value)
    summary = {
        "primary": PRIMARY,
        "monitor": monitor,
        "diagnostic": diagnostic,
        "ok": not errors,
        "errors": errors,
        "per_seed": per_seed,
        "paired": {},
    }
    for name, values in diffs.items():
        summary["paired"][f"{PRIMARY}_{name}"] = paired_summary(values)
        summary["paired"][f"{PRIMARY}_{name}"]["per_seed"] = [
            row.get(f"{PRIMARY}_{name}") for row in per_seed
        ]
    for metric in EXTRA:
        for name, values in extra_diffs[metric].items():
            summary["paired"][f"{metric}_{name}"] = paired_summary(values)
            summary["paired"][f"{metric}_{name}"]["per_seed"] = [
                row.get(f"{metric}_{name}") for row in per_seed
            ]
    if errors and not monitor and not diagnostic:
        raise CollectError("final summary rejected the runs:\n" + "\n".join(errors))
    if diagnostic:
        summary["report_kind"] = "diagnostic"
        summary["ok"] = False if errors else True
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root-a",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling_v2",
    )
    parser.add_argument(
        "--root-bc",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/lsc_dpo_v1",
    )
    parser.add_argument("--step", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Print a marked diagnostic report even when the strict summary would reject.",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    try:
        summary = collect(args)
    except CollectError as exc:
        print(str(exc))
        raise SystemExit(1)
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
