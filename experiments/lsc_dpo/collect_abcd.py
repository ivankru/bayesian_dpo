# -*- coding: utf-8 -*-
"""Validate and summarize the A/B/C/D dynamic-beta experiment."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.lsc_abcd_loss import expected_inside_and_multiplier, expected_total_loss

PROTOCOL = "lsc_abcd_strict_v1"
ROLES = ("A", "B", "C", "D")
SEEDS = (43, 44, 45, 46)
PRIMARY = "pair_nll_beta1_exact"
EXTRA = (
    "kl_per_token",
    "margin_mean",
    "pair_accuracy",
    "reference_adjusted_accuracy",
    "chosen_nll_per_token",
    "rejected_nll_per_token",
)
MAIN_STEPS = 500
MAIN_FULL_PAIRS = 1920
BETA0 = 0.1
LOSS_ATOL = 2e-5
LOSS_RTOL = 2e-5
PREFIX_ATOL = 1e-5
PREFIX_RTOL = 1e-5
REQUIRED_STEP_FIELDS = (
    "global_step",
    "seed",
    "role",
    "protocol",
    "attempt_id",
    "learning_rate",
    "beta_prev",
    "beta_t",
    "beta_inside",
    "loss_multiplier",
    "controller_active",
    "controller_signal",
    "own_reference_adjusted_margin",
    "controller_reference_adjusted_margin",
    "standard_dpo_loss",
    "total_loss",
    "gradient_norm",
    "adaptive_update_norm",
    "batch_hash",
    "rng_sha256",
    "train_order_sha256",
)
REQUIRED_CONFIG_FIELDS = (
    "protocol",
    "determinism_mode",
    "role",
    "seed",
    "model",
    "lr",
    "batch_size",
    "max_steps",
    "beta0",
    "tau_start",
    "sft_weight",
    "experiment_id",
)


class CollectError(RuntimeError):
    """The finished ABCD summary refused an incomplete or inconsistent quartet."""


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


def _finite(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _close(left: float, right: float, atol: float = PREFIX_ATOL, rtol: float = PREFIX_RTOL) -> bool:
    return abs(left - right) <= (atol + rtol * max(abs(left), abs(right)))


def _present(row: dict, field: str) -> bool:
    if field not in row:
        return False
    value = row.get(field)
    return value is not None and str(value) != ""


def paired_summary(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    std = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": std}


def role_dir(root: str, seed: int, role: str) -> str:
    return os.path.join(root, f"seed_{int(seed)}", role)


def _full_row(run_dir: str, step: int) -> Optional[dict]:
    chosen = None
    for row in _read_csv(os.path.join(run_dir, "val_metrics.csv")):
        if str(row.get("split")) == "full" and int(float(row.get("global_step", -1))) == int(step):
            chosen = row
    return chosen


def _metrics_from_run(run_dir: str) -> dict:
    full = _full_row(run_dir, 500)
    start = _full_row(run_dir, 0)
    out = {PRIMARY: _finite(None if full is None else full.get(PRIMARY))}
    for key in EXTRA:
        out[key] = _finite(None if full is None else full.get(key))
    chosen0 = _finite(None if start is None else start.get("chosen_nll_per_token"))
    chosen500 = _finite(None if full is None else full.get("chosen_nll_per_token"))
    out["G"] = None if chosen0 is None or chosen500 is None else chosen0 - chosen500
    ref_acc = out.get("reference_adjusted_accuracy")
    out["P_plus"] = None if ref_acc is None else 100.0 * ref_acc
    out["n_pairs"] = _finite(None if full is None else full.get("n_pairs"))
    return out


def _index_steps(path: str, errors: List[str], expected_steps: int) -> Dict[int, dict]:
    indexed = {}
    for row in _read_csv(os.path.join(path, "train_steps.csv")):
        try:
            step = int(float(row.get("global_step", "")))
        except (TypeError, ValueError):
            errors.append(f"{path} has a non-integer step")
            continue
        if step in indexed:
            errors.append(f"{path} duplicate step {step}")
        indexed[step] = row
        for field in REQUIRED_STEP_FIELDS:
            if not _present(row, field):
                errors.append(f"{path} step {step} missing required field {field}")
    if sorted(indexed) != list(range(1, expected_steps + 1)):
        errors.append(f"{path} steps are not unique 1..{expected_steps}")
    return indexed


def _check_role(
    path: str,
    *,
    role: str,
    seed: int,
    experiment_id: str,
    expected_steps: int,
    require_full_val: bool,
    errors: List[str],
) -> Optional[dict]:
    cfg = _load_json(os.path.join(path, "config.json"))
    if cfg is None:
        errors.append(f"missing config.json in {path}")
        return None
    for field in REQUIRED_CONFIG_FIELDS:
        if field not in cfg or cfg.get(field) in (None, ""):
            errors.append(f"{path} missing required config field {field}")
    if cfg.get("protocol") != PROTOCOL:
        errors.append(f"{path} protocol={cfg.get('protocol')!r} expected {PROTOCOL}")
    if cfg.get("determinism_mode") != "strict":
        errors.append(f"{path} determinism_mode={cfg.get('determinism_mode')!r} expected strict")
    if cfg.get("role") != role:
        errors.append(f"{path} role={cfg.get('role')!r} expected {role}")
    if int(cfg.get("seed", -1)) != int(seed):
        errors.append(f"{path} seed mismatch")
    if str(cfg.get("experiment_id") or "") != str(experiment_id):
        errors.append(f"{path} experiment_id mismatch")
    if cfg.get("model") != "Qwen/Qwen3-4B-Instruct-2507":
        errors.append(f"{path} model={cfg.get('model')!r} expected Qwen/Qwen3-4B-Instruct-2507")
    if int(cfg.get("max_steps", -1)) != MAIN_STEPS and expected_steps == MAIN_STEPS:
        errors.append(f"{path} max_steps mismatch")
    if _finite(cfg.get("sft_weight")) is None or abs(float(cfg.get("sft_weight"))) > 1e-15:
        errors.append(f"{path} sft_weight is not 0")
    if abs(float(cfg.get("beta0", -1)) - BETA0) > 1e-15:
        errors.append(f"{path} beta0 mismatch")
    steps = _index_steps(path, errors, expected_steps)
    if _status(path) != "success":
        errors.append(f"{path} is not SUCCESS")
    if require_full_val:
        start = _full_row(path, 0)
        end = _full_row(path, 500)
        if start is None or _finite(start.get("n_pairs")) != MAIN_FULL_PAIRS:
            errors.append(f"{path} missing full validation on 1920 pairs at step 0")
        if end is None or _finite(end.get("n_pairs")) != MAIN_FULL_PAIRS:
            errors.append(f"{path} missing full validation on 1920 pairs at step 500")
        if end is not None and _finite(end.get(PRIMARY)) is None:
            errors.append(f"{path} pair_nll_beta1_exact missing")
    return {"config": cfg, "steps": steps, "metrics": _metrics_from_run(path)}


def inspect_quartet(
    root: str,
    seed: int,
    *,
    experiment_id: str,
    expected_steps: int = MAIN_STEPS,
    require_full_val: bool = True,
) -> Tuple[dict, List[str]]:
    errors: List[str] = []
    runs = {}
    for role in ROLES:
        path = role_dir(root, seed, role)
        if not os.path.isdir(path):
            errors.append(f"missing role directory {path}")
            continue
        runs[role] = _check_role(
            path,
            role=role,
            seed=seed,
            experiment_id=experiment_id,
            expected_steps=expected_steps,
            require_full_val=require_full_val,
            errors=errors,
        )
    first_change = None
    betas = []
    q_before, q_after, q_boundary = [], [], []
    if all(runs.get(role) for role in ROLES):
        configs = [runs[role]["config"] for role in ROLES]
        for key in ("model", "lr", "batch_size", "max_steps", "beta0", "tau_start", "train_order_sha256"):
            values = [cfg.get(key) for cfg in configs]
            if any(value in (None, "") for value in values):
                errors.append(f"seed {seed} missing config {key} on at least one role")
            elif len({json.dumps(value, sort_keys=True) for value in values}) != 1:
                errors.append(f"seed {seed} config {key} differs across roles")
        for step in range(1, expected_steps + 1):
            rows = {role: runs[role]["steps"].get(step) for role in ROLES}
            if any(row is None for row in rows.values()):
                continue
            hashes = [rows[role].get("batch_hash") for role in ROLES]
            if any(not item for item in hashes) or len(set(hashes)) != 1:
                errors.append(f"seed {seed} step {step} batch_hash mismatch or missing")
            lrs = [_finite(rows[role].get("learning_rate")) for role in ROLES]
            if any(item is None for item in lrs) or max(lrs) - min(lrs) > 1e-18:
                errors.append(f"seed {seed} step {step} learning_rate mismatch")
            rngs = [rows[role].get("rng_sha256") for role in ROLES]
            if any(not item for item in rngs) or len(set(rngs)) != 1:
                errors.append(f"seed {seed} step {step} rng_sha256 mismatch or missing")
            beta_vals = [_finite(rows[role].get("beta_t")) for role in ROLES]
            if any(item is None for item in beta_vals) or len({round(item, 15) for item in beta_vals}) != 1:
                errors.append(f"seed {seed} step {step} beta_t mismatch or missing")
                continue
            beta_t = float(beta_vals[0])
            betas.append(beta_t)
            if first_change is None and abs(beta_t - BETA0) > 0.0:
                first_change = step
            for role in ROLES:
                inside = _finite(rows[role].get("beta_inside"))
                mult = _finite(rows[role].get("loss_multiplier"))
                raw = _finite(rows[role].get("standard_dpo_loss"))
                total = _finite(rows[role].get("total_loss"))
                exp_inside, exp_mult = expected_inside_and_multiplier(role, beta_t, BETA0)
                if inside is None or abs(inside - exp_inside) > 1e-12:
                    errors.append(
                        f"seed {seed} step {step} role {role} beta_inside={inside} expected {exp_inside}"
                    )
                if mult is None or abs(mult - exp_mult) > 1e-12:
                    errors.append(
                        f"seed {seed} step {step} role {role} loss_multiplier={mult} expected {exp_mult}"
                    )
                if raw is None or total is None:
                    errors.append(f"seed {seed} step {step} role {role} loss fields missing")
                else:
                    expect = expected_total_loss(role, raw, beta_t, BETA0)
                    if not _close(total, expect, LOSS_ATOL, LOSS_RTOL):
                        errors.append(
                            f"seed {seed} step {step} role {role} total_loss={total} expected {expect}"
                        )
            prefix = first_change is None or step <= first_change
            if prefix:
                margins = [_finite(rows[role].get("own_reference_adjusted_margin")) for role in ROLES]
                raws = [_finite(rows[role].get("standard_dpo_loss")) for role in ROLES]
                grads = [_finite(rows[role].get("gradient_norm")) for role in ROLES]
                if any(item is None for item in margins + raws + grads):
                    errors.append(f"seed {seed} step {step} prefix metrics missing")
                else:
                    if max(margins) - min(margins) > PREFIX_ATOL + PREFIX_RTOL * max(abs(x) for x in margins):
                        errors.append(f"seed {seed} step {step} prefix margin mismatch")
                    # A/D share L(beta0); B/C share L(beta_t). At beta0 all four match.
                    if abs(beta_t - BETA0) <= 0.0:
                        if max(raws) - min(raws) > PREFIX_ATOL + PREFIX_RTOL * max(abs(x) for x in raws):
                            errors.append(f"seed {seed} step {step} prefix standard_dpo_loss mismatch")
                        if max(grads) - min(grads) > PREFIX_ATOL + PREFIX_RTOL * max(abs(x) for x in grads):
                            errors.append(f"seed {seed} step {step} prefix gradient_norm mismatch")
                    else:
                        if not _close(raws[0], raws[3]):
                            errors.append(f"seed {seed} step {step} first-active raw A/D mismatch")
                        if not _close(raws[1], raws[2]):
                            errors.append(f"seed {seed} step {step} first-active raw B/C mismatch")
            if role_q := _finite(rows["B"].get("Q")):
                if first_change is None:
                    q_before.append(role_q)
                elif step == first_change:
                    q_boundary.append(role_q)
                else:
                    q_after.append(role_q)
    intervention = bool(betas) and any(abs(item - BETA0) > 0.0 for item in betas)
    metrics = {role: None if not runs.get(role) else runs[role]["metrics"] for role in ROLES}
    row = {
        "seed": seed,
        "activation_step": first_change,
        "intervention": intervention,
        "beta_min": min(betas) if betas else None,
        "beta_max": max(betas) if betas else None,
        "beta_final": betas[-1] if betas else None,
        "Q_before_mean": float(np.mean(q_before)) if q_before else None,
        "Q_after_mean": float(np.mean(q_after)) if q_after else None,
        "Q_boundary": q_boundary[0] if q_boundary else None,
        "metrics": metrics,
        "valid": not errors,
    }
    if not intervention and betas:
        row["no_intervention"] = True
    for metric in (PRIMARY, "G", "P_plus") + EXTRA:
        values = {
            role: None if metrics[role] is None else metrics[role].get(metric) for role in ROLES
        }
        if any(values[role] is None for role in ROLES):
            continue
        row[f"{metric}_B-A"] = values["B"] - values["A"]
        row[f"{metric}_C-A"] = values["C"] - values["A"]
        row[f"{metric}_D-A"] = values["D"] - values["A"]
        row[f"{metric}_B-C"] = values["B"] - values["C"]
        row[f"{metric}_interaction"] = (values["B"] - values["C"]) - (values["D"] - values["A"])
    return row, errors


def collect(
    root: str,
    *,
    experiment_id: str,
    seeds: Sequence[int] = SEEDS,
    expected_steps: int = MAIN_STEPS,
    require_full_val: bool = True,
) -> dict:
    rows = []
    errors = []
    for seed in seeds:
        row, seed_errors = inspect_quartet(
            root,
            seed,
            experiment_id=experiment_id,
            expected_steps=expected_steps,
            require_full_val=require_full_val,
        )
        if seed_errors:
            errors.extend(seed_errors)
            row["valid"] = False
        rows.append(row)
    valid_rows = [row for row in rows if row.get("valid")]
    summary = {"protocol": PROTOCOL, "experiment_id": experiment_id, "seeds": list(seeds)}
    if errors:
        summary["ok"] = False
        summary["errors"] = errors
        summary["rows"] = rows
        return summary
    summary["ok"] = True
    summary["rows"] = rows
    metrics_out = {}
    for metric in (PRIMARY, "G", "P_plus") + EXTRA:
        per_seed = {}
        values = []
        diffs = {name: [] for name in ("B-A", "C-A", "D-A", "B-C", "interaction")}
        for row in valid_rows:
            seed = row["seed"]
            per_seed[str(seed)] = {
                role: row["metrics"][role].get(metric) for role in ROLES
            }
            values.append(per_seed[str(seed)])
            for name in diffs:
                diffs[name].append(row.get(f"{metric}_{name}"))
        metrics_out[metric] = {
            "per_seed": per_seed,
            "role_mean_std": {
                role: paired_summary(
                    [item[role] for item in values if item[role] is not None]
                )
                for role in ROLES
            },
            "paired": {
                name: paired_summary([item for item in diffs[name] if item is not None])
                for name in diffs
            },
        }
    summary["metrics"] = metrics_out
    summary["Q"] = {
        str(row["seed"]): {
            "before": row.get("Q_before_mean"),
            "after": row.get("Q_after_mean"),
            "boundary": row.get("Q_boundary"),
            "activation_step": row.get("activation_step"),
            "intervention": row.get("intervention"),
        }
        for row in valid_rows
    }
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--seeds", default="43,44,45,46")
    parser.add_argument("--expected-steps", type=int, default=MAIN_STEPS)
    parser.add_argument("--allow-partial-wave", action="store_true")
    parser.add_argument("--skip-full-val", action="store_true")
    args = parser.parse_args(argv)
    seeds = tuple(int(item) for item in str(args.seeds).split(",") if item)
    if not args.allow_partial_wave and tuple(seeds) not in ((43, 44), (45, 46), SEEDS, (43, 44, 45, 46)):
        if set(seeds) - set(SEEDS):
            raise SystemExit(f"unexpected seeds {seeds}")
    report = collect(
        args.root,
        experiment_id=args.experiment_id,
        seeds=seeds,
        expected_steps=int(args.expected_steps),
        require_full_val=not args.skip_full_val,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
