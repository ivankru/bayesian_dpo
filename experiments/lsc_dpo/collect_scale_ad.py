# -*- coding: utf-8 -*-
"""Offline summary for A_new/D, with a separate A_old/B/C comparison."""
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
    """The finished A/D summary refused an incomplete or inconsistent pair."""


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


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= (PREACT_ATOL + PREACT_RTOL * max(abs(left), abs(right)))


def paired_summary(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    std = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": std}


def ad_dir(root: str, seed: int, worker: str) -> str:
    return os.path.join(root, f"seed_{int(seed)}", worker)


def a_old_dir(root_a: str, seed: int) -> str:
    return os.path.join(root_a, f"hsteer_4b_batch24_lr1e6_pure_dpo_beta0_1_seed_{int(seed)}")


def bc_dir(root_bc: str, role: str, seed: int) -> str:
    mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
    return os.path.join(root_bc, f"hsteer_4b_batch24_lr1e6_{mode}_seed_{int(seed)}")


def _full_row(run_dir: str, step: int = 500) -> Optional[dict]:
    chosen = None
    for row in _read_csv(os.path.join(run_dir, "val_metrics.csv")):
        if str(row.get("split")) == "full" and int(float(row.get("global_step", -1))) == int(step):
            chosen = row
    return chosen


def _step0_full(run_dir: str) -> Optional[dict]:
    chosen = None
    for row in _read_csv(os.path.join(run_dir, "val_metrics.csv")):
        if str(row.get("split")) == "full" and int(float(row.get("global_step", -1))) == 0:
            chosen = row
    return chosen


def _metrics_from_run(run_dir: str) -> dict:
    full = _full_row(run_dir, 500)
    start = _step0_full(run_dir)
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


def _check_ad_run(path: str, *, role: str, seed: int, errors: List[str]) -> Optional[dict]:
    cfg = _load_json(os.path.join(path, "config.json"))
    if cfg is None:
        errors.append(f"missing config.json in {path}")
        return None
    expected_mode = "static_dpo" if role == "A" else "scale_only_dpo"
    if cfg.get("role") != role:
        errors.append(f"{path} role={cfg.get('role')!r} expected {role}")
    if "protocol" not in cfg or not cfg.get("protocol"):
        errors.append(f"{path} missing required config field protocol")
    saved_mode = (cfg.get("determinism") or {}).get("determinism_mode") or cfg.get("determinism_mode")
    if not saved_mode:
        errors.append(f"{path} missing required config field determinism_mode")
    if cfg.get("loss_mode") != expected_mode:
        errors.append(f"{path} loss_mode={cfg.get('loss_mode')!r} expected {expected_mode}")
    if int(cfg.get("seed", -1)) != int(seed):
        errors.append(f"{path} seed mismatch")
    if int(cfg.get("max_steps", -1)) != 500:
        errors.append(f"{path} max_steps mismatch")
    if _finite(cfg.get("sft_weight")) not in (0.0,):
        if _finite(cfg.get("sft_weight")) is None or abs(float(cfg.get("sft_weight"))) > 1e-15:
            errors.append(f"{path} sft_weight is not 0")
    steps = _read_csv(os.path.join(path, "train_steps.csv"))
    indexed = {}
    for row in steps:
        try:
            step = int(float(row.get("global_step", "")))
        except (TypeError, ValueError):
            errors.append(f"{path} has a non-integer step")
            continue
        if step in indexed:
            errors.append(f"{path} duplicate step {step}")
        indexed[step] = row
    if sorted(indexed) != list(range(1, 501)):
        errors.append(f"{path} steps are not unique 1..500")
    if _status(path) != "success":
        errors.append(f"{path} is not SUCCESS")
    full = _full_row(path, 500)
    if full is None or _finite(full.get("n_pairs")) != MAIN_FULL_PAIRS:
        errors.append(f"{path} missing full validation on 1920 pairs at step 500")
    if full is not None and _finite(full.get(PRIMARY)) is None:
        errors.append(f"{path} pair_nll_beta1_exact missing")
    return {"config": cfg, "steps": indexed, "metrics": _metrics_from_run(path)}


def inspect_ad_pair(root: str, seed: int) -> Tuple[dict, List[str]]:
    errors: List[str] = []
    dirs = {"A": ad_dir(root, seed, "A"), "D": ad_dir(root, seed, "D")}
    left = _check_ad_run(dirs["A"], role="A", seed=seed, errors=errors)
    right = _check_ad_run(dirs["D"], role="D", seed=seed, errors=errors)
    first_activation = None
    pre = {key: [] for key in ("margin", "dpo", "grad")}
    viol = {key: [] for key in ("margin", "dpo", "grad")}
    if left and right:
        proto_a = left["config"].get("protocol")
        proto_d = right["config"].get("protocol")
        mode_a = (left["config"].get("determinism") or {}).get("determinism_mode") or left["config"].get("determinism_mode")
        mode_d = (right["config"].get("determinism") or {}).get("determinism_mode") or right["config"].get("determinism_mode")
        if not proto_a or not proto_d:
            errors.append(f"seed {seed} protocol missing on A or D")
        elif proto_a != proto_d:
            errors.append(f"seed {seed} protocol mismatch A={proto_a} D={proto_d}")
        if not mode_a or not mode_d:
            errors.append(f"seed {seed} determinism_mode missing on A or D")
        elif mode_a != mode_d:
            errors.append(f"seed {seed} determinism_mode mismatch A={mode_a} D={mode_d}")
        for step in range(1, 501):
            row_a = left["steps"].get(step)
            row_d = right["steps"].get(step)
            if row_a is None or row_d is None:
                continue
            if not row_a.get("batch_hash") or not row_d.get("batch_hash"):
                errors.append(f"seed {seed} step {step} A/D batch_hash missing")
            elif row_a.get("batch_hash") != row_d.get("batch_hash"):
                errors.append(f"seed {seed} step {step} A/D batch_hash mismatch")
            if not row_a.get("rng_sha256") or not row_d.get("rng_sha256"):
                errors.append(f"seed {seed} step {step} A/D rng_sha256 missing")
            elif row_a.get("rng_sha256") != row_d.get("rng_sha256"):
                errors.append(f"seed {seed} step {step} A/D rng_sha256 mismatch")
            beta_a = _finite(row_a.get("beta_replay"))
            beta_d = _finite(row_d.get("beta_replay"))
            if beta_a is None or beta_d is None:
                errors.append(f"seed {seed} step {step} A/D beta_replay missing")
            elif abs(beta_a - beta_d) > 1e-15:
                errors.append(f"seed {seed} step {step} A/D beta_replay mismatch")
            inside_a = _finite(row_a.get("beta_inside"))
            inside_d = _finite(row_d.get("beta_inside"))
            if inside_a is None or inside_d is None:
                errors.append(f"seed {seed} step {step} A/D beta_inside missing")
            elif abs(inside_a - 0.1) > 1e-15 or abs(inside_d - 0.1) > 1e-15:
                errors.append(f"seed {seed} step {step} A/D beta_inside is not beta0")
            mult_a = _finite(row_a.get("loss_multiplier"))
            mult_d = _finite(row_d.get("loss_multiplier"))
            if mult_a is None or abs(mult_a - 1.0) > 1e-12:
                errors.append(f"seed {seed} step {step} A loss_multiplier is not 1")
            if beta_d is not None:
                expect_d = beta_d / 0.1
                if mult_d is None or abs(mult_d - expect_d) > 1e-12:
                    errors.append(f"seed {seed} step {step} D loss_multiplier={mult_d} expected {expect_d}")
            lr_a = _finite(row_a.get("learning_rate"))
            lr_d = _finite(row_d.get("learning_rate"))
            if lr_a is None or lr_d is None or abs(lr_a - lr_d) > 1e-18:
                errors.append(f"seed {seed} step {step} A/D lr mismatch")
            active = int(float(row_a.get("controller_active", 0) or 0))
            if first_activation is None and active:
                first_activation = step
                margin_a = _finite(row_a.get("own_reference_adjusted_margin"))
                margin_d = _finite(row_d.get("own_reference_adjusted_margin"))
                if margin_a is None or margin_d is None:
                    errors.append(f"seed {seed} step {step} first-active margin missing")
                elif not _close(margin_a, margin_d):
                    errors.append(f"seed {seed} step {step} first-active margin mismatch")
            if first_activation is None:
                for key, field in (
                    ("margin", "own_reference_adjusted_margin"),
                    ("dpo", "standard_dpo_loss"),
                    ("grad", "gradient_norm"),
                ):
                    lv = _finite(row_a.get(field))
                    rv = _finite(row_d.get(field))
                    if lv is None or rv is None:
                        errors.append(f"seed {seed} step {step} pre-activation {key} invalid")
                        continue
                    pre[key].append(abs(lv - rv))
                    if not _close(lv, rv):
                        viol[key].append(step)
                        errors.append(f"seed {seed} step {step} pre-activation {key} diverged")
                if row_a.get("lora_sha256") and row_d.get("lora_sha256"):
                    if row_a.get("lora_sha256") != row_d.get("lora_sha256"):
                        errors.append(f"seed {seed} step {step} pre-activation lora hash mismatch")
    metrics = {
        "A": None if left is None else left["metrics"],
        "D": None if right is None else right["metrics"],
    }
    row = {
        "seed": seed,
        "first_activation_step": first_activation,
        "pre_activation_max_abs_margin": max(pre["margin"]) if pre["margin"] else 0.0,
        "pre_activation_max_abs_dpo": max(pre["dpo"]) if pre["dpo"] else 0.0,
        "pre_activation_max_abs_grad": max(pre["grad"]) if pre["grad"] else 0.0,
        "pre_activation_mean_abs_margin": (
            sum(pre["margin"]) / len(pre["margin"]) if pre["margin"] else 0.0
        ),
        "pre_activation_mean_abs_dpo": sum(pre["dpo"]) / len(pre["dpo"]) if pre["dpo"] else 0.0,
        "pre_activation_mean_abs_grad": (
            sum(pre["grad"]) / len(pre["grad"]) if pre["grad"] else 0.0
        ),
        "pre_activation_violations_margin": len(viol["margin"]),
        "pre_activation_violations_dpo": len(viol["dpo"]),
        "pre_activation_violations_grad": len(viol["grad"]),
        "pre_activation_first_violation_margin": viol["margin"][0] if viol["margin"] else None,
        "pre_activation_first_violation_dpo": viol["dpo"][0] if viol["dpo"] else None,
        "pre_activation_first_violation_grad": viol["grad"][0] if viol["grad"] else None,
        "metrics": metrics,
    }
    for metric in (PRIMARY, "G", "P_plus") + EXTRA:
        a = None if metrics["A"] is None else metrics["A"].get(metric)
        d = None if metrics["D"] is None else metrics["D"].get(metric)
        row[f"{metric}_D-A_new"] = None if a is None or d is None else d - a
    return row, errors


def _legacy_metrics(path: str, errors: List[str], label: str, seed: int) -> Optional[dict]:
    if _status(path) != "success":
        errors.append(f"seed {seed} {label} is not SUCCESS")
        return None
    full = _full_row(path, 500)
    if full is None or _finite(full.get("n_pairs")) != MAIN_FULL_PAIRS:
        errors.append(f"seed {seed} {label} missing full 1920 at step 500")
        return None
    return _metrics_from_run(path)


def collect(args) -> dict:
    ad_errors: List[str] = []
    per_seed = []
    diffs = []
    extra = {metric: [] for metric in ("G", "P_plus") + EXTRA}
    for seed in SEEDS:
        row, errors = inspect_ad_pair(args.root_ad, seed)
        per_seed.append(row)
        ad_errors.extend(errors)
        value = row.get(f"{PRIMARY}_D-A_new")
        if value is not None:
            diffs.append(value)
        for metric in extra:
            item = row.get(f"{metric}_D-A_new")
            if item is not None:
                extra[metric].append(item)
    summary = {
        "primary": PRIMARY,
        "pair": "A_new/D",
        "ok": not ad_errors,
        "errors": ad_errors,
        "per_seed": per_seed,
        "paired": {f"{PRIMARY}_D-A_new": paired_summary(diffs)},
        "note": (
            "A_new/D is the primary report. Similarity of A_new and A_old means "
            "does not prove identical conditions. Do not treat 65% as a proven causal share."
        ),
    }
    for metric, values in extra.items():
        summary["paired"][f"{metric}_D-A_new"] = paired_summary(values)

    compare_errors: List[str] = []
    compare_rows = []
    da = []
    bc = []
    anew_aold = []
    interaction = []
    prefix_ok = True
    for seed in SEEDS:
        a_old = _legacy_metrics(a_old_dir(args.root_a, seed), compare_errors, "A_old", seed)
        b = _legacy_metrics(bc_dir(args.root_bc, "B", seed), compare_errors, "B", seed)
        c = _legacy_metrics(bc_dir(args.root_bc, "C", seed), compare_errors, "C", seed)
        ad_row = per_seed[SEEDS.index(seed)]
        a_new = None if ad_row["metrics"]["A"] is None else ad_row["metrics"]["A"]
        d_new = None if ad_row["metrics"]["D"] is None else ad_row["metrics"]["D"]
        # Prefix control on historical B/C is reported separately.
        b_steps = _read_csv(os.path.join(bc_dir(args.root_bc, "B", seed), "train_steps.csv"))
        c_steps = _read_csv(os.path.join(bc_dir(args.root_bc, "C", seed), "train_steps.csv"))
        first = None
        local_viol = 0
        if b_steps and c_steps:
            b_idx = {int(float(r["global_step"])): r for r in b_steps}
            c_idx = {int(float(r["global_step"])): r for r in c_steps}
            for step in range(1, 501):
                rb, rc = b_idx.get(step), c_idx.get(step)
                if not rb or not rc:
                    continue
                if first is None and int(float(rb.get("controller_active", 0) or 0)):
                    first = step
                if first is None:
                    for field in ("own_reference_adjusted_margin", "standard_dpo_loss", "gradient_norm"):
                        lv, rv = _finite(rb.get(field)), _finite(rc.get(field))
                        if lv is None or rv is None or not _close(lv, rv):
                            local_viol += 1
                            prefix_ok = False
        item = {
            "seed": seed,
            "B_C_prefix_violations": local_viol,
            "first_activation_B": first,
        }
        if a_new and a_old:
            item[f"{PRIMARY}_A_new-A_old"] = a_new[PRIMARY] - a_old[PRIMARY]
            anew_aold.append(item[f"{PRIMARY}_A_new-A_old"])
        if b and c:
            item[f"{PRIMARY}_B-C"] = b[PRIMARY] - c[PRIMARY]
            bc.append(item[f"{PRIMARY}_B-C"])
        if d_new and a_new:
            item[f"{PRIMARY}_D-A_new"] = d_new[PRIMARY] - a_new[PRIMARY]
            da.append(item[f"{PRIMARY}_D-A_new"])
        if (
            item.get(f"{PRIMARY}_B-C") is not None
            and item.get(f"{PRIMARY}_D-A_new") is not None
            and prefix_ok
        ):
            item[f"{PRIMARY}_interaction"] = item[f"{PRIMARY}_B-C"] - item[f"{PRIMARY}_D-A_new"]
            interaction.append(item[f"{PRIMARY}_interaction"])
        compare_rows.append(item)
    summary["legacy_comparison"] = {
        "ok": not compare_errors and prefix_ok,
        "errors": compare_errors,
        "prefix_ok": prefix_ok,
        "warning": (
            None
            if prefix_ok and not compare_errors
            else "Historical B/C failed prefix control or protocol checks. "
            "A_new/D tables stay separate. Do not treat A_new≈A_old as identical conditions."
        ),
        "per_seed": compare_rows,
        "paired": {
            f"{PRIMARY}_A_new-A_old": paired_summary(anew_aold),
            f"{PRIMARY}_B-C": paired_summary(bc),
            f"{PRIMARY}_D-A_new": paired_summary(da),
        },
        "A_old_sft_note": (
            "Legacy A_old used loss_mode=pure_dpo, which set the effective SFT weight to 0 "
            "even when config recorded a nonzero calibrated sft_weight."
        ),
    }
    if interaction and prefix_ok and not compare_errors:
        summary["legacy_comparison"]["paired"][f"{PRIMARY}_interaction"] = paired_summary(interaction)
    if ad_errors and not bool(getattr(args, "diagnostic", False)):
        raise CollectError("A_new/D summary rejected the runs:\n" + "\n".join(ad_errors))
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root-ad",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/lsc_scale_ad_v1/lsc_scale_ad_v1",
    )
    parser.add_argument(
        "--root-a",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling_v2",
    )
    parser.add_argument(
        "--root-bc",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/lsc_dpo_v1",
    )
    parser.add_argument("--diagnostic", action="store_true")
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
