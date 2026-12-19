# -*- coding: utf-8 -*-
"""Stack pilot CSV logs into summary tables. Does not invent missing runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from glob import glob

import numpy as np


VAL_KEYS = (
    "pair_nll_beta1",
    "pair_nll_beta1_legacy",
    "pair_nll_beta1_exact",
    "pair_nll_legacy_cap_frac",
    "pair_nll_exact_minus_legacy",
    "pair_nll_median",
    "pair_nll_p90",
    "pair_nll_p99",
    "pair_accuracy",
    "reference_adjusted_accuracy",
    "margin_mean",
    "margin_median",
    "margin_std",
    "margin_p10",
    "margin_p90",
    "chosen_nll_per_token",
    "rejected_nll_per_token",
    "chosen_logps",
    "rejected_logps",
    "chosen_logps_change_vs_ref",
    "rejected_logps_change_vs_ref",
    "kl_per_token",
    "kl_per_sequence",
    "standard_dpo_loss",
    "centered_normalized_dpo_loss",
)


def _read(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _status(run_dir: str) -> str:
    log_path = os.path.join(run_dir, "train.log")
    if not os.path.isfile(log_path):
        return "incomplete"
    with open(log_path, encoding="utf-8") as handle:
        text = handle.read()
    if "Run status: SUCCESS" in text:
        return "success"
    if "Run status: FAIL" in text or "Traceback" in text or "No space left" in text:
        return "failed"
    return "incomplete"


def _is_smoke(run_id: str, config: dict) -> bool:
    name = run_id.lower()
    if "smoke" in name:
        return True
    try:
        return int(config.get("max_steps", 500)) < 500
    except (TypeError, ValueError):
        return False


def _num(row, key):
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def collect(root: str) -> list:
    rows = []
    for config_path in sorted(glob(os.path.join(root, "*", "config.json"))):
        run_dir = os.path.dirname(config_path)
        run_id = os.path.basename(run_dir)
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        smoke = _is_smoke(run_id, config)
        val_rows = _read(os.path.join(run_dir, "val_metrics.csv"))
        grad_rows = {
            str(row.get("global_step")): row for row in _read(os.path.join(run_dir, "grad_diag.csv"))
        }
        adam_rows = _read(os.path.join(run_dir, "adam_direction.csv"))
        status = _status(run_dir)
        seed = config.get("training_seed", config.get("seed", ""))
        diagnostics_version = config.get("diagnostics_version", "fp32_legacy")
        cosine_usable = diagnostics_version != "fp32_legacy" and "diagnostics_version" in config
        if not val_rows:
            rows.append(
                {
                    "run_id": run_id,
                    "seed": seed,
                    "training_seed": seed,
                    "beta": config.get("beta", ""),
                    "beta0": config.get("beta0", ""),
                    "lambda0": config.get("lambda0", config.get("sft_weight", "")),
                    "loss_mode": config.get("loss_mode", ""),
                    "logprob_precision": config.get("logprob_precision", ""),
                    "global_step": "",
                    "split": "",
                    "run_status": status,
                    "smoke": int(smoke),
                    "diagnostics_version": diagnostics_version,
                    "cosine_usable": int(cosine_usable),
                }
            )
            continue
        for val in val_rows:
            step = str(val.get("global_step", ""))
            grad = grad_rows.get(step, {})
            row = {
                "run_id": run_id,
                "seed": seed,
                "training_seed": seed,
                "beta": config.get("beta", ""),
                "beta0": config.get("beta0", ""),
                "lambda0": config.get("lambda0", config.get("sft_weight", "")),
                "loss_mode": config.get("loss_mode", ""),
                "logprob_precision": config.get("logprob_precision", ""),
                "global_step": step,
                "split": val.get("split", ""),
                "run_status": status,
                "smoke": int(smoke),
                "diagnostics_version": diagnostics_version,
                "cosine_usable": int(cosine_usable),
                "R": grad.get("R", ""),
                "g_dpo": grad.get("g_dpo", ""),
                "g_sft": grad.get("g_sft", ""),
            }
            for key in VAL_KEYS:
                row[key] = val.get(key, "")
            # Old seed-43 cosine values stay in the raw CSV, but they are not
            # copied into the scientific summary.
            if cosine_usable:
                med = [
                    item for item in adam_rows
                    if str(item.get("global_step")) == step
                    and item.get("batch") == "median"
                    and str(item.get("loss_mode")) == str(config.get("loss_mode"))
                    and str(item.get("beta")) == str(config.get("beta"))
                ]
                if med:
                    row["cos_adaptive_to_beta0"] = med[0].get("cos_adaptive_to_beta0", "")
                    row["cosine_valid"] = med[0].get("cosine_valid", "")
                    row["sign_flip_fraction"] = med[0].get("sign_flip_fraction", med[0].get("sign_flip_adaptive", ""))
            else:
                flips = [
                    item for item in adam_rows
                    if str(item.get("global_step")) == step
                    and item.get("batch") == "median"
                    and str(item.get("loss_mode")) == str(config.get("loss_mode"))
                    and str(item.get("beta")) == str(config.get("beta"))
                ]
                row["cos_adaptive_to_beta0"] = ""
                row["cosine_valid"] = "0"
                row["sign_flip_fraction"] = flips[0].get("sign_flip_adaptive", "") if flips else ""
            rows.append(row)
    return rows


def scientific_rows(rows: list) -> list:
    return [row for row in rows if int(row.get("smoke") or 0) == 0]


def shared_step(rows: list, *, split: str, seeds=None) -> int | None:
    grouped = {}
    for row in scientific_rows(rows):
        if row.get("split") != split:
            continue
        if seeds is not None and str(row.get("training_seed")) not in {str(s) for s in seeds}:
            continue
        key = (str(row.get("training_seed")), str(row.get("loss_mode")), str(row.get("beta")))
        try:
            step = int(float(row.get("global_step")))
        except (TypeError, ValueError):
            continue
        grouped.setdefault(key, set()).add(step)
    if not grouped:
        return None
    common = None
    for steps in grouped.values():
        common = set(steps) if common is None else (common & steps)
    if not common:
        return None
    return max(common)


def _sample_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return float("nan")
    return float(np.std(arr, ddof=1))


def aggregate_seeds(rows: list, *, split: str, step: int) -> list:
    out = []
    keys = sorted({
        (str(row.get("loss_mode")), str(row.get("beta")))
        for row in scientific_rows(rows)
        if row.get("split") == split and str(row.get("global_step")) == str(step)
    })
    metrics = ("R", "pair_nll_beta1_exact", "chosen_nll_per_token", "pair_accuracy", "kl_per_token", "sign_flip_fraction")
    for mode, beta in keys:
        selected = [
            row for row in scientific_rows(rows)
            if row.get("split") == split
            and str(row.get("global_step")) == str(step)
            and str(row.get("loss_mode")) == mode
            and str(row.get("beta")) == beta
        ]
        record = {
            "loss_mode": mode,
            "beta": beta,
            "split": split,
            "global_step": step,
            "n_seeds": len({str(row.get("training_seed")) for row in selected}),
        }
        for metric in metrics:
            values = []
            seeds = []
            for row in selected:
                value = _num(row, metric)
                if value is None:
                    continue
                values.append(value)
                seeds.append(row.get("training_seed"))
            record[f"{metric}_seeds"] = ",".join(str(s) for s in seeds)
            record[f"{metric}_values"] = ",".join(f"{v:.8g}" for v in values)
            record[f"{metric}_mean"] = float(np.mean(values)) if values else float("nan")
            record[f"{metric}_std"] = _sample_std(values)
            record[f"{metric}_n"] = len(values)
        out.append(record)
    return out


def ratio_table(rows: list, *, split: str, step: int) -> list:
    out = []
    for mode in ("standard_sft", "normalized_sft", "corrected_sft"):
        per_seed = []
        left_vals = []
        right_vals = []
        seeds = sorted({
            str(row.get("training_seed"))
            for row in scientific_rows(rows)
            if row.get("loss_mode") == mode and row.get("split") == split
        })
        for seed in seeds:
            left = [
                row for row in scientific_rows(rows)
                if str(row.get("training_seed")) == seed
                and row.get("loss_mode") == mode
                and str(row.get("beta")) == "0.5"
                and row.get("split") == split
                and str(row.get("global_step")) == str(step)
            ]
            right = [
                row for row in scientific_rows(rows)
                if str(row.get("training_seed")) == seed
                and row.get("loss_mode") == mode
                and str(row.get("beta")) == "0.01"
                and row.get("split") == split
                and str(row.get("global_step")) == str(step)
            ]
            if not left or not right:
                continue
            r_hi, r_lo = _num(left[0], "R"), _num(right[0], "R")
            if r_hi is None or r_lo in (None, 0):
                continue
            ratio = r_hi / r_lo
            per_seed.append((seed, ratio))
            left_vals.append(r_hi)
            right_vals.append(r_lo)
        ratios = [item[1] for item in per_seed]
        positive = [value for value in ratios if value > 0]
        mean_left = float(np.mean(left_vals)) if left_vals else float("nan")
        mean_right = float(np.mean(right_vals)) if right_vals else float("nan")
        out.append(
            {
                "loss_mode": mode,
                "split": split,
                "global_step": step,
                "n_seeds": len(per_seed),
                "R_ratio_by_seed": ",".join(f"{seed}:{ratio:.8g}" for seed, ratio in per_seed),
                "R_ratio_of_seed_ratios_mean": float(np.mean(ratios)) if ratios else float("nan"),
                "R_ratio_of_means": (mean_left / mean_right) if right_vals and mean_right != 0 else float("nan"),
                "R_ratio_log10_by_seed": ",".join(
                    f"{seed}:{math.log10(ratio):.8g}" for seed, ratio in per_seed if ratio > 0
                ),
                "R_ratio_geometric_mean": float(np.exp(np.mean(np.log(positive)))) if positive else float("nan"),
            }
        )
    return out


def write_report(rows: list, path: str) -> None:
    lines = ["# DPO+SFT coupling report", "", "Numbers below are computed from the collected CSV rows.", ""]
    sci = scientific_rows(rows)
    lines.append("## Runs")
    seen = set()
    for row in rows:
        if row["run_id"] in seen:
            continue
        seen.add(row["run_id"])
        flag = " smoke" if int(row.get("smoke") or 0) else ""
        cosine_note = ""
        if row.get("diagnostics_version") == "fp32_legacy":
            cosine_note = "; old FP32 cosine diagnostics excluded"
        lines.append(f"- {row['run_id']}: {row.get('run_status', '')}{flag}{cosine_note}")
    lines.append("")
    for split in ("subset512", "full"):
        step = shared_step(sci, split=split)
        lines.append(f"## Shared step for split {split}: {step}")
        if step is None:
            lines.append("- no shared step")
            lines.append("")
            continue
        for item in ratio_table(sci, split=split, step=step):
            lines.append(
                f"- {item['loss_mode']}: per-seed R ratios {item['R_ratio_by_seed']}; "
                f"ratio of means {item['R_ratio_of_means']}; "
                f"geometric mean {item['R_ratio_geometric_mean']}"
            )
        lines.append("")
    lines.append("Validation examples are not independent training repeats.")
    lines.append("Seed variability is reported separately from within-split example variability.")
    lines.append("Old seed-43 cosine values above 1 are left unchanged and excluded from cosine statistics.")
    lines.append("Exact reconstruction of those old cosines is impossible without the original gradients.")
    lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling_v2",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument("--aggregate", default=None)
    args = parser.parse_args(argv)
    rows = collect(args.root)
    out = args.output or os.path.join(os.path.dirname(__file__), "summary.csv")
    report = args.report or os.path.join(os.path.dirname(__file__), "report.md")
    aggregate_path = args.aggregate or os.path.join(os.path.dirname(__file__), "seed_aggregate.csv")
    if not rows:
        print(f"no run configs under {args.root}")
        return
    fieldnames = list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_report(rows, report)
    sci = scientific_rows(rows)
    agg_rows = []
    for split in ("subset512", "full"):
        step = shared_step(sci, split=split)
        if step is None:
            continue
        agg_rows.extend(aggregate_seeds(sci, split=split, step=step))
        for item in ratio_table(sci, split=split, step=step):
            item = dict(item)
            item["record_type"] = "R_ratio"
            agg_rows.append(item)
    if agg_rows:
        agg_fields = []
        for row in agg_rows:
            for key in row:
                if key not in agg_fields:
                    agg_fields.append(key)
        with open(aggregate_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=agg_fields)
            writer.writeheader()
            writer.writerows(agg_rows)
        print(f"wrote {aggregate_path}")
    print(f"wrote {len(rows)} rows to {out}")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
