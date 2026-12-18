# -*- coding: utf-8 -*-
"""Stack pilot CSV logs into summary.csv and report.md. Does not invent missing runs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from glob import glob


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


def collect(root: str) -> list:
    rows = []
    for config_path in sorted(glob(os.path.join(root, "*", "config.json"))):
        run_dir = os.path.dirname(config_path)
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        val_rows = _read(os.path.join(run_dir, "val_metrics.csv"))
        grad_rows = {
            row.get("global_step"): row for row in _read(os.path.join(run_dir, "grad_diag.csv"))
        }
        status = _status(run_dir)
        if not val_rows:
            rows.append(
                {
                    "run_id": os.path.basename(run_dir),
                    "seed": config.get("seed", ""),
                    "beta": config.get("beta", ""),
                    "beta0": config.get("beta0", ""),
                    "lambda0": config.get("sft_weight", ""),
                    "loss_mode": config.get("loss_mode", ""),
                    "logprob_precision": config.get("logprob_precision", ""),
                    "global_step": "",
                    "split": "",
                    "run_status": status,
                }
            )
            continue
        for val in val_rows:
            step = val.get("global_step", "")
            grad = grad_rows.get(step, {})
            row = {
                "run_id": os.path.basename(run_dir),
                "seed": config.get("seed", ""),
                "beta": config.get("beta", ""),
                "beta0": config.get("beta0", ""),
                "lambda0": config.get("sft_weight", ""),
                "loss_mode": config.get("loss_mode", ""),
                "logprob_precision": config.get("logprob_precision", ""),
                "global_step": step,
                "split": val.get("split", ""),
                "run_status": status,
                "R": grad.get("R", ""),
                "g_dpo": grad.get("g_dpo", ""),
                "g_sft": grad.get("g_sft", ""),
            }
            for key in VAL_KEYS:
                row[key] = val.get(key, "")
            rows.append(row)
    return rows


def _num(row, key):
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return None


def write_report(rows: list, path: str) -> None:
    lines = ["# DPO+SFT coupling report", "", "Numbers below are computed from the collected CSV rows.", ""]
    by_run = {}
    for row in rows:
        by_run.setdefault(row["run_id"], []).append(row)
    lines.append("## Runs")
    for run_id, run_rows in by_run.items():
        status = run_rows[0].get("run_status", "")
        lines.append(f"- {run_id}: {status}")
    lines.append("")
    lines.append("## Gradient-ratio change")
    # Compare R at the latest shared diagnostic steps for beta 0.5 and 0.01, same mode and split-independent grad rows.
    modes = sorted({row.get("loss_mode") for row in rows if row.get("loss_mode")})
    for mode in modes:
        def latest_r(beta):
            cand = [
                row for row in rows
                if row.get("loss_mode") == mode and str(row.get("beta")) == str(beta) and row.get("R") not in ("", None)
            ]
            if not cand:
                return None
            cand.sort(key=lambda row: float(row.get("global_step") or 0))
            return _num(cand[-1], "R"), cand[-1].get("global_step")
        left = latest_r(0.5)
        right = latest_r(0.01)
        if left and right and right[0] not in (None, 0):
            lines.append(
                f"- {mode}: R(beta=0.5)/R(beta=0.01) = {left[0] / right[0]:.6g} "
                f"at steps {left[1]} and {right[1]}"
            )
    lines.append("")
    lines.append("## Validation change from initialization")
    for run_id, run_rows in by_run.items():
        subset = [row for row in run_rows if row.get("split") == "subset512"]
        if not subset:
            continue
        subset.sort(key=lambda row: float(row.get("global_step") or 0))
        first, last = subset[0], subset[-1]
        bits = []
        for key in ("chosen_nll_per_token", "rejected_nll_per_token", "margin_mean", "kl_per_token"):
            a, b = _num(first, key), _num(last, key)
            if a is None or b is None:
                continue
            bits.append(f"{key} {b - a:+.6g}")
        if bits:
            lines.append(f"- {run_id} step {first.get('global_step')} -> {last.get('global_step')}: " + ", ".join(bits))
    lines.append("")
    lines.append("## Method comparisons on shared steps")
    def last_metric(mode, beta, key, split="subset512"):
        cand = [
            row for row in rows
            if row.get("loss_mode") == mode
            and str(row.get("beta")) == str(beta)
            and row.get("split") == split
            and row.get(key) not in ("", None)
        ]
        if not cand:
            return None
        cand.sort(key=lambda row: float(row.get("global_step") or 0))
        return cand[-1]

    for beta in (0.01, 0.5):
        left = last_metric("normalized_sft", beta, "pair_nll_beta1_exact")
        right = last_metric("corrected_sft", beta, "pair_nll_beta1_exact")
        if left and right and left.get("global_step") == right.get("global_step"):
            delta = _num(left, "pair_nll_beta1_exact") - _num(right, "pair_nll_beta1_exact")
            lines.append(
                f"- normalized_sft vs corrected_sft beta={beta} step {left.get('global_step')}: "
                f"exact pair NLL difference {delta:.6g}"
            )
    standard = last_metric("standard_sft", 0.01, "chosen_nll_per_token")
    pure = last_metric("pure_sft", 0.1, "chosen_nll_per_token")
    if standard and pure:
        lines.append(
            f"- standard_sft beta=0.01 chosen NLL {standard.get('chosen_nll_per_token')} "
            f"at step {standard.get('global_step')}; pure_sft chosen NLL "
            f"{pure.get('chosen_nll_per_token')} at step {pure.get('global_step')}"
        )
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
    args = parser.parse_args(argv)
    rows = collect(args.root)
    out = args.output or os.path.join(os.path.dirname(__file__), "summary.csv")
    report = args.report or os.path.join(os.path.dirname(__file__), "report.md")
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
    print(f"wrote {len(rows)} rows to {out}")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
