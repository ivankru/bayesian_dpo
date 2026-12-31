# -*- coding: utf-8 -*-
"""Compare static pure DPO (A), Dynamic DPO (B), and Dynamic Normalized DPO (C)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np

SEEDS = (43, 44, 45, 46)
PRIMARY = "pair_nll_beta1_exact"
EXTRA = ("kl_per_token", "margin_mean", "pair_accuracy")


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


def beta_sequence(run_dir: str) -> List[float]:
    rows = _read_csv(os.path.join(run_dir, "train_steps.csv"))
    out = []
    for row in rows:
        try:
            out.append(float(row["beta_t"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def paired_summary(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    std = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": std}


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
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    per_seed = []
    diffs = {name: [] for name in ("C-B", "B-A", "C-A")}
    extra_diffs = {metric: {name: [] for name in ("C-B", "B-A", "C-A")} for metric in EXTRA}
    beta_ok = True
    for seed in SEEDS:
        dirs = {
            "A": a_dir(args.root_a, seed),
            "B": bc_dir(args.root_bc, "B", seed),
            "C": bc_dir(args.root_bc, "C", seed),
        }
        metrics = {}
        statuses = {}
        for role, path in dirs.items():
            statuses[role] = _status(path)
            metrics[role] = _full_row(path, args.step)
        seq_b = beta_sequence(dirs["B"])
        seq_c = beta_sequence(dirs["C"])
        same_beta = False
        if seq_b and seq_c and len(seq_b) == len(seq_c):
            same_beta = all(abs(a - b) <= 1e-12 for a, b in zip(seq_b, seq_c))
            if not same_beta:
                beta_ok = False
        elif seq_b and seq_c:
            beta_ok = False
        row = {
            "seed": seed,
            "status_A": statuses["A"],
            "status_B": statuses["B"],
            "status_C": statuses["C"],
            "beta_match": same_beta,
            "n_beta_B": len(seq_b),
            "n_beta_C": len(seq_c),
        }
        for role in ("A", "B", "C"):
            row[f"{PRIMARY}_{role}"] = _num(metrics[role], PRIMARY)
            for metric in EXTRA:
                row[f"{metric}_{role}"] = _num(metrics[role], metric)
        for metric, bucket in [(PRIMARY, diffs)] + [(m, extra_diffs[m]) for m in EXTRA]:
            a = _num(metrics["A"], metric)
            b = _num(metrics["B"], metric)
            c = _num(metrics["C"], metric)
            row[f"{metric}_C-B"] = None if c is None or b is None else c - b
            row[f"{metric}_B-A"] = None if b is None or a is None else b - a
            row[f"{metric}_C-A"] = None if c is None or a is None else c - a
            if row[f"{metric}_C-B"] is not None:
                bucket["C-B"].append(row[f"{metric}_C-B"])
            if row[f"{metric}_B-A"] is not None:
                bucket["B-A"].append(row[f"{metric}_B-A"])
            if row[f"{metric}_C-A"] is not None:
                bucket["C-A"].append(row[f"{metric}_C-A"])
        per_seed.append(row)

    summary = {
        "primary": PRIMARY,
        "beta_sequences_match": beta_ok,
        "per_seed": per_seed,
        "paired": {},
    }
    for name, values in diffs.items():
        summary["paired"][f"{PRIMARY}_{name}"] = paired_summary(values)
    for metric in EXTRA:
        for name, values in extra_diffs[metric].items():
            summary["paired"][f"{metric}_{name}"] = paired_summary(values)

    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    finished = all(
        row["status_B"] == "success" and row["status_C"] == "success" for row in per_seed
    )
    if finished and not beta_ok:
        raise SystemExit("B and C beta sequences differ")


if __name__ == "__main__":
    main()
