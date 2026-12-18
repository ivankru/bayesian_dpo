# -*- coding: utf-8 -*-
"""Stack pilot CSV logs into summary.csv. Does not invent missing runs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from glob import glob


def _read(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect(root: str) -> list:
    rows = []
    for config_path in sorted(glob(os.path.join(root, "*", "config.json"))):
        run_dir = os.path.dirname(config_path)
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        val_rows = _read(os.path.join(run_dir, "val_metrics.csv"))
        log_path = os.path.join(run_dir, "train.log")
        success = False
        if os.path.isfile(log_path):
            with open(log_path, encoding="utf-8") as handle:
                success = "Run status: SUCCESS" in handle.read()
        for val in val_rows:
            rows.append(
                {
                    "run": os.path.basename(run_dir),
                    "loss_mode": config.get("loss_mode", ""),
                    "beta": config.get("beta", ""),
                    "sft_weight": config.get("sft_weight", ""),
                    "success": int(success),
                    "global_step": val.get("global_step", ""),
                    "split": val.get("split", ""),
                    "pair_nll_beta1": val.get("pair_nll_beta1", ""),
                    "pair_accuracy": val.get("pair_accuracy", ""),
                    "margin_mean": val.get("margin_mean", ""),
                    "margin_median": val.get("margin_median", ""),
                    "chosen_nll_per_token": val.get("chosen_nll_per_token", ""),
                    "rejected_nll_per_token": val.get("rejected_nll_per_token", ""),
                    "kl_per_token": val.get("kl_per_token", ""),
                    "standard_dpo_loss": val.get("standard_dpo_loss", ""),
                    "centered_normalized_dpo_loss": val.get("centered_normalized_dpo_loss", ""),
                }
            )
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    rows = collect(args.root)
    out = args.output or os.path.join(os.path.dirname(__file__), "summary.csv")
    if not rows:
        print(f"no run configs under {args.root}")
        return
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
