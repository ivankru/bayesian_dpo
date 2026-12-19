# -*- coding: utf-8 -*-
"""Article figures from the pilot CSVs. Same color per loss mode on every figure."""
from __future__ import annotations

import argparse
import csv
import os
from glob import glob

COLORS = {
    "standard_sft": "#1f77b4",
    "normalized_sft": "#d62728",
    "corrected_sft": "#2ca02c",
    "pure_dpo": "#9467bd",
    "pure_sft": "#ff7f0e",
}
THEORY = {"standard_sft": "beta/beta0", "normalized_sft": "1", "corrected_sft": "1"}


def _read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row, key):
    try:
        return float(row[key])
    except (TypeError, ValueError, KeyError):
        return float("nan")


def plot(diag_dir: str, runs_root: str, out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    balance_path = os.path.join(diag_dir, "init_gradient_balance.csv")
    direction_path = os.path.join(diag_dir, "init_adam_direction.csv")

    if os.path.isfile(balance_path):
        rows = _read(balance_path)
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for mode, color in COLORS.items():
            subset = [row for row in rows if row["loss_mode"] == mode]
            if not subset:
                continue
            xs = [_float(row, "beta") for row in subset]
            ys = [_float(row, "R_median") for row in subset]
            ax.plot(xs, ys, marker="o", color=color, label=mode)
            if subset and "theory_R" in subset[0]:
                ax.plot(
                    xs,
                    [_float(row, "theory_R") for row in subset],
                    linestyle="--",
                    color=color,
                    alpha=0.7,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel("R")
        ax.set_title("Initial gradient balance")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "figure1_initial_gradient_balance.png"))
        fig.savefig(os.path.join(out_dir, "figure1_initial_gradient_balance.pdf"))
        plt.close(fig)

    if os.path.isfile(direction_path):
        rows = _read(direction_path)
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for mode, color in COLORS.items():
            subset = [row for row in rows if row["loss_mode"] == mode]
            if not subset:
                continue
            ax.plot(
                [_float(row, "beta") for row in subset],
                [_float(row, "cos_adaptive_to_beta0") for row in subset],
                marker="o",
                color=color,
                label=mode,
            )
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel(r"cosine to $\beta=0.1$")
        ax.set_title("AdamW update direction at initialization")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "figure2_adamw_direction.png"))
        fig.savefig(os.path.join(out_dir, "figure2_adamw_direction.pdf"))
        plt.close(fig)

    run_configs = sorted(glob(os.path.join(runs_root, "*", "config.json")))
    if not run_configs:
        return
    import json

    runs = []
    for path in run_configs:
        with open(path, encoding="utf-8") as handle:
            config = json.load(handle)
        run_dir = os.path.dirname(path)
        run_id = os.path.basename(run_dir)
        if "smoke" in run_id.lower() or int(config.get("max_steps", 500)) < 500:
            continue
        runs.append((config, run_dir))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, beta in zip(axes, (0.01, 0.5)):
        for config, run_dir in runs:
            if abs(float(config["beta"]) - beta) > 1e-8 and config["loss_mode"] != "pure_sft":
                continue
            if config["loss_mode"] == "pure_sft":
                continue
            path = os.path.join(run_dir, "grad_diag.csv")
            if not os.path.isfile(path):
                continue
            rows = _read(path)
            ax.plot(
                [_float(row, "global_step") for row in rows],
                [_float(row, "R") for row in rows],
                color=COLORS.get(config["loss_mode"], "black"),
                label=f"{config['loss_mode']} seed={config.get('training_seed', config.get('seed', ''))}",
            )
        ax.set_title(rf"$\beta={beta:g}$")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("R")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Gradient balance during training")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure3_gradient_balance_training.png"))
    fig.savefig(os.path.join(out_dir, "figure3_gradient_balance_training.pdf"))
    plt.close(fig)

    metrics = [
        ("pair_nll_beta1_exact", "Validation exact pair NLL"),
        ("pair_accuracy", "Preference accuracy"),
        ("chosen_nll_per_token", "Chosen NLL / token"),
        ("rejected_nll_per_token", "Rejected NLL / token"),
        ("margin_mean", "Mean margin"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.4))
    flat_axes = list(axes.ravel())
    for ax, (key, title) in zip(flat_axes, metrics):
        for config, run_dir in runs:
            path = os.path.join(run_dir, "val_metrics.csv")
            if not os.path.isfile(path):
                continue
            rows = [row for row in _read(path) if row.get("split") == "subset512"]
            ax.plot(
                [_float(row, "global_step") for row in rows],
                [_float(row, key) for row in rows],
                color=COLORS.get(config["loss_mode"], "black"),
                marker={0.01: "o", 0.1: "s", 0.5: "D"}.get(float(config["beta"]), "o"),
                linestyle={0.01: "-", 0.1: "--", 0.5: ":"}.get(float(config["beta"]), "-"),
                label=f"{config['loss_mode']} β={config['beta']} seed={config.get('training_seed', config.get('seed', ''))}",
            )
        ax.set_title(title)
        ax.set_xlabel("step")
    cos_ax = flat_axes[5]
    for config, run_dir in runs:
        path = os.path.join(run_dir, "grad_diag.csv")
        if not os.path.isfile(path):
            continue
        rows = _read(path)
        cos_ax.plot(
            [_float(row, "global_step") for row in rows],
            [_float(row, "cos_dpo_sft") for row in rows],
            color=COLORS.get(config["loss_mode"], "black"),
        )
    cos_ax.set_title("DPO/SFT gradient cosine")
    cos_ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure4_training_validation.png"))
    fig.savefig(os.path.join(out_dir, "figure4_training_validation.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    markers = {0.01: "o", 0.1: "s", 0.5: "D"}
    for config, run_dir in runs:
        path = os.path.join(run_dir, "val_metrics.csv")
        if not os.path.isfile(path):
            continue
        rows = [row for row in _read(path) if row.get("split") == "subset512"]
        ax.plot(
            [_float(row, "chosen_nll_per_token") for row in rows],
            [_float(row, "pair_accuracy") for row in rows],
            color=COLORS.get(config["loss_mode"], "black"),
            marker=markers.get(float(config["beta"]), "o"),
            label=f"{config['loss_mode']} β={config['beta']}",
        )
    ax.set_xlabel("validation chosen NLL / token")
    ax.set_ylabel("validation preference accuracy")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure5_preference_vs_sft.png"))
    fig.savefig(os.path.join(out_dir, "figure5_preference_vs_sft.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    by_beta = {}
    for config, run_dir in runs:
        if config["loss_mode"] not in ("normalized_sft", "corrected_sft"):
            continue
        path = os.path.join(run_dir, "val_metrics.csv")
        if not os.path.isfile(path):
            continue
        # One split only. Mixing full and subset512 overwrites the same global_step.
        rows = [row for row in _read(path) if row.get("split") == "subset512"]
        seed = config.get("training_seed", config.get("seed", ""))
        by_beta.setdefault((float(config["beta"]), str(seed)), {})[config["loss_mode"]] = rows
    for (beta, seed), modes in sorted(by_beta.items()):
        if "normalized_sft" not in modes or "corrected_sft" not in modes:
            continue
        left = {row["global_step"]: _float(row, "pair_nll_beta1_exact") for row in modes["normalized_sft"]}
        right = {row["global_step"]: _float(row, "pair_nll_beta1_exact") for row in modes["corrected_sft"]}
        steps = sorted(set(left) & set(right), key=lambda item: float(item))
        ax.plot(
            [float(step) for step in steps],
            [abs(left[step] - right[step]) for step in steps],
            marker="o",
            label=rf"$\beta={beta:g}$ seed={seed}",
        )
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("|pair NLL normalized − corrected|")
    ax.set_title("Equivalence control")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure6_equivalence.png"))
    fig.savefig(os.path.join(out_dir, "figure6_equivalence.pdf"))
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--diag-dir",
        default=os.path.join(os.path.dirname(__file__), "diagnostics_v2"),
    )
    parser.add_argument(
        "--runs-root",
        default="/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling_v2",
    )
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    out = args.out_dir or os.path.join(os.path.dirname(__file__), "figures")
    plot(args.diag_dir, args.runs_root, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
