# -*- coding: utf-8 -*-
"""Initial gradient balance and hypothetical AdamW directions. Does not step."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

BETAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
MODES = ("standard_sft", "normalized_sft", "corrected_sft", "pure_dpo")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Pre-training gradient and AdamW-direction diagnostics")
    parser.add_argument("--lambda0-json", default=None)
    parser.add_argument("--n-batches", type=int, default=32)
    parser.add_argument("--base-model", default="4b")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--logprob-precision", choices=("fp32", "legacy"), default="fp32")
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args(argv)


def _write(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> None:
    args = parse_args(argv)
    import numpy as np
    import torch

    from config.base_config import USE_CHAT_TEMPLATE
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets
    from utils.dpo_sft_grads import (
        adamw_hypothetical_update,
        combine_grads,
        cosine,
        grad_list_norm,
        l2_norm,
        sign_flip_fraction,
        enable_dropout_free_checkpointing,
        trainable_parameters,
    )
    from utils.dpo_sft_splits import ensure_fixed_splits, rows_to_batch
    from utils.losses.dpo_sft import loss_scales, theory_R
    from utils.losses.dpo_sft import component_grads
    from utils.models import load_models_and_tokenizer
    from utils.seed import set_seed

    if not torch.cuda.is_available():
        raise SystemExit("diagnose_gradients.py needs a CUDA GPU. It does not update the model.")
    here = os.path.dirname(os.path.abspath(__file__))
    lam_path = args.lambda0_json or os.path.join(here, "lambda0_v2.json")
    with open(lam_path, encoding="utf-8") as handle:
        lam_payload = json.load(handle)
    lam = float(lam_payload["lambda0"])
    beta0 = float(lam_payload.get("beta0", 0.1))
    out_dir = args.out_dir or os.path.join(here, "diagnostics_v2")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.abspath(out_dir) == os.path.abspath(here):
        raise SystemExit("refusing to overwrite historical init diagnostics in the experiment root")
    set_seed(int(args.seed))
    train_ds, val_ds = build_dpo_datasets()
    splits = ensure_fixed_splits(
        os.path.join(here, "fixed_split.json"),
        n_train=len(train_ds),
        n_val=len(val_ds),
        batch_size=24,
    )
    batches = splits["train_batches"][: int(args.n_batches)]
    tokenizer, policy, ref, device = load_models_and_tokenizer(
        BASE_MODEL_CHOICES[args.base_model], use_lora=True, lora_r=16, lora_alpha=32
    )
    enable_dropout_free_checkpointing(policy)
    params = trainable_parameters(policy)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=float(args.lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    )
    balance_ratios = {(mode, beta): [] for mode in ("standard_sft", "normalized_sft", "corrected_sft") for beta in BETAS}
    adam_betas = [0.01, 0.1, 0.5]
    if beta0 not in adam_betas:
        adam_betas.append(beta0)
    direction_vals = {
        (mode, beta): {"cos": [], "flip": [], "norm": []}
        for mode in MODES
        for beta in adam_betas
    }
    for batch_index, indices in enumerate(batches):
        batch = rows_to_batch(train_ds, indices)
        by_beta = {}
        for beta in BETAS:
            grad_dpo, grad_sft, _ = component_grads(
                batch,
                tokenizer,
                policy,
                ref,
                device,
                params,
                beta=beta,
                use_chat_template=USE_CHAT_TEMPLATE,
                precision=args.logprob_precision,
            )
            by_beta[beta] = (grad_dpo, grad_sft)
        for mode in ("standard_sft", "normalized_sft", "corrected_sft"):
            for beta in BETAS:
                raw_dpo, raw_sft = by_beta[beta]
                pref_scale, sft_scale = loss_scales(mode, beta, beta0, lam)
                g_pref = combine_grads(raw_dpo, raw_sft, pref_scale, 0.0)
                g_sft_w = combine_grads(raw_dpo, raw_sft, 0.0, sft_scale)
                denom = grad_list_norm(g_sft_w)
                numer = grad_list_norm(g_pref)
                balance_ratios[(mode, beta)].append(numer / denom if denom > 0 else float("inf"))
        updates = {}
        for mode in MODES:
            updates[mode] = {}
            for beta in adam_betas:
                raw_dpo, raw_sft = by_beta[beta]
                pref_scale, sft_scale = loss_scales(mode, beta, beta0, lam)
                total = combine_grads(raw_dpo, raw_sft, pref_scale, sft_scale)
                adaptive, _full, _coef, _pre = adamw_hypothetical_update(
                    params, total, optimizer, lr=float(args.lr), clip_norm=0.0
                )
                updates[mode][beta] = adaptive
            for beta in adam_betas:
                ref_adaptive = updates[mode][beta0] if beta0 in updates[mode] else updates[mode][0.1]
                direction_vals[(mode, beta)]["cos"].append(cosine(updates[mode][beta], ref_adaptive))
                direction_vals[(mode, beta)]["flip"].append(
                    sign_flip_fraction(updates[mode][beta], ref_adaptive)
                )
                direction_vals[(mode, beta)]["norm"].append(l2_norm(updates[mode][beta]))
        del by_beta, updates
        print(f"batch {batch_index + 1}/{len(batches)}", flush=True)

    balance = []
    for mode in ("standard_sft", "normalized_sft", "corrected_sft"):
        for beta in BETAS:
            ratios = balance_ratios[(mode, beta)]
            balance.append(
                {
                    "beta": beta,
                    "loss_mode": mode,
                    "R_median": float(np.median(ratios)),
                    "R_mean": float(np.mean(ratios)),
                    "theory_R": theory_R(mode, beta, beta0),
                    "lambda0": lam,
                }
            )
    _write(os.path.join(out_dir, "init_gradient_balance.csv"), balance)

    direction = []
    for mode in MODES:
        for beta in adam_betas:
            packed = direction_vals[(mode, beta)]
            direction.append(
                {
                    "beta": beta,
                    "loss_mode": mode,
                    "cos_adaptive_to_beta0": float(np.nanmedian(packed["cos"])),
                    "sign_flip_adaptive": float(np.nanmedian(packed["flip"])),
                    "update_norm_adaptive": float(np.median(packed["norm"])),
                    "lambda0": lam,
                }
            )
    _write(os.path.join(out_dir, "init_adam_direction.csv"), direction)
    print(f"wrote init diagnostics under {out_dir}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
