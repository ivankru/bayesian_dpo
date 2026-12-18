# -*- coding: utf-8 -*-
"""Median gradient-norm ratio lambda0 on 32 fixed batches, before any optimizer step."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.dpo_sft_splits import N_CALIBRATION_BATCHES, ensure_fixed_splits  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate lambda0 = median ||g_dpo|| / ||g_sft|| at beta0")
    parser.add_argument("--beta0", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--n-batches", type=int, default=N_CALIBRATION_BATCHES)
    parser.add_argument("--base-model", default="4b")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--logprob-precision", choices=("fp32", "legacy"), default="fp32")
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    import numpy as np
    import torch

    from config.base_config import USE_CHAT_TEMPLATE
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets
    from utils.dpo_sft_grads import (
        enable_dropout_free_checkpointing,
        grad_list_cosine,
        grad_list_norm,
        trainable_parameters,
    )
    from utils.dpo_sft_splits import rows_to_batch
    from utils.losses.dpo_sft import component_grads
    from utils.models import load_models_and_tokenizer
    from utils.seed import set_seed

    if not torch.cuda.is_available():
        raise SystemExit("calibrate_lambda.py needs a CUDA GPU. It does not update the model.")
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = args.output or os.path.join(here, "lambda0_v2.json")
    historical = os.path.abspath(os.path.join(here, "lambda0.json"))
    if os.path.abspath(out_path) == historical:
        raise SystemExit("refusing to overwrite historical lambda0.json")
    set_seed(int(args.seed))
    train_ds, val_ds = build_dpo_datasets()
    splits = ensure_fixed_splits(
        os.path.join(here, "fixed_split.json"),
        n_train=len(train_ds),
        n_val=len(val_ds),
        batch_size=int(args.batch_size),
        n_calib_batches=int(args.n_batches),
    )
    tokenizer, policy, ref, device = load_models_and_tokenizer(
        BASE_MODEL_CHOICES[args.base_model], use_lora=True, lora_r=16, lora_alpha=32
    )
    enable_dropout_free_checkpointing(policy)
    params = trainable_parameters(policy)
    rows = []
    for index, indices in enumerate(splits["train_batches"]):
        grad_dpo, grad_sft, _ = component_grads(
            rows_to_batch(train_ds, indices),
            tokenizer,
            policy,
            ref,
            device,
            params,
            beta=float(args.beta0),
            use_chat_template=USE_CHAT_TEMPLATE,
            precision=args.logprob_precision,
        )
        gd = grad_list_norm(grad_dpo)
        gs = grad_list_norm(grad_sft)
        rows.append(
            {
                "batch": index,
                "G_dpo": gd,
                "G_sft": gs,
                "ratio": gd / gs if gs > 0 else float("inf"),
                "cosine": grad_list_cosine(grad_dpo, grad_sft),
            }
        )
        print(
            f"batch {index:02d} G_dpo={gd:.6e} G_sft={gs:.6e} ratio={rows[-1]['ratio']:.6g}",
            flush=True,
        )
        if index == 0 and gd == 0.0 and gs == 0.0:
            raise RuntimeError("batch 0 gradient norms are both zero; lambda0 would be invalid")
    ratios = np.asarray([row["ratio"] for row in rows], dtype=np.float64)
    gd = np.asarray([row["G_dpo"] for row in rows], dtype=np.float64)
    gs = np.asarray([row["G_sft"] for row in rows], dtype=np.float64)
    cos = np.asarray([row["cosine"] for row in rows], dtype=np.float64)
    lambda0 = float(np.median(ratios))
    if not np.isfinite(lambda0) or lambda0 <= 0:
        raise RuntimeError(f"lambda0 must be finite and > 0, got {lambda0}")
    import hashlib
    import subprocess

    index_blob = json.dumps(splits["train_batches"], separators=(",", ":")).encode("utf-8")
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.abspath(os.path.join(here, "..", "..")), text=True
        ).strip()
    except Exception:
        git_commit = ""
    model_name = BASE_MODEL_CHOICES[args.base_model]
    revision = getattr(getattr(policy, "config", None), "_commit_hash", None)
    payload = {
        "lambda0": lambda0,
        "model": model_name,
        "model_revision": revision,
        "model_seed": int(args.seed),
        "calibration_seed": int(splits["calibration_seed"]),
        "beta0": float(args.beta0),
        "n_batches": len(rows),
        "batch_size": int(args.batch_size),
        "logprob_precision": args.logprob_precision,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        "git_commit": git_commit,
        "fixed_index_sha256": hashlib.sha256(index_blob).hexdigest(),
        "historical_lambda0": 6.7026549053672895,
        "mean_G_dpo": float(gd.mean()),
        "median_G_dpo": float(np.median(gd)),
        "mean_G_sft": float(gs.mean()),
        "median_G_sft": float(np.median(gs)),
        "mean_cosine": float(np.nanmean(cos)),
        "median_cosine": float(np.nanmedian(cos)),
        "dropout": "p=0",
        "optimizer_step": 0,
        "per_batch": rows,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"lambda0={payload['lambda0']:.8g} wrote {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
