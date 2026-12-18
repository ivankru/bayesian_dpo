# -*- coding: utf-8 -*-
"""Recompute KL_MC on an existing LoRA adapter. Does not train and does not overwrite old files."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Re-evaluate KL_MC on a saved adapter")
    parser.add_argument("--adapter", required=True, help="Directory with adapter_config.json")
    parser.add_argument("--tokenizer-from", default=None)
    parser.add_argument("--output", required=True, help="New JSON path. Existing files are not overwritten.")
    parser.add_argument("--base-model", default="4b")
    parser.add_argument("--kl-prompts", type=int, default=128)
    parser.add_argument("--kl-samples", type=int, default=4)
    parser.add_argument("--logprob-precision", choices=("fp32", "legacy"), default="fp32")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if os.path.exists(args.output):
        raise SystemExit(f"refusing to overwrite {args.output}")
    import torch

    from config.base_config import USE_CHAT_TEMPLATE
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets
    from utils.dpo_sft_splits import ensure_fixed_splits
    from utils.metrics.val_kl_mc import estimate_val_kl_mc
    from utils.models import load_models_and_tokenizer

    if not torch.cuda.is_available():
        raise SystemExit("reeval_kl_mc.py needs a CUDA GPU")
    here = os.path.dirname(os.path.abspath(__file__))
    _train, val_ds = build_dpo_datasets()
    splits = ensure_fixed_splits(
        os.path.join(here, "fixed_split.json"),
        n_train=1,
        n_val=len(val_ds),
        batch_size=24,
    )
    tokenizer_from = args.tokenizer_from or os.path.dirname(os.path.abspath(args.adapter))
    tokenizer, policy, ref, device = load_models_and_tokenizer(
        BASE_MODEL_CHOICES[args.base_model],
        use_lora=True,
        resume_from=args.adapter,
        tokenizer_from=tokenizer_from,
    )
    prompts = [val_ds[i]["prompt"] for i in splits["kl_prompts"][: int(args.kl_prompts)]]
    stats = estimate_val_kl_mc(
        policy,
        ref,
        tokenizer,
        prompts,
        device,
        num_samples_per_prompt=int(args.kl_samples),
        max_new_tokens=128,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        use_chat_template=USE_CHAT_TEMPLATE,
        precision=args.logprob_precision,
    )
    payload = {"adapter": os.path.abspath(args.adapter), "n_prompts": len(prompts), **stats}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
