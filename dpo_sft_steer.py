# -*- coding: utf-8 -*-
"""CLI for the DPO+SFT coupling pilot. Old steer entry points are unchanged."""
from __future__ import annotations

import argparse
import os

from utils.dpo_sft_schedule import default_output_dir
from utils.losses.dpo_sft import LOSS_MODES

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="HelpSteer3 Qwen3-4B DPO+SFT coupling pilot")
    parser.add_argument("--loss-mode", required=True, choices=LOSS_MODES)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--beta0", type=float, default=0.1)
    parser.add_argument("--sft-weight", type=float, required=True)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--gradient-diagnostics-interval", type=int, default=50)
    parser.add_argument("--gradient-diagnostics-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-root", default=REPO_ROOT)
    parser.add_argument("--print-output-dir", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--base-model", default="4b")
    parser.add_argument("--dataset", default="helpsteer3")
    parser.add_argument("--grad-clip-norm", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--val-subset-size", type=int, default=512)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--kl-prompts", type=int, default=128)
    parser.add_argument("--kl-samples", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--skip-kl", action="store_true")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--save-adapter-steps", default="200,300,500")
    parser.add_argument("--min-free-disk-gb", type=float, default=8.0)
    parser.add_argument("--checkpoint-keep-last", type=int, default=1)
    parser.add_argument("--logprob-precision", choices=("fp32", "legacy"), default="fp32")
    parser.add_argument("--lambda0-json", default=None)
    parser.add_argument(
        "--calibration-model-seed",
        type=int,
        default=None,
        help="Model seed of the saved lambda0 calibration. Required when it differs from --seed.",
    )
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument(
        "--max-val-pairs",
        type=int,
        default=0,
        help="Cap validation pairs. 0 uses 512 and, at steps 0 and 500, the full set.",
    )
    args = parser.parse_args(argv)
    if args.beta <= 0 or args.beta0 <= 0:
        parser.error("beta and beta0 must be > 0")
    if args.sft_weight < 0:
        parser.error("sft-weight must be >= 0")
    if args.output_dir is None:
        args.output_dir = default_output_dir(
            args.output_root,
            loss_mode=args.loss_mode,
            beta=args.beta,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed,
            model_tag=args.base_model,
        )
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.print_output_dir:
        print(args.output_dir)
        return
    from utils.training_dpo_sft import train_dpo_sft

    train_dpo_sft(args)


if __name__ == "__main__":
    main()
