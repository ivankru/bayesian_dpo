# -*- coding: utf-8 -*-
"""CLI for Dynamic DPO vs Dynamic Normalized DPO. Old entry points stay unchanged."""
from __future__ import annotations

import argparse
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
ROLES = ("B", "C")
LOSS_MODES = {
    "B": "dynamic_dpo",
    "C": "dynamic_normalized_dpo",
}


def default_output_dir(output_root: str, role: str, seed: int, batch_size: int = 24, lr: float = 1e-6) -> str:
    mode = LOSS_MODES[str(role).upper()]
    lr_tag = "1e6" if abs(float(lr) - 1e-6) < 1e-18 else f"{float(lr):g}".replace(".", "_")
    name = f"hsteer_4b_batch{int(batch_size)}_lr{lr_tag}_{mode}_seed_{int(seed)}"
    return os.path.join(output_root, "checkpoints", "hsteer", "4b", "lsc_dpo_v1", name)


def default_pair_dir(output_root: str, seed: int) -> str:
    return os.path.join(output_root, "checkpoints", "hsteer", "4b", "lsc_dpo_v1", f"pair_seed_{int(seed)}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="HelpSteer3 Qwen3-4B Dynamic DPO pair")
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--attempt-id", default=None)
    parser.add_argument("--pair-dir", default=None)
    parser.add_argument("--fixed-split", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-root", default=REPO_ROOT)
    parser.add_argument("--print-output-dir", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-step", type=int, default=None)
    parser.add_argument("--beta0", type=float, default=0.1)
    parser.add_argument("--z-target", type=float, default=0.4)
    parser.add_argument("--gain", type=float, default=0.1)
    parser.add_argument("--tau-start", type=float, default=0.45)
    parser.add_argument("--max-steps", type=int, default=500)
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
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--skip-kl", action="store_true")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--save-adapter-steps", default="200,300,500")
    parser.add_argument("--min-free-disk-gb", type=float, default=8.0)
    parser.add_argument("--checkpoint-keep-last", type=int, default=2)
    parser.add_argument("--logprob-precision", choices=("fp32", "legacy"), default="fp32")
    parser.add_argument("--ipc-timeout-sec", type=float, default=7200.0)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--max-val-pairs", type=int, default=0)
    parser.add_argument("--diag-every", type=int, default=1)
    parser.add_argument("--shadow-diag", dest="shadow_diag", action="store_true", default=True)
    parser.add_argument("--no-shadow-diag", dest="shadow_diag", action="store_false")
    args = parser.parse_args(argv)
    args.role = str(args.role).upper()
    if args.beta0 <= 0:
        parser.error("beta0 must be > 0")
    if args.output_dir is None:
        args.output_dir = default_output_dir(
            args.output_root, args.role, args.seed, args.batch_size, args.lr
        )
    if args.pair_dir is None:
        args.pair_dir = default_pair_dir(args.output_root, args.seed)
    args.loss_mode = LOSS_MODES[args.role]
    args.beta = float(args.beta0)
    if not args.experiment_id:
        args.experiment_id = args.run_id
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.print_output_dir:
        print(args.output_dir)
        return
    from utils.training_lsc_dpo import train_lsc_dpo

    train_lsc_dpo(args)


if __name__ == "__main__":
    main()
