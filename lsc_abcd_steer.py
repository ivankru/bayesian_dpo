# -*- coding: utf-8 -*-
"""CLI for the synchronous A/B/C/D dynamic-beta experiment.

CUBLAS_WORKSPACE_CONFIG is applied before torch is imported. Old B/C and A/D
entry points stay unchanged.
"""
from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = "lsc_abcd_strict_v1"
ROLES = ("A", "B", "C", "D")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="HelpSteer3 Qwen3-4B A/B/C/D group")
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--attempt-id", default=None)
    parser.add_argument("--group-dir", default=None)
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
    parser.add_argument("--stop-after-steps", type=int, default=0)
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
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--save-adapter-steps", default="200,300,500")
    parser.add_argument("--min-free-disk-gb", type=float, default=8.0)
    parser.add_argument("--checkpoint-keep-last", type=int, default=2)
    parser.add_argument("--logprob-precision", choices=("fp32", "legacy"), default="fp32")
    parser.add_argument("--ipc-timeout-sec", type=float, default=7200.0)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--max-val-pairs", type=int, default=0)
    parser.add_argument("--determinism-mode", choices=("strict",), default="strict")
    parser.add_argument("--diag-level", choices=("light", "heavy"), default="light")
    parser.add_argument("--beta-schedule", default=None)
    args = parser.parse_args(argv)
    args.role = str(args.role).upper()
    if args.beta0 <= 0:
        parser.error("beta0 must be > 0")
    if not args.experiment_id:
        args.experiment_id = args.run_id
    if args.output_dir is None:
        args.output_dir = os.path.join(
            args.output_root,
            "checkpoints",
            "hsteer",
            "4b",
            PROTOCOL,
            str(args.experiment_id),
            f"seed_{int(args.seed)}",
            str(args.role),
        )
    if args.group_dir is None:
        args.group_dir = os.path.join(
            args.output_root,
            "checkpoints",
            "hsteer",
            "4b",
            PROTOCOL,
            str(args.experiment_id),
            f"seed_{int(args.seed)}",
            "ipc",
        )
    args.loss_mode = {
        "A": "static_dpo",
        "B": "dynamic_dpo",
        "C": "dynamic_normalized_dpo",
        "D": "scale_only_dpo",
    }[args.role]
    args.beta = float(args.beta0)
    args.protocol = PROTOCOL
    return args


def main(argv=None) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args = parse_args(argv)
    if args.print_output_dir:
        print(args.output_dir)
        return
    from utils.training_lsc_abcd import train_lsc_abcd

    train_lsc_abcd(args)


if __name__ == "__main__":
    main()
