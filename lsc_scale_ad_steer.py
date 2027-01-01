# -*- coding: utf-8 -*-
"""CLI for static DPO (A) versus scale-only DPO (D), plus A/A diagnostics.

CUBLAS_WORKSPACE_CONFIG is applied before torch is imported in strict mode.
Old B/C entry points stay unchanged.
"""
from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _peek_determinism(argv) -> str:
    args = list(sys.argv[1:] if argv is None else argv)
    mode = "legacy"
    for index, item in enumerate(args):
        if item == "--determinism-mode" and index + 1 < len(args):
            mode = str(args[index + 1]).lower()
        elif item.startswith("--determinism-mode="):
            mode = item.split("=", 1)[1].lower()
    return mode


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="HelpSteer3 Qwen3-4B scale-only A/D pair")
    parser.add_argument("--role", required=True, choices=("A", "D"))
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--pair-kind", choices=("ad", "aa"), default=None)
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
    parser.add_argument("--replay-root", default=None)
    parser.add_argument("--replay-csv", default=None)
    parser.add_argument("--synthetic-replay", action="store_true")
    parser.add_argument("--synthetic-first-active", type=int, default=3)
    parser.add_argument("--synthetic-beta", type=float, default=0.3)
    parser.add_argument("--determinism-mode", choices=("legacy", "strict"), default="legacy")
    parser.add_argument("--diag-level", choices=("light", "heavy"), default="light")
    args = parser.parse_args(argv)
    args.role = str(args.role).upper()
    if args.pair_kind is None:
        args.pair_kind = "aa" if args.worker_id in ("A0", "A1") else "ad"
    if args.worker_id is None:
        args.worker_id = args.role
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
            "lsc_scale_ad_v1",
            str(args.experiment_id),
            f"seed_{int(args.seed)}",
            str(args.worker_id),
        )
    if args.pair_dir is None:
        args.pair_dir = os.path.join(
            args.output_root,
            "checkpoints",
            "hsteer",
            "4b",
            "lsc_scale_ad_v1",
            str(args.experiment_id),
            f"pair_seed_{int(args.seed)}",
        )
    args.loss_mode = "static_dpo" if args.role == "A" else "scale_only_dpo"
    args.beta = float(args.beta0)
    return args


def main(argv=None) -> None:
    mode = _peek_determinism(argv)
    if mode == "strict":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args = parse_args(argv)
    if args.print_output_dir:
        print(args.output_dir)
        return
    from utils.training_lsc_scale import train_lsc_scale

    train_lsc_scale(args)


if __name__ == "__main__":
    main()
