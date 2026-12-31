# -*- coding: utf-8 -*-
"""Dynamic DPO / Dynamic Normalized DPO loop. Does not change train_dpo_sft."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from config.base_config import USE_CHAT_TEMPLATE
from utils.dpo_sft_checkpoint import (
    disk_snapshot,
    estimate_next_write_bytes,
    format_disk,
    parse_step_list,
    require_free_space,
    save_adapter_snapshot,
)
from utils.dpo_sft_grads import grad_list_norm, trainable_parameters
from utils.dpo_sft_schedule import linear_decay_factor
from utils.dpo_sft_splits import ensure_fixed_splits, rows_to_batch, save_json
from utils.losses.dpo_sft import (
    LEGACY_NLL_CAP,
    LOG2,
    forward_pair_logps,
    pair_nll_beta1_exact_values,
    pair_nll_beta1_legacy_values,
    reduce_losses,
)
from utils.lsc_dpo_checkpoint import (
    confirmed_pair_step,
    list_step_checkpoints,
    replace_lsc_latest,
    save_step_checkpoint,
    step_ckpt_dir,
    tokenizer_names,
    write_pair_confirmed,
)
from utils.lsc_dpo_controller import LSCController
from utils.lsc_dpo_ipc import PairBetaChannel, PairIPCError, batch_index_hash, negotiate_pair_run_id
from utils.lsc_dpo_shadow import ShadowAdamW, current_grads, shadow_diagnostics
from utils.metrics.val_kl_mc import KL_ESTIMATOR_VERSION
from utils.training_dpo_sft import (
    _Csv,
    _Logger,
    _frozen_rng,
    _git_commit,
    _gpu_gb,
    _grad_norm_and_clip,
    _load_rng,
    _lora_record,
    _save_rng,
    _sha256_json,
    _truncate_step_logs,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_VERSION = "lsc_dpo_v1"
EXAMPLE_SUBSET_STEPS = (0, 100, 200, 300, 400, 500)
EXAMPLE_FULL_STEPS = (0, 500)

STEP_FIELDS = [
    "global_step",
    "seed",
    "role",
    "beta_prev",
    "beta_t",
    "controller_active",
    "controller_signal",
    "scaled_margin",
    "reference_adjusted_margin",
    "gradient_norm",
    "adaptive_update_norm",
    "learning_rate",
    "standard_dpo_loss",
    "centered_normalized_dpo_loss",
    "total_loss",
    "Q",
    "cosine_uB_uN",
    "sign_flip_fraction",
    "relative_error",
    "adaptive_update_norm_N",
    "sqrt_vhat_over_eps_B_mean",
    "sqrt_vhat_over_eps_B_p10",
    "sqrt_vhat_over_eps_B_p50",
    "sqrt_vhat_over_eps_B_p90",
    "frac_sqrt_vhat_le_eps_B",
    "sqrt_vhat_over_eps_N_mean",
    "sqrt_vhat_over_eps_N_p10",
    "sqrt_vhat_over_eps_N_p50",
    "sqrt_vhat_over_eps_N_p90",
    "frac_sqrt_vhat_le_eps_N",
    "gpu_memory_gb",
    "elapsed_sec",
]


def _fixed_split_path() -> str:
    return os.path.join(REPO_ROOT, "experiments", "dpo_sft_coupling", "fixed_split.json")


def _pair_output_dirs(args) -> Dict[str, str]:
    parent = os.path.dirname(os.path.abspath(args.output_dir))
    seed = int(args.seed)
    return {
        "B": os.path.join(parent, f"hsteer_4b_batch24_lr1e6_dynamic_dpo_seed_{seed}"),
        "C": os.path.join(parent, f"hsteer_4b_batch24_lr1e6_dynamic_normalized_dpo_seed_{seed}"),
    }


def resolve_resume_dir(args) -> Optional[str]:
    if not bool(getattr(args, "resume", False)):
        return None
    dirs = _pair_output_dirs(args)
    confirmed = confirmed_pair_step(dirs["B"], dirs["C"])
    requested = getattr(args, "resume_step", None)
    step = confirmed if requested is None else int(requested)
    if requested is not None and int(requested) != confirmed:
        raise RuntimeError(
            f"resume-step {requested} != last mutually confirmed checkpoint {confirmed}"
        )
    if step <= 0:
        return None
    path = step_ckpt_dir(os.path.abspath(args.output_dir), step)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"missing confirmed checkpoint {path}")
    return path


def _reset_fresh_run_logs(output_dir: str) -> None:
    for name in ("train.log", "train_steps.csv", "val_metrics.csv"):
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            os.remove(path)


def train_lsc_dpo(args) -> None:
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets
    from utils.models import load_models_and_tokenizer
    from utils.seed import set_seed
    from utils.training import ensure_output_dir_lock

    if args.dataset != "helpsteer3":
        raise ValueError("lsc_dpo_steer is wired to HelpSteer3-Preference only")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if float(args.grad_clip_norm) != 0.0:
        raise ValueError("this experiment keeps gradient clipping disabled")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    ensure_output_dir_lock(output_dir)
    resuming = bool(getattr(args, "resume", False))
    if not resuming:
        _reset_fresh_run_logs(output_dir)
    log = _Logger(os.path.join(output_dir, "train.log"))
    proposed_run_id = str(args.run_id)
    args.run_id = negotiate_pair_run_id(
        args.pair_dir,
        role=args.role,
        seed=int(args.seed),
        proposed_run_id=proposed_run_id,
        resume=resuming,
    )
    log(f"pair run_id={args.run_id} proposed={proposed_run_id}")
    channel = PairBetaChannel(
        args.pair_dir,
        role=args.role,
        seed=int(args.seed),
        run_id=str(args.run_id),
        timeout_sec=float(args.ipc_timeout_sec),
    )

    try:
        _train_lsc_dpo_inner(args, output_dir, log, channel)
    except Exception as exc:
        channel.publish_error(f"{type(exc).__name__}: {exc}")
        log(f"Run status: FAIL {type(exc).__name__}: {exc}")
        raise


def _train_lsc_dpo_inner(args, output_dir: str, log, channel: PairBetaChannel) -> None:
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets
    from utils.models import load_models_and_tokenizer
    from utils.seed import set_seed
    from utils.training_dpo_sft import _truncate_step_logs as truncate_logs

    load_from = resolve_resume_dir(args)
    resuming = load_from is not None
    set_seed(int(args.seed))
    log(f"Loading HelpSteer3-Preference (seed={args.seed}, role={args.role}, resume={resuming})")
    train_ds, val_ds = build_dpo_datasets()
    need = int(args.max_steps) * int(args.batch_size)
    if need > len(train_ds):
        raise ValueError(f"max_steps*batch_size={need} exceeds train size {len(train_ds)}")

    model_name = BASE_MODEL_CHOICES[args.base_model]
    precision = getattr(args, "logprob_precision", "fp32")
    tokenizer, policy, ref, device = load_models_and_tokenizer(
        model_name,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        resume_from=load_from if resuming else None,
        tokenizer_from=output_dir if resuming else None,
    )
    if device != "cuda" and not bool(getattr(args, "allow_cpu", False)):
        raise RuntimeError("LSC DPO training requires CUDA")
    policy.train()
    if not os.path.isfile(os.path.join(output_dir, "tokenizer.json")):
        tokenizer.save_pretrained(output_dir)
        log(f"Wrote tokenizer once to {output_dir}")

    order_path = os.path.join(output_dir, "train_order.pt")
    if os.path.isfile(order_path):
        order = torch.load(order_path, map_location="cpu", weights_only=False).tolist()
    else:
        from utils.dpo_sft_splits import train_permutation

        order = train_permutation(len(train_ds), int(args.seed))
        torch.save(torch.tensor(order, dtype=torch.long), order_path)
    if len(order) != len(train_ds):
        raise RuntimeError("train_order.pt does not match the dataset length")

    params = trainable_parameters(policy)
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=float(args.lr),
        betas=(0.9, 0.999),
        eps=float(args.adam_eps),
        weight_decay=float(args.weight_decay),
    )
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: linear_decay_factor(int(step), int(args.max_steps)),
    )
    controller = LSCController(
        beta0=float(args.beta0),
        z_target=float(args.z_target),
        gain=float(args.gain),
        tau_start=float(args.tau_start),
    )
    shadow = ShadowAdamW(params, betas=(0.9, 0.999), eps=float(args.adam_eps)) if args.role == "B" else None
    start_step = 0
    elapsed_before = 0.0
    if resuming:
        optimizer.load_state_dict(
            torch.load(os.path.join(load_from, "optimizer.pt"), map_location="cpu", weights_only=False)
        )
        blob = torch.load(os.path.join(load_from, "trainer_state.pt"), map_location="cpu", weights_only=False)
        start_step = int(blob["global_step"])
        elapsed_before = float(blob.get("elapsed_sec", 0.0))
        if "scheduler" in blob:
            scheduler.load_state_dict(blob["scheduler"])
        controller.load_state_dict(blob["controller"])
        if args.role == "B":
            shadow.load_state_dict(
                torch.load(os.path.join(load_from, "shadow_adam.pt"), map_location="cpu", weights_only=False)
            )
        _load_rng(blob)
        log(f"Resumed at global_step={start_step} from {load_from}")

    splits = ensure_fixed_splits(
        _fixed_split_path(),
        n_train=len(train_ds),
        n_val=len(val_ds),
        batch_size=int(args.batch_size),
        val_subset=int(args.val_subset_size),
        kl_prompts=int(args.kl_prompts),
    )
    lora = _lora_record(policy)
    config = {
        "loss_mode": args.loss_mode,
        "role": args.role,
        "run_id": str(args.run_id),
        "beta": float(args.beta0),
        "beta0": float(args.beta0),
        "z_target": float(args.z_target),
        "gain": float(args.gain),
        "tau_start": float(args.tau_start),
        "sft_weight": 0.0,
        "max_steps": int(args.max_steps),
        "seed": int(args.seed),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "dataset": "helpsteer3",
        "model": model_name,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "max_prompt_len": 768,
        "max_full_len": 1536,
        "precision": "bf16",
        "logprob_precision": precision,
        "kl_estimator_version": KL_ESTIMATOR_VERSION,
        "metrics_version": METRICS_VERSION,
        "optimizer": "AdamW",
        "adam_betas": [0.9, 0.999],
        "adam_eps": float(args.adam_eps),
        "weight_decay": float(args.weight_decay),
        "grad_clip_norm": float(args.grad_clip_norm),
        "lr_schedule": "linear",
        "warmup_steps": max(10, int(args.max_steps) // 20),
        "first_step_lr_is_zero": True,
        "lora": lora,
        "use_chat_template": bool(USE_CHAT_TEMPLATE),
        "fixed_split": _fixed_split_path(),
        "git_commit": _git_commit(),
        "train_order_sha256": _sha256_json(order),
        "val_subset_sha256": _sha256_json(splits["val_subset"]),
        "pair_dir": os.path.abspath(args.pair_dir),
        "output_dir": output_dir,
    }
    save_json(os.path.join(output_dir, "config.json"), config)
    log("config " + json.dumps(config, sort_keys=True))

    if resuming:
        truncate_logs(output_dir, start_step)
        _truncate_lsc_logs(output_dir, start_step)

    step_csv = _Csv(os.path.join(output_dir, "train_steps.csv"), STEP_FIELDS)
    val_csv = _Csv(
        os.path.join(output_dir, "val_metrics.csv"),
        [
            "global_step",
            "split",
            "n_pairs",
            "pair_nll_beta1",
            "pair_nll_beta1_legacy",
            "pair_nll_beta1_exact",
            "pair_nll_legacy_cap_frac",
            "pair_nll_exact_minus_legacy",
            "pair_nll_median",
            "pair_nll_p90",
            "pair_nll_p99",
            "pair_accuracy",
            "reference_adjusted_accuracy",
            "margin_mean",
            "margin_median",
            "margin_std",
            "margin_p10",
            "margin_p90",
            "chosen_nll_per_token",
            "rejected_nll_per_token",
            "chosen_logps",
            "rejected_logps",
            "chosen_logps_change_vs_ref",
            "rejected_logps_change_vs_ref",
            "standard_dpo_loss",
            "centered_normalized_dpo_loss",
            "kl_per_token",
            "kl_per_sequence",
            "kl_total_tokens",
            "kl_total_sequences",
            "kl_generation_temperature",
            "kl_generation_top_k",
            "kl_generation_top_p",
            "kl_estimator_version",
        ],
    )

    t0 = time.perf_counter()

    def elapsed() -> float:
        return elapsed_before + (time.perf_counter() - t0)

    def batch_indices(step: int) -> List[int]:
        start = step * int(args.batch_size)
        return list(order[start : start + int(args.batch_size)])

    @torch.no_grad()
    def eval_indices(indices: Sequence[int], save_examples: bool = False) -> dict:
        sums = {key: 0.0 for key in (
            "nll", "nll_exact", "acc", "ref_acc", "dpo", "centered",
            "chosen_lp", "rejected_lp", "chosen_nll", "rejected_nll",
            "chosen_change", "rejected_change", "cap", "gap",
        )}
        deltas = []
        legacy_vals = []
        exact_vals = []
        example_rows = []
        n = 0
        bs = int(args.batch_size)
        for start in range(0, len(indices), bs):
            chunk = list(indices[start : start + bs])
            chosen, rejected, ref_c, ref_r, clen, rlen = forward_pair_logps(
                rows_to_batch(val_ds, chunk),
                tokenizer,
                policy,
                ref,
                device,
                use_chat_template=USE_CHAT_TEMPLATE,
                precision=precision,
            )
            # Validation keeps the static beta0. The controller is not updated.
            _loss, parts = reduce_losses(
                chosen,
                rejected,
                ref_c,
                ref_r,
                clen,
                rlen,
                mode="pure_dpo",
                beta=float(args.beta0),
                beta0=float(args.beta0),
                sft_weight=0.0,
            )
            b = int(chosen.shape[0])
            legacy = pair_nll_beta1_legacy_values(chosen, rejected).detach().float().cpu()
            exact = pair_nll_beta1_exact_values(chosen, rejected).detach().float().cpu()
            diff = (chosen - rejected).detach().float().cpu()
            delta = parts["delta"].detach().float().cpu()
            sums["nll"] += float(legacy.sum())
            sums["nll_exact"] += float(exact.sum())
            sums["acc"] += float((diff > 0).float().sum())
            sums["ref_acc"] += float((delta > 0).float().sum())
            sums["dpo"] += float(parts["dpo_mean"]) * b
            sums["centered"] += float(parts["centered_normalized_dpo"]) * b
            sums["chosen_lp"] += float(chosen.detach().float().sum())
            sums["rejected_lp"] += float(rejected.detach().float().sum())
            sums["chosen_nll"] += float(parts["sft_mean"]) * b
            sums["rejected_nll"] += float(parts["rejected_nll_mean"]) * b
            sums["chosen_change"] += float((chosen - ref_c).detach().float().sum())
            sums["rejected_change"] += float((rejected - ref_r).detach().float().sum())
            sums["cap"] += float((diff < -LEGACY_NLL_CAP).float().sum())
            sums["gap"] += float((exact - legacy).sum())
            deltas.append(delta)
            legacy_vals.append(legacy)
            exact_vals.append(exact)
            if save_examples:
                chosen_len = clen.detach().float().cpu()
                rejected_len = rlen.detach().float().cpu()
                for j, index in enumerate(chunk):
                    c_len = float(chosen_len[j])
                    r_len = float(rejected_len[j])
                    c_ok = c_len > 0
                    r_ok = r_len > 0
                    c_lp = float(chosen[j].detach().float())
                    r_lp = float(rejected[j].detach().float())
                    rc_lp = float(ref_c[j].detach().float())
                    rr_lp = float(ref_r[j].detach().float())
                    c_nll = (-c_lp / c_len) if c_ok else float("nan")
                    r_nll = (-r_lp / r_len) if r_ok else float("nan")
                    rc_nll = (-rc_lp / c_len) if c_ok else float("nan")
                    rr_nll = (-rr_lp / r_len) if r_ok else float("nan")
                    example_rows.append(
                        {
                            "index": int(index),
                            "chosen_logps": c_lp,
                            "rejected_logps": r_lp,
                            "ref_chosen_logps": rc_lp,
                            "ref_rejected_logps": rr_lp,
                            "pair_nll_beta1_legacy": float(legacy[j]),
                            "pair_nll_beta1_exact": float(exact[j]),
                            "margin": float(delta[j]),
                            "chosen_length": c_len,
                            "rejected_length": r_len,
                            "chosen_length_valid": int(c_ok),
                            "rejected_length_valid": int(r_ok),
                            "chosen_nll_per_token": c_nll,
                            "rejected_nll_per_token": r_nll,
                            "ref_chosen_nll_per_token": rc_nll,
                            "ref_rejected_nll_per_token": rr_nll,
                            "chosen_logps_change_vs_ref": c_lp - rc_lp,
                            "rejected_logps_change_vs_ref": r_lp - rr_lp,
                            "chosen_nll_change_vs_ref": (c_nll - rc_nll) if c_ok else float("nan"),
                            "rejected_nll_change_vs_ref": (r_nll - rr_nll) if r_ok else float("nan"),
                            "pair_correct": int(c_lp > r_lp),
                            "reference_adjusted_correct": int(float(delta[j]) > 0),
                        }
                    )
            n += b
        delta = torch.cat(deltas) if deltas else torch.zeros(0)
        exact_all = torch.cat(exact_vals) if exact_vals else torch.zeros(0)
        inv = 1.0 / max(1, n)

        def _quantile(values: torch.Tensor, q: float) -> float:
            if values.numel() == 0:
                return float("nan")
            return float(torch.quantile(values, q))

        metrics = {
            "n_pairs": n,
            "pair_nll_beta1": sums["nll"] * inv,
            "pair_nll_beta1_legacy": sums["nll"] * inv,
            "pair_nll_beta1_exact": sums["nll_exact"] * inv,
            "pair_nll_legacy_cap_frac": sums["cap"] * inv,
            "pair_nll_exact_minus_legacy": sums["gap"] * inv,
            "pair_nll_median": _quantile(exact_all, 0.5),
            "pair_nll_p90": _quantile(exact_all, 0.9),
            "pair_nll_p99": _quantile(exact_all, 0.99),
            "pair_accuracy": sums["acc"] * inv,
            "reference_adjusted_accuracy": sums["ref_acc"] * inv,
            "margin_mean": float(delta.mean()) if delta.numel() else float("nan"),
            "margin_median": float(delta.median()) if delta.numel() else float("nan"),
            "margin_std": float(delta.std(unbiased=False)) if delta.numel() else float("nan"),
            "margin_p10": _quantile(delta, 0.1),
            "margin_p90": _quantile(delta, 0.9),
            "chosen_nll_per_token": sums["chosen_nll"] * inv,
            "rejected_nll_per_token": sums["rejected_nll"] * inv,
            "chosen_logps": sums["chosen_lp"] * inv,
            "rejected_logps": sums["rejected_lp"] * inv,
            "chosen_logps_change_vs_ref": sums["chosen_change"] * inv,
            "rejected_logps_change_vs_ref": sums["rejected_change"] * inv,
            "standard_dpo_loss": sums["dpo"] * inv,
            "centered_normalized_dpo_loss": sums["centered"] * inv,
        }
        if save_examples:
            metrics["_examples"] = example_rows
        return metrics

    def maybe_kl(step: int) -> dict:
        run_end = step == int(args.max_steps) and int(args.max_steps) >= 500
        empty = {
            "kl_per_token": None,
            "kl_per_sequence": None,
            "kl_total_tokens": None,
            "kl_total_sequences": None,
            "kl_generation_temperature": None,
            "kl_generation_top_k": None,
            "kl_generation_top_p": None,
            "kl_estimator_version": None,
        }
        if args.skip_kl or not (step == 0 or run_end):
            return empty
        from utils.metrics import estimate_val_kl_mc

        prompts = [val_ds[i]["prompt"] for i in splits["kl_prompts"][: int(args.kl_prompts)]]
        log(f"[step {step}] validation KL_MC prompts={len(prompts)} samples={int(args.kl_samples)}")
        with torch.no_grad():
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
                prompt_batch_size=4,
                show_progress=False,
                precision=precision,
                log_fn=log,
            )
        torch.cuda.empty_cache()
        log(
            f"[step {step}] validation KL_MC per_token={stats['kl_per_token']:.8g} "
            f"per_sequence={stats['kl_per_sequence']:.8g} "
            f"tokens={int(stats['kl_total_tokens'])} seqs={int(stats['kl_total_sequences'])}"
        )
        return {key: stats[key] for key in empty}

    def validate(step: int) -> None:
        def _run():
            policy.eval()
            full = step == 0 or (step == int(args.max_steps) and int(args.max_steps) >= 500)
            subset = list(splits["val_subset"])
            cap = int(getattr(args, "max_val_pairs", 0) or 0)
            if cap > 0:
                subset = subset[:cap]
            subsets = [("subset512", subset)]
            if full:
                everything = list(range(len(val_ds)))
                if cap > 0:
                    everything = everything[:cap]
                subsets.append(("full", everything))
            kl = maybe_kl(step) if full else maybe_kl(-1)
            for name, indices in subsets:
                save_examples = (
                    (name == "full" and step in EXAMPLE_FULL_STEPS)
                    or (name == "subset512" and step in EXAMPLE_SUBSET_STEPS)
                )
                if cap > 0:
                    save_examples = False
                metrics = eval_indices(indices, save_examples=save_examples)
                examples = metrics.pop("_examples", None)
                row = {"global_step": step, "split": name}
                row.update(metrics)
                if kl["kl_per_token"] is not None:
                    row.update(kl)
                val_csv.write(row)
                if examples is not None:
                    payload = {key: np.asarray([item[key] for item in examples]) for key in examples[0]}
                    np.savez_compressed(
                        os.path.join(output_dir, f"val_examples_step{step:06d}_{name}.npz"),
                        **payload,
                    )
                log(
                    f"[step {step}] val {name} n={metrics['n_pairs']} "
                    f"pair_nll_beta1={metrics['pair_nll_beta1']:.4f} "
                    f"exact={metrics['pair_nll_beta1_exact']:.4f} "
                    f"acc={metrics['pair_accuracy']:.4f} "
                    f"margin_mean={metrics['margin_mean']:.4f} "
                    f"chosen_nll={metrics['chosen_nll_per_token']:.4f}"
                )
            policy.train()

        with _frozen_rng():
            _run()

    def save_checkpoint(step: int) -> None:
        adapter_guess = 140 * 1024 * 1024
        latest_bytes = disk_snapshot(output_dir)["latest_bytes"]
        next_write = estimate_next_write_bytes(latest_bytes, adapter_guess, concurrent_writers=8)
        log(format_disk(disk_snapshot(output_dir), next_write))
        require_free_space(output_dir, float(getattr(args, "min_free_disk_gb", 8.0)), next_write)

        def _write(tmp_dir: str) -> None:
            policy.save_pretrained(tmp_dir)
            torch.save(optimizer.state_dict(), os.path.join(tmp_dir, "optimizer.pt"))
            payload = {
                "global_step": int(step),
                "elapsed_sec": elapsed(),
                "scheduler": scheduler.state_dict(),
                "controller": controller.state_dict(),
                "role": args.role,
                "seed": int(args.seed),
                "run_id": str(args.run_id),
                "train_order_sha256": config["train_order_sha256"],
            }
            _save_rng(os.path.join(tmp_dir, "trainer_state.pt"), payload)
            if args.role == "B":
                torch.save(shadow.state_dict(), os.path.join(tmp_dir, "shadow_adam.pt"))
            for name in tokenizer_names():
                stale = os.path.join(tmp_dir, name)
                if os.path.isfile(stale):
                    os.remove(stale)

        latest = replace_lsc_latest(output_dir, _write, require_shadow=(args.role == "B"))
        save_step_checkpoint(
            output_dir,
            step,
            latest,
            keep_last=int(getattr(args, "checkpoint_keep_last", 2)),
        )
        channel.publish_checkpoint(step)
        channel.wait_partner_checkpoint(step)
        dirs = _pair_output_dirs(args)
        confirmed = confirmed_pair_step(dirs["B"], dirs["C"])
        if confirmed == int(step):
            write_pair_confirmed(args.pair_dir, confirmed, str(args.run_id), int(args.seed))
            log(f"[step {step}] pair confirmed checkpoint")
        log(f"[step {step}] checkpoint {latest}")
        adapter_steps = parse_step_list(getattr(args, "save_adapter_steps", "200,300,500"))
        if int(step) in adapter_steps:
            save_adapter_snapshot(
                policy,
                output_dir,
                step,
                {
                    "global_step": int(step),
                    "loss_mode": args.loss_mode,
                    "role": args.role,
                    "beta_t": float(controller.beta_prev),
                    "seed": int(args.seed),
                },
            )
            log(f"[step {step}] adapter snapshot")

    global_step = start_step
    log(
        f"train_lsc_dpo start role={args.role} mode={args.loss_mode} "
        f"beta0={args.beta0} max_steps={args.max_steps} from_step={global_step} "
        f"run_id={args.run_id}"
    )
    require_free_space(
        output_dir,
        float(getattr(args, "min_free_disk_gb", 8.0)),
        estimate_next_write_bytes(0, 140 * 1024 * 1024, concurrent_writers=8),
    )
    if global_step == 0:
        validate(0)

    while global_step < int(args.max_steps):
        indices = batch_indices(global_step)
        digest = batch_index_hash(indices)
        batch = rows_to_batch(train_ds, indices)
        optimizer.zero_grad(set_to_none=True)
        chosen, rejected, ref_c, ref_r, clen, rlen = forward_pair_logps(
            batch,
            tokenizer,
            policy,
            ref,
            device,
            use_chat_template=USE_CHAT_TEMPLATE,
            precision=precision,
        )
        delta = (chosen.float() - rejected.float()) - (ref_c.float() - ref_r.float())
        train_step = global_step + 1
        if args.role == "B":
            ctrl = controller.step(delta)
            channel.publish_beta(
                train_step,
                {
                    **ctrl,
                    "batch_hash": digest,
                },
            )
            channel.wait_ack(train_step, digest)
        else:
            received = channel.wait_beta(train_step, digest)
            ctrl = controller.apply_received(received)
            channel.publish_ack(train_step, digest)
        beta_t = float(ctrl["beta_t"])
        mode = "pure_dpo" if args.role == "B" else "normalized_sft"
        loss, parts = reduce_losses(
            chosen,
            rejected,
            ref_c,
            ref_r,
            clen,
            rlen,
            mode=mode,
            beta=beta_t,
            beta0=float(args.beta0),
            sft_weight=0.0,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {train_step}")
        loss.backward()
        preclip, _clip_coef = _grad_norm_and_clip(params, float(args.grad_clip_norm))
        lr_used = float(optimizer.param_groups[0]["lr"])
        grads = current_grads(params)
        diag = {}
        if args.role == "B":
            diag = shadow_diagnostics(
                params=params,
                optimizer=optimizer,
                shadow=shadow,
                grads=grads,
                beta0=float(args.beta0),
                beta_t=beta_t,
                lr=lr_used,
            )
            adaptive_norm = float(diag["adaptive_update_norm_B"])
        else:
            from utils.lsc_dpo_shadow import adaptive_update_from_optimizer
            from utils.dpo_sft_grads import l2_norm

            adaptive_norm = l2_norm(
                adaptive_update_from_optimizer(params, grads, optimizer, lr=lr_used)
            )
        optimizer.step()
        scheduler.step()
        global_step = train_step
        row = {
            "global_step": global_step,
            "seed": int(args.seed),
            "role": args.role,
            "beta_prev": ctrl["beta_prev"],
            "beta_t": ctrl["beta_t"],
            "controller_active": int(bool(ctrl["controller_active"])),
            "controller_signal": ctrl["controller_signal"],
            "scaled_margin": ctrl["scaled_margin"],
            "reference_adjusted_margin": float(parts["delta"].detach().mean()),
            "gradient_norm": preclip,
            "adaptive_update_norm": adaptive_norm,
            "learning_rate": lr_used,
            "standard_dpo_loss": float(parts["dpo_mean"].detach()),
            "centered_normalized_dpo_loss": float(parts["centered_normalized_dpo"].detach()),
            "total_loss": float(loss.detach()),
            "gpu_memory_gb": _gpu_gb(),
            "elapsed_sec": elapsed(),
        }
        row.update(diag)
        step_csv.write(row)
        if global_step % int(args.log_every) == 0:
            log(
                f"[step {global_step}] role={args.role} lr={lr_used:.3e} "
                f"beta_t={beta_t:.6g} active={int(bool(ctrl['controller_active']))} "
                f"loss={row['total_loss']:.4f} dpo={row['standard_dpo_loss']:.4f} "
                f"margin={row['reference_adjusted_margin']:.4f} grad_norm={preclip:.4e}"
            )
        if global_step % int(args.val_every) == 0 or global_step == int(args.max_steps):
            validate(global_step)
        save_every = int(getattr(args, "save_every", 50))
        if global_step % save_every == 0 or global_step == int(args.max_steps):
            save_checkpoint(global_step)

    log("Run status: SUCCESS")
    log(f"Run duration: {elapsed() / 3600.0:.2f}h")
    log(f"max_vram_gb={_gpu_gb():.3f}")
    step_csv.close()
    val_csv.close()


def _truncate_lsc_logs(output_dir: str, start_step: int) -> None:
    _truncate_step_logs(output_dir, start_step)
