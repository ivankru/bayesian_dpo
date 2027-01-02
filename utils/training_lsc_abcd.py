# -*- coding: utf-8 -*-
"""Synchronous A/B/C/D dynamic-beta DPO. One loop, four independent models."""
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
from utils.dpo_sft_grads import trainable_parameters
from utils.dpo_sft_schedule import linear_decay_factor
from utils.dpo_sft_splits import (
    ensure_fixed_splits,
    load_fixed_splits,
    rows_to_batch,
    save_json,
    train_permutation,
)
from utils.losses.dpo_sft import (
    LEGACY_NLL_CAP,
    forward_pair_logps,
    pair_nll_beta1_exact_values,
    pair_nll_beta1_legacy_values,
    reduce_losses,
)
from utils.lsc_abcd_loss import abcd_loss, expected_inside_and_multiplier, expected_total_loss
from utils.lsc_dpo_checkpoint import (
    read_pair_confirmed,
    replace_lsc_latest,
    require_free_inodes,
    save_step_checkpoint,
    step_ckpt_dir,
    tokenizer_names,
    validate_lsc_checkpoint,
    validated_group_step,
    write_pair_confirmed,
)
from utils.lsc_dpo_controller import LSCController
from utils.lsc_dpo_diag import (
    apply_determinism,
    batch_input_digest,
    file_sha256,
    git_provenance,
    grad_digests,
    hash_mapping,
    lora_digests,
    optimizer_digests,
    rng_digests,
    tensor_digest,
)
from utils.lsc_dpo_group_ipc import (
    FOLLOWER_ROLES,
    GROUP_ROLES,
    PROTOCOL,
    PUBLISHER,
    GroupBetaChannel,
    GroupIPCError,
    RoleLock,
    agree_group_start,
    batch_index_hash,
    negotiate_group_attempt,
)
from utils.lsc_dpo_pair import loss_mode_for_role
from utils.lsc_dpo_shadow import (
    ShadowAdamW,
    adamw_adaptive_updates,
    current_grads,
    shadow_diagnostics,
)
from utils.metrics.val_kl_mc import KL_ESTIMATOR_VERSION
from utils.output_dir_lock import ensure_output_dir_lock
from utils.training_dpo_sft import (
    _Csv,
    _Logger,
    _frozen_rng,
    _gpu_gb,
    _grad_norm_and_clip,
    _load_rng,
    _lora_record,
    _save_rng,
    _sha256_json,
    _truncate_step_logs,
)
from utils.training_lsc_dpo import (
    _attempt_id,
    _check_config_compatible,
    _experiment_id,
    _fixed_split_path,
    _reset_fresh_run_logs,
    math_norm_updates,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_VERSION = "lsc_abcd_strict_v1"
DEFAULT_TAU_START = 0.45
DEFAULT_Z_TARGET = 0.4
DEFAULT_GAIN = 0.1
EXAMPLE_SUBSET_STEPS = (0, 100, 200, 300, 400, 500)
EXAMPLE_FULL_STEPS = (0, 500)

STEP_FIELDS = [
    "global_step",
    "seed",
    "role",
    "worker_id",
    "experiment_id",
    "attempt_id",
    "batch_hash",
    "protocol",
    "beta_prev",
    "beta_t",
    "beta_inside",
    "loss_multiplier",
    "controller_active",
    "controller_signal",
    "learning_rate",
    "own_reference_adjusted_margin",
    "controller_reference_adjusted_margin",
    "standard_dpo_loss",
    "total_loss",
    "gradient_norm",
    "adaptive_update_norm",
    "lora_sha256",
    "rng_sha256",
    "git_commit",
    "train_order_sha256",
    "gpu_memory_gb",
    "elapsed_sec",
    "beta_source",
    "Q",
    "cosine_uB_uN",
    "cosine_valid",
    "comparison_valid",
    "comparison_invalid_reason",
    "sign_flip_fraction",
    "relative_error",
    "adaptive_update_norm_B",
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
    "quantiles_computed",
]


def _group_dirs(args) -> Dict[str, str]:
    seed_dir = os.path.dirname(os.path.abspath(args.output_dir))
    out = {role: os.path.join(seed_dir, role) for role in GROUP_ROLES}
    out["seed_dir"] = seed_dir
    out["ipc"] = os.path.abspath(args.group_dir)
    return out


def _parse_beta_schedule(raw) -> Optional[List[float]]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (list, tuple)):
        values = [float(item) for item in raw]
    else:
        values = [float(item) for item in str(raw).split(",") if str(item).strip()]
    if not values:
        return None
    for value in values:
        if value <= 0:
            raise ValueError(f"synthetic beta must be > 0, got {value}")
    return values


def _abcd_identity_ok(
    path: str,
    *,
    role: str,
    seed: int,
    experiment_id: str,
    tau_start: float,
    batch_size: int,
    max_steps: int,
    lr: float,
) -> None:
    cfg_path = os.path.join(path, "config.json")
    if not os.path.isfile(cfg_path):
        raise RuntimeError(f"{path} is missing config.json")
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    required = {
        "protocol": PROTOCOL,
        "determinism_mode": "strict",
        "role": role,
        "seed": int(seed),
        "experiment_id": str(experiment_id),
        "beta0": 0.1,
        "batch_size": int(batch_size),
        "max_steps": int(max_steps),
        "lr": float(lr),
        "sft_weight": 0.0,
        "tau_start": float(tau_start),
    }
    for key, expected in required.items():
        if key not in cfg or cfg.get(key) in (None, ""):
            raise RuntimeError(f"{path} missing required config field {key}")
        left = cfg.get(key)
        if isinstance(expected, float) or isinstance(left, float):
            if abs(float(left) - float(expected)) > 1e-12:
                raise RuntimeError(f"{path} {key}={left!r} != {expected!r}")
        elif str(left) != str(expected) and left != expected:
            raise RuntimeError(f"{path} {key}={left!r} != {expected!r}")
    if cfg.get("model") != "Qwen/Qwen3-4B-Instruct-2507":
        raise RuntimeError(f"{path} model={cfg.get('model')!r} is not the ABCD base model")


def resolve_abcd_resume_dir(args) -> Optional[str]:
    if not bool(getattr(args, "resume", False)):
        return None
    dirs = _group_dirs(args)
    experiment_id = str(args.experiment_id)
    confirmed_meta = read_pair_confirmed(dirs["seed_dir"])
    confirmed = validated_group_step(
        {role: dirs[role] for role in GROUP_ROLES},
        seed=int(args.seed),
        experiment_id=experiment_id,
    )
    if confirmed_meta is not None:
        stored = int(confirmed_meta.get("global_step", 0))
        stored_experiment = str(
            confirmed_meta.get("experiment_id") or confirmed_meta.get("run_id") or ""
        )
        stored_protocol = str(confirmed_meta.get("protocol") or "")
        if stored_experiment and stored_experiment != experiment_id:
            raise RuntimeError(
                f"confirmed.json experiment_id {stored_experiment!r} != {experiment_id!r}"
            )
        if stored_protocol and stored_protocol != PROTOCOL:
            raise RuntimeError(
                f"confirmed.json protocol {stored_protocol!r} != {PROTOCOL!r}"
            )
        if stored > 0 and stored != confirmed and confirmed <= 0:
            raise RuntimeError(
                f"confirmed.json step {stored} is not an intact group checkpoint"
            )
        if stored > 0 and confirmed > 0 and stored != confirmed:
            # Keep the last confirmed common point. Later incomplete writes
            # are ignored until the next successful group confirmation.
            confirmed = min(stored, confirmed) if confirmed > 0 else stored
            confirmed = validated_group_step(
                {role: dirs[role] for role in GROUP_ROLES},
                seed=int(args.seed),
                experiment_id=experiment_id,
            )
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
    validate_lsc_checkpoint(
        path,
        role=args.role,
        seed=int(args.seed),
        experiment_id=experiment_id,
        expected_step=step,
        require_shadow=(args.role == "B"),
        require_controller=(args.role == "B"),
        worker_id=args.role,
    )
    return path


def _rollback_outputs(output_dir: str, start_step: int) -> None:
    _truncate_step_logs(output_dir, start_step)
    for name in os.listdir(output_dir):
        if name.startswith("val_examples_step") and name.endswith(".npz"):
            try:
                step = int(name.split("_")[2].replace("step", ""))
            except (IndexError, ValueError):
                continue
            if step > int(start_step):
                os.remove(os.path.join(output_dir, name))
    adapters = os.path.join(output_dir, "adapters")
    if os.path.isdir(adapters):
        for name in os.listdir(adapters):
            if not name.startswith("step_"):
                continue
            try:
                step = int(name.split("_", 1)[1])
            except ValueError:
                continue
            if step > int(start_step):
                path = os.path.join(adapters, name)
                if os.path.isdir(path):
                    import shutil

                    shutil.rmtree(path)


def train_lsc_abcd(args) -> None:
    if args.dataset != "helpsteer3":
        raise ValueError("lsc_abcd_steer is wired to HelpSteer3-Preference only")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if float(args.grad_clip_norm) != 0.0:
        raise ValueError("this experiment keeps gradient clipping disabled")
    mode = str(getattr(args, "determinism_mode", "strict") or "strict").lower()
    if mode != "strict":
        raise ValueError("lsc_abcd_strict_v1 requires determinism_mode=strict")
    args.role = str(args.role).upper()
    if args.role not in GROUP_ROLES:
        raise ValueError(f"unknown ABCD role {args.role!r}")
    args.worker_id = args.role
    args.loss_mode = loss_mode_for_role(args.role)
    args.protocol = PROTOCOL

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.abspath(args.group_dir), exist_ok=True)
    ensure_output_dir_lock(output_dir)
    args.experiment_id = _experiment_id(args)
    args.attempt_id = _attempt_id(args)
    args.run_id = args.experiment_id
    role_lock = RoleLock(args.group_dir, args.role, worker_id=args.role)
    role_lock.acquire()
    channel = None
    log = None
    try:
        resuming = bool(getattr(args, "resume", False))
        negotiate_group_attempt(
            args.group_dir,
            role=args.role,
            seed=int(args.seed),
            experiment_id=args.experiment_id,
            attempt_id=args.attempt_id,
            protocol=PROTOCOL,
            timeout_sec=min(120.0, float(args.ipc_timeout_sec)),
        )
        dirs = _group_dirs(args)
        decision = agree_group_start(
            group_dir=args.group_dir,
            role=args.role,
            seed=int(args.seed),
            experiment_id=args.experiment_id,
            attempt_id=args.attempt_id,
            resume=resuming,
            output_dirs={role: dirs[role] for role in GROUP_ROLES},
            protocol=PROTOCOL,
            timeout_sec=min(120.0, float(args.ipc_timeout_sec)),
        )
        if decision["action"] == "skip":
            dirs = _group_dirs(args)
            for role in GROUP_ROLES:
                _abcd_identity_ok(
                    dirs[role],
                    role=role,
                    seed=int(args.seed),
                    experiment_id=str(args.experiment_id),
                    tau_start=float(getattr(args, "tau_start", DEFAULT_TAU_START)),
                    batch_size=int(args.batch_size),
                    max_steps=int(args.max_steps),
                    lr=float(args.lr),
                )
            return
        if not resuming:
            if os.path.isfile(os.path.join(output_dir, "latest", "trainer_state.pt")):
                raise RuntimeError(
                    f"{output_dir} has a checkpoint; relaunch with --resume from the confirmed group"
                )
            _reset_fresh_run_logs(output_dir)
        log = _Logger(os.path.join(output_dir, "train.log"))
        log(
            f"group experiment_id={args.experiment_id} attempt_id={args.attempt_id} "
            f"resume={resuming} protocol={PROTOCOL} role={args.role}"
        )
        channel = GroupBetaChannel(
            args.group_dir,
            role=args.role,
            seed=int(args.seed),
            experiment_id=str(args.experiment_id),
            attempt_id=str(args.attempt_id),
            protocol=PROTOCOL,
            timeout_sec=float(args.ipc_timeout_sec),
            controller_params={
                "beta0": float(args.beta0),
                "z_target": float(getattr(args, "z_target", DEFAULT_Z_TARGET)),
                "gain": float(getattr(args, "gain", DEFAULT_GAIN)),
                "tau_start": float(getattr(args, "tau_start", DEFAULT_TAU_START)),
            },
        )
        _train_inner(args, output_dir, log, channel)
    except Exception as exc:
        if channel is not None:
            try:
                channel.publish_error(f"{type(exc).__name__}: {exc}")
            except Exception as publish_exc:
                if log is not None:
                    log(f"failed to publish group error: {type(publish_exc).__name__}: {publish_exc}")
        if log is not None:
            log(f"Run status: FAIL {type(exc).__name__}: {exc}")
        raise
    finally:
        role_lock.release()


def _train_inner(args, output_dir: str, log, channel: GroupBetaChannel) -> None:
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets

    determinism = apply_determinism("strict", int(args.seed), protocol=PROTOCOL)
    if determinism.get("determinism_mode") != "strict":
        raise RuntimeError("strict determinism did not activate")
    if not bool(determinism.get("deterministic_algorithms")):
        raise RuntimeError("torch.use_deterministic_algorithms is not enabled")
    log(
        f"determinism protocol={determinism.get('protocol')} "
        f"mode={determinism.get('determinism_mode')} "
        f"cublas={determinism.get('cublas_workspace_config')} "
        f"algorithms={determinism.get('deterministic_algorithms')} "
        f"cudnn_benchmark={determinism.get('cudnn_benchmark')}"
    )
    log(
        f"Loading HelpSteer3-Preference (seed={args.seed}, role={args.role}, "
        f"resume={bool(getattr(args, 'resume', False))})"
    )
    train_ds, val_ds = build_dpo_datasets()
    horizon = int(args.max_steps)
    stop_after = int(getattr(args, "stop_after_steps", 0) or 0)
    run_until = horizon if stop_after <= 0 else min(horizon, stop_after)
    need = horizon * int(args.batch_size)
    if need > len(train_ds):
        raise ValueError(f"max_steps*batch_size={need} exceeds train size {len(train_ds)}")

    synthetic = _parse_beta_schedule(getattr(args, "beta_schedule", None))
    beta_source = "synthetic" if synthetic is not None else "controller"
    if synthetic is not None and len(synthetic) < run_until:
        raise ValueError(
            f"synthetic beta_schedule has {len(synthetic)} values, need {run_until}"
        )
    load_from = resolve_abcd_resume_dir(args)
    resuming = load_from is not None
    model_name = BASE_MODEL_CHOICES[args.base_model]
    precision = getattr(args, "logprob_precision", "fp32")
    from utils.models import load_models_and_tokenizer

    tokenizer, policy, ref, device = load_models_and_tokenizer(
        model_name,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        resume_from=load_from if resuming else None,
        tokenizer_from=output_dir if resuming else None,
    )
    if device != "cuda" and not bool(getattr(args, "allow_cpu", False)):
        raise RuntimeError("LSC ABCD training requires CUDA")
    policy.train()
    if not os.path.isfile(os.path.join(output_dir, "tokenizer.json")):
        tokenizer.save_pretrained(output_dir)
        log(f"Wrote tokenizer once to {output_dir}")

    order_path = os.path.join(output_dir, "train_order.pt")
    if os.path.isfile(order_path):
        order = torch.load(order_path, map_location="cpu", weights_only=False).tolist()
    else:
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
        lr_lambda=lambda step: linear_decay_factor(int(step), horizon),
    )
    controller = LSCController(
        beta0=float(args.beta0),
        z_target=float(getattr(args, "z_target", DEFAULT_Z_TARGET)),
        gain=float(getattr(args, "gain", DEFAULT_GAIN)),
        tau_start=float(getattr(args, "tau_start", DEFAULT_TAU_START)),
    )
    shadow = (
        ShadowAdamW(params, betas=(0.9, 0.999), eps=float(args.adam_eps))
        if args.role == "B"
        else None
    )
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
        if args.role == "B":
            controller.load_state_dict(blob["controller"])
            shadow.load_state_dict(
                torch.load(os.path.join(load_from, "shadow_adam.pt"), map_location="cpu", weights_only=False)
            )
        _load_rng(blob)
        channel.restore_step_cursor(start_step)
        log(f"Resumed at global_step={start_step} from {load_from}")

    split_path = _fixed_split_path(args)
    if os.path.isfile(split_path):
        splits = load_fixed_splits(split_path)
        if int(splits.get("n_train", -1)) != len(train_ds) or int(splits.get("n_val", -1)) != len(val_ds):
            raise RuntimeError(f"{split_path} does not match the loaded dataset sizes")
    elif bool(getattr(args, "allow_cpu", False)):
        splits = ensure_fixed_splits(
            split_path,
            n_train=len(train_ds),
            n_val=len(val_ds),
            batch_size=int(args.batch_size),
            val_subset=int(args.val_subset_size),
            kl_prompts=int(args.kl_prompts),
        )
    else:
        raise FileNotFoundError(f"missing historical fixed split {split_path}")

    provenance = git_provenance(REPO_ROOT)
    model_revision = None
    try:
        model_revision = getattr(getattr(policy, "config", None), "_commit_hash", None)
    except Exception:
        model_revision = None
    lora = _lora_record(policy)
    skip_validation = bool(getattr(args, "skip_validation", False))
    config = {
        "loss_mode": args.loss_mode,
        "role": args.role,
        "worker_id": args.worker_id,
        "protocol": PROTOCOL,
        "run_id": str(args.experiment_id),
        "experiment_id": str(args.experiment_id),
        "attempt_id": str(args.attempt_id),
        "beta": float(args.beta0),
        "beta0": float(args.beta0),
        "z_target": float(getattr(args, "z_target", DEFAULT_Z_TARGET)),
        "gain": float(getattr(args, "gain", DEFAULT_GAIN)),
        "tau_start": float(getattr(args, "tau_start", DEFAULT_TAU_START)),
        "beta_source": beta_source,
        "beta_schedule": synthetic,
        "sft_weight": 0.0,
        "max_steps": horizon,
        "stop_after_steps": stop_after,
        "seed": int(args.seed),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "dataset": "helpsteer3",
        "dataset_id": "nvidia/HelpSteer3/preference",
        "model": model_name,
        "model_revision": model_revision,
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
        "warmup_steps": max(10, horizon // 20),
        "first_step_lr_is_zero": True,
        "lora": lora,
        "use_chat_template": bool(USE_CHAT_TEMPLATE),
        "fixed_split": split_path,
        "git_commit": provenance.get("git_commit"),
        "git_dirty": provenance.get("git_dirty"),
        "file_sha256": provenance.get("file_sha256"),
        "versions": provenance.get("versions"),
        "gpu": provenance.get("gpu"),
        "train_order_sha256": _sha256_json(order),
        "val_subset_sha256": _sha256_json(splits["val_subset"]),
        "group_dir": os.path.abspath(args.group_dir),
        "output_dir": output_dir,
        "determinism": determinism,
        "determinism_mode": "strict",
        "skip_validation": skip_validation,
        "diag_level": str(getattr(args, "diag_level", "light") or "light"),
        "protocol": PROTOCOL,
    }
    config_path = os.path.join(output_dir, "config.json")
    _check_config_compatible(config_path, config)
    if os.path.isfile(config_path) and resuming:
        with open(config_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        if saved.get("protocol") != PROTOCOL:
            raise RuntimeError("cannot mix protocols in one ABCD experiment_id")
        saved_mode = (saved.get("determinism") or {}).get("determinism_mode") or saved.get("determinism_mode")
        if saved_mode != "strict":
            raise RuntimeError("cannot mix legacy and strict determinism in one experiment_id")
        if saved.get("role") not in (None, args.role):
            raise RuntimeError("saved role does not match this launch")
        if int(saved.get("seed", args.seed)) != int(args.seed):
            raise RuntimeError("saved seed does not match this launch")
    if not os.path.isfile(config_path) or not resuming:
        save_json(config_path, config)
    log("config " + json.dumps(config, sort_keys=True))

    if resuming:
        _rollback_outputs(output_dir, start_step)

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
    diag_path = os.path.join(output_dir, "diag_hashes.jsonl")
    heavy = str(getattr(args, "diag_level", "light") or "light") == "heavy"

    t0 = time.perf_counter()

    def elapsed() -> float:
        return elapsed_before + (time.perf_counter() - t0)

    def batch_indices(step: int) -> List[int]:
        start = step * int(args.batch_size)
        return list(order[start : start + int(args.batch_size)])

    def write_diag(step: int, stage: str, payload: dict) -> None:
        if not heavy:
            return
        row = {"step": int(step), "stage": stage, "worker_id": args.worker_id, "role": args.role}
        row.update(payload)
        with open(diag_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    @torch.no_grad()
    def eval_indices(indices: Sequence[int], save_examples: bool = False) -> dict:
        sums = {key: 0.0 for key in (
            "nll", "nll_exact", "acc", "ref_acc", "dpo", "centered",
            "chosen_lp", "rejected_lp", "chosen_nll", "rejected_nll",
            "chosen_change", "rejected_change", "cap", "gap",
        )}
        deltas = []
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
            _loss, parts = reduce_losses(
                chosen, rejected, ref_c, ref_r, clen, rlen,
                mode="pure_dpo", beta=float(args.beta0), beta0=float(args.beta0), sft_weight=0.0,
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
                            "chosen_nll_per_token": (-c_lp / c_len) if c_ok else float("nan"),
                            "rejected_nll_per_token": (-r_lp / r_len) if r_ok else float("nan"),
                            "ref_chosen_nll_per_token": (-rc_lp / c_len) if c_ok else float("nan"),
                            "ref_rejected_nll_per_token": (-rr_lp / r_len) if r_ok else float("nan"),
                            "chosen_logps_change_vs_ref": c_lp - rc_lp,
                            "rejected_logps_change_vs_ref": r_lp - rr_lp,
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
        run_end = step == horizon and horizon >= 500
        empty = {
            "kl_per_token": None, "kl_per_sequence": None, "kl_total_tokens": None,
            "kl_total_sequences": None, "kl_generation_temperature": None,
            "kl_generation_top_k": None, "kl_generation_top_p": None, "kl_estimator_version": None,
        }
        if args.skip_kl or not (step == 0 or run_end):
            return empty
        from utils.metrics import estimate_val_kl_mc

        prompts = [val_ds[i]["prompt"] for i in splits["kl_prompts"][: int(args.kl_prompts)]]
        log(f"[step {step}] validation KL_MC prompts={len(prompts)} samples={int(args.kl_samples)}")
        with torch.no_grad():
            stats = estimate_val_kl_mc(
                policy, ref, tokenizer, prompts, device,
                num_samples_per_prompt=int(args.kl_samples),
                max_new_tokens=128, temperature=1.0, top_k=0, top_p=1.0,
                use_chat_template=USE_CHAT_TEMPLATE, prompt_batch_size=4,
                show_progress=False, precision=precision, log_fn=log,
            )
        if device == "cuda":
            torch.cuda.empty_cache()
        return {key: stats[key] for key in empty}

    def validate(step: int) -> None:
        if skip_validation:
            log(f"[step {step}] validation skipped; skip_validation=true")
            return

        def _run():
            policy.eval()
            full = step == 0 or (step == horizon and horizon >= 500)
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
                    f"exact={metrics['pair_nll_beta1_exact']:.4f} "
                    f"acc={metrics['pair_accuracy']:.4f} "
                    f"margin_mean={metrics['margin_mean']:.4f}"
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
        require_free_inodes(output_dir, int(getattr(args, "min_free_inodes", 128)))

        def _write(tmp_dir: str) -> None:
            policy.save_pretrained(tmp_dir)
            torch.save(optimizer.state_dict(), os.path.join(tmp_dir, "optimizer.pt"))
            payload = {
                "global_step": int(step),
                "elapsed_sec": elapsed(),
                "scheduler": scheduler.state_dict(),
                "role": args.role,
                "worker_id": args.worker_id,
                "seed": int(args.seed),
                "run_id": str(args.experiment_id),
                "experiment_id": str(args.experiment_id),
                "attempt_id": str(args.attempt_id),
                "train_order_sha256": config["train_order_sha256"],
                "protocol": PROTOCOL,
                "model": config["model"],
                "optimizer": config["optimizer"],
                "adam_eps": config["adam_eps"],
                "weight_decay": config["weight_decay"],
                "lr": config["lr"],
                "batch_size": config["batch_size"],
            }
            if args.role == "B":
                payload["controller"] = controller.state_dict()
            _save_rng(os.path.join(tmp_dir, "trainer_state.pt"), payload)
            if args.role == "B":
                torch.save(shadow.state_dict(), os.path.join(tmp_dir, "shadow_adam.pt"))
            for name in tokenizer_names():
                stale = os.path.join(tmp_dir, name)
                if os.path.isfile(stale):
                    os.remove(stale)

        latest = replace_lsc_latest(output_dir, _write, require_shadow=(args.role == "B"))
        save_step_checkpoint(
            output_dir, step, latest, keep_last=int(getattr(args, "checkpoint_keep_last", 2))
        )
        channel.publish_checkpoint(step)
        channel.wait_all_checkpoints(step)
        dirs = _group_dirs(args)
        confirmed = validated_group_step(
            {role: dirs[role] for role in GROUP_ROLES},
            seed=int(args.seed),
            experiment_id=str(args.experiment_id),
            train_order_sha256=config["train_order_sha256"],
        )
        if confirmed == int(step) and args.role == PUBLISHER:
            write_pair_confirmed(
                dirs["seed_dir"], confirmed, str(args.experiment_id), int(args.seed),
                attempt_id=str(args.attempt_id), writer=PUBLISHER,
                protocol=PROTOCOL, roles=GROUP_ROLES,
            )
            log(f"[step {step}] group confirmed checkpoint")
        elif confirmed == int(step):
            log(f"[step {step}] group checkpoints validated; B writes confirmed.json")
        log(f"[step {step}] checkpoint {latest}")
        adapter_steps = parse_step_list(getattr(args, "save_adapter_steps", "200,300,500"))
        if int(step) in adapter_steps:
            save_adapter_snapshot(
                policy, output_dir, step,
                {
                    "global_step": int(step),
                    "loss_mode": args.loss_mode,
                    "role": args.role,
                    "worker_id": args.worker_id,
                    "seed": int(args.seed),
                },
            )
            log(f"[step {step}] adapter snapshot")

    global_step = start_step
    log(
        f"train_lsc_abcd start role={args.role} protocol={PROTOCOL} "
        f"mode={args.loss_mode} beta0={args.beta0} max_steps={horizon} "
        f"stop_after_steps={stop_after} from_step={global_step} "
        f"beta_source={beta_source} tau_start={controller.tau_start}"
    )
    require_free_space(
        output_dir, float(getattr(args, "min_free_disk_gb", 8.0)),
        estimate_next_write_bytes(0, 140 * 1024 * 1024, concurrent_writers=8),
    )
    require_free_inodes(output_dir, int(getattr(args, "min_free_inodes", 128)))
    if global_step == 0:
        validate(0)

    while global_step < run_until:
        indices = batch_indices(global_step)
        digest = batch_index_hash(indices)
        train_step = global_step + 1
        batch = rows_to_batch(train_ds, indices)
        if heavy:
            write_diag(
                train_step, "before_forward",
                {
                    "lora": lora_digests(policy),
                    "rng": rng_digests(),
                    "indices": digest,
                    "batch": batch_input_digest(batch),
                },
            )
        optimizer.zero_grad(set_to_none=True)
        chosen, rejected, ref_c, ref_r, clen, rlen = forward_pair_logps(
            batch, tokenizer, policy, ref, device,
            use_chat_template=USE_CHAT_TEMPLATE, precision=precision,
        )
        delta = (chosen.float() - rejected.float()) - (ref_c.float() - ref_r.float())
        if args.role == PUBLISHER:
            if synthetic is not None:
                beta_prev = float(controller.beta_prev)
                beta_t = float(synthetic[train_step - 1])
                margin_b = float(delta.detach().mean())
                scaled = beta_prev * margin_b
                signal = float(torch.sigmoid(torch.tensor(-scaled, dtype=torch.float64)))
                active = bool(abs(beta_t - float(args.beta0)) > 0.0 or controller.active)
                controller.beta_prev = beta_t
                controller.active = active
                ctrl = {
                    "beta_prev": beta_prev,
                    "beta_t": beta_t,
                    "controller_active": active,
                    "controller_signal": signal,
                    "scaled_margin": scaled,
                    "reference_adjusted_margin": margin_b,
                    "beta_source": "synthetic",
                }
            else:
                ctrl = controller.step(delta.detach())
                ctrl["beta_source"] = "controller"
            ctrl.update(
                {
                    "batch_hash": digest,
                    "beta0": float(args.beta0),
                    "z_target": float(controller.z_target),
                    "gain": float(controller.gain),
                    "tau_start": float(controller.tau_start),
                }
            )
            channel.publish_beta(step=train_step, payload=ctrl)
            channel.wait_all_acks(
                step=train_step, batch_hash=digest, roles=FOLLOWER_ROLES
            )
        else:
            ctrl = channel.wait_beta(step=train_step, batch_hash=digest)
            channel.publish_ack(
                step=train_step, batch_hash=digest, role=args.role
            )
        beta_t = float(ctrl["beta_t"])
        tensors = (chosen, rejected, ref_c, ref_r, clen, rlen)
        loss, parts, beta_inside, multiplier = abcd_loss(
            role=args.role,
            tensors=tensors,
            beta_t=beta_t,
            beta0=float(args.beta0),
        )
        expected_inside, expected_mult = expected_inside_and_multiplier(
            args.role, beta_t, float(args.beta0)
        )
        if abs(float(beta_inside) - float(expected_inside)) > 1e-15:
            raise RuntimeError(
                f"step {train_step} role {args.role} beta_inside {beta_inside} != {expected_inside}"
            )
        if abs(float(multiplier) - float(expected_mult)) > 1e-12:
            raise RuntimeError(
                f"step {train_step} role {args.role} multiplier {multiplier} != {expected_mult}"
            )
        raw = float(parts["dpo_mean"].detach())
        expected_loss = expected_total_loss(args.role, raw, beta_t, float(args.beta0))
        if abs(float(loss.detach()) - expected_loss) > (1e-5 + 1e-5 * abs(expected_loss)):
            raise RuntimeError(
                f"step {train_step} role {args.role} total_loss {float(loss.detach())} "
                f"!= expected {expected_loss}"
            )
        if heavy:
            write_diag(
                train_step, "after_forward",
                {
                    "chosen_logps": tensor_digest(chosen),
                    "rejected_logps": tensor_digest(rejected),
                    "ref_chosen_logps": tensor_digest(ref_c),
                    "ref_rejected_logps": tensor_digest(ref_r),
                    "margin": float(parts["delta"].detach().mean()),
                    "beta_t": beta_t,
                    "beta_inside": float(beta_inside),
                    "loss_multiplier": float(multiplier),
                    "standard_dpo_loss": raw,
                    "total_loss": float(loss.detach()),
                    "rng": rng_digests(),
                },
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {train_step}")
        loss.backward()
        preclip, _clip_coef = _grad_norm_and_clip(params, float(args.grad_clip_norm))
        lr_used = float(optimizer.param_groups[0]["lr"])
        grads = current_grads(params)
        if heavy:
            write_diag(train_step, "after_backward", grad_digests(policy))
        diag = {}
        if args.role == "B":
            scale = float(args.beta0) / float(beta_t)
            shadow.update_moments(grads, scale=scale)
            diag = shadow_diagnostics(
                params=params,
                optimizer=optimizer,
                shadow=shadow,
                grads=grads,
                beta0=float(args.beta0),
                beta_t=beta_t,
                lr=lr_used,
                compute_quantiles=(train_step % 50 == 0),
                update_shadow=False,
            )
            adaptive_norm = float(diag.get("adaptive_update_norm_B", 0.0))
        else:
            adaptive_norm = math_norm_updates(
                adamw_adaptive_updates(params, grads, optimizer, lr=lr_used)
            )
        optimizer.step()
        scheduler.step()
        global_step = train_step
        if heavy:
            write_diag(
                train_step, "after_optimizer",
                {
                    "lora": lora_digests(policy),
                    "optimizer": optimizer_digests(optimizer),
                    "lr": lr_used,
                },
            )
        own_margin = float(parts["delta"].detach().mean())
        lora_hash = hash_mapping(lora_digests(policy)) if heavy else ""
        rng_hash = hash_mapping(rng_digests())
        row = {
            "global_step": global_step,
            "seed": int(args.seed),
            "role": args.role,
            "worker_id": args.worker_id,
            "experiment_id": str(args.experiment_id),
            "attempt_id": str(args.attempt_id),
            "batch_hash": digest,
            "protocol": PROTOCOL,
            "beta_prev": float(ctrl["beta_prev"]),
            "beta_t": beta_t,
            "beta_inside": float(beta_inside),
            "loss_multiplier": float(multiplier),
            "controller_active": int(bool(ctrl["controller_active"])),
            "controller_signal": float(ctrl["controller_signal"]),
            "learning_rate": lr_used,
            "own_reference_adjusted_margin": own_margin,
            "controller_reference_adjusted_margin": float(ctrl["reference_adjusted_margin"]),
            "standard_dpo_loss": raw,
            "total_loss": float(loss.detach()),
            "gradient_norm": preclip,
            "adaptive_update_norm": adaptive_norm,
            "lora_sha256": lora_hash,
            "rng_sha256": rng_hash,
            "git_commit": config["git_commit"],
            "train_order_sha256": config["train_order_sha256"],
            "gpu_memory_gb": _gpu_gb(),
            "elapsed_sec": elapsed(),
            "beta_source": beta_source,
        }
        row.update(diag)
        step_csv.write(row)
        if global_step % int(args.log_every) == 0:
            log(
                f"[step {global_step}] role={args.role} "
                f"lr={lr_used:.3e} beta_t={beta_t:.6g} inside={float(beta_inside):.6g} "
                f"mult={float(multiplier):.6g} "
                f"loss={row['total_loss']:.4f} dpo={row['standard_dpo_loss']:.4f} "
                f"margin={own_margin:.4f} grad_norm={preclip:.4e}"
            )
        if (not skip_validation) and (
            global_step % int(args.val_every) == 0 or global_step == run_until
        ):
            validate(global_step)
        save_every = int(getattr(args, "save_every", 50))
        if global_step % save_every == 0 or global_step == run_until:
            save_checkpoint(global_step)
        fail_after = os.environ.get("LSC_FAIL_AFTER_STEP")
        fail_worker = os.environ.get("LSC_FAIL_WORKER", "D")
        fail_role = os.environ.get("LSC_FAIL_ROLE", fail_worker)
        if fail_after and int(fail_after) == int(global_step) and args.role == fail_role:
            raise RuntimeError(f"injected failure after step {global_step}")

    log("Run status: SUCCESS")
    log(f"Run duration: {elapsed() / 3600.0:.2f}h")
    log(f"max_vram_gb={_gpu_gb():.3f}")
    step_csv.close()
    val_csv.close()
