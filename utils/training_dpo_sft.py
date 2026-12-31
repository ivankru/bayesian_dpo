# -*- coding: utf-8 -*-
"""Step-budget DPO+SFT loop. Does not call ``train_dpo`` and does not change it."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import time
from contextlib import contextmanager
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
    replace_latest,
    require_free_space,
    save_adapter_snapshot,
)
from utils.dpo_sft_grads import (
    COSINE_MACHINE_EPS,
    DIAGNOSTIC_REDUCTION,
    adamw_hypothetical_update,
    combine_grads,
    cosine_report,
    enable_dropout_free_checkpointing,
    grad_list_cosine,
    grad_list_cosine_report,
    grad_list_norm,
    l2_norm,
    restore_dropout,
    sign_flip_stats,
    trainable_parameters,
)
from utils.dpo_sft_schedule import linear_decay_factor
from utils.dpo_sft_splits import ensure_fixed_splits, rows_to_batch, save_json
from utils.losses.dpo_sft import (
    LEGACY_NLL_CAP,
    LOG2,
    component_grads,
    compute_dpo_sft_loss,
    forward_pair_logps,
    loss_scales,
    pair_nll_beta1_exact_values,
    pair_nll_beta1_legacy_values,
    reduce_losses,
)
from utils.metrics.val_kl_mc import KL_ESTIMATOR_VERSION

ADAM_BETAS = (0.01, 0.1, 0.5)
ADAM_MODES = ("standard_sft", "normalized_sft", "corrected_sft", "pure_dpo")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_VERSION = "dpo_sft_v3"
DIAGNOSTICS_VERSION = "fp64_cosine_v1"
EXAMPLE_SUBSET_STEPS = (0, 100, 200, 300, 400, 500)
EXAMPLE_FULL_STEPS = (0, 500)


def _fixed_split_path() -> str:
    return os.path.join(REPO_ROOT, "experiments", "dpo_sft_coupling", "fixed_split.json")


ADAM_MEDIAN_KEYS = (
    "cos_adaptive_to_beta0",
    "cos_full_update_to_beta0",
    "cos_grad_to_beta0",
    "sign_flip_adaptive",
    "update_norm_adaptive",
    "update_norm_full",
    "clip_coef",
    "self_cosine_error",
    "active_coordinates",
    "total_coordinates",
    "sign_flip_count",
    "sign_flip_fraction",
)


def median_adam_field(rows: Sequence[dict], key: str):
    """Median of one adam-direction field.

    ``self_cosine_error`` is filled only at beta == beta0. Other betas store an
    empty cell, and that empty median must stay empty rather than become a float.
    """
    if key == "self_cosine_error":
        values = []
        for row in rows:
            raw = row.get(key, "")
            if raw is None or raw == "":
                continue
            values.append(float(raw))
        if not values:
            return ""
        return float(np.nanmedian(values))
    return float(np.nanmedian([float(row[key]) for row in rows]))


def adam_median_row(rows: Sequence[dict]) -> dict:
    median_row = dict(rows[0])
    median_row["batch"] = "median"
    for key in ADAM_MEDIAN_KEYS:
        median_row[key] = median_adam_field(rows, key)
    median_row["cosine_valid"] = int(all(int(row["cosine_valid"]) == 1 for row in rows))
    median_row["cosine_precision"] = DIAGNOSTIC_REDUCTION
    median_row["cosine_invalid_reason"] = ""
    return median_row


@contextmanager
def _frozen_rng():
    cpu = torch.get_rng_state()
    py = random.getstate()
    np_state = np.random.get_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        random.setstate(py)
        np.random.set_state(np_state)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


class _Logger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, message: str) -> None:
        print(message, flush=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")


class _Csv:
    def __init__(self, path: str, fieldnames: Sequence[str]):
        self.path = path
        self.fieldnames = list(fieldnames)
        new = not os.path.isfile(path) or os.path.getsize(path) == 0
        self._handle = open(path, "a", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames)
        if new:
            self._writer.writeheader()
            self._handle.flush()

    def write(self, row: Dict) -> None:
        payload = {}
        for key in self.fieldnames:
            if key not in row or row[key] is None:
                payload[key] = ""
            else:
                # Keep a real 0.0. Only a missing value becomes an empty cell.
                payload[key] = row[key]
        self._writer.writerow(payload)
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _truncate_step_logs(output_dir: str, start_step: int) -> None:
    """Drop CSV rows past the resumed step so a partial step is not duplicated."""
    for name in ("train_steps.csv", "grad_diag.csv", "adam_direction.csv", "val_metrics.csv"):
        path = os.path.join(output_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            kept = []
            for row in reader:
                try:
                    step = int(float(row.get("global_step", "0")))
                except ValueError:
                    continue
                if step <= int(start_step):
                    kept.append(row)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)


def _gpu_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024 ** 3))


def _grad_norm_and_clip(params, clip_norm: float):
    sq = None
    for param in params:
        if param.grad is None:
            continue
        piece = param.grad.detach().float().pow(2).sum()
        sq = piece if sq is None else sq + piece
    pre = 0.0 if sq is None else float(torch.sqrt(sq).detach().cpu())
    if clip_norm is None or clip_norm <= 0:
        return pre, 1.0
    coef = min(1.0, float(clip_norm) / (pre + 1e-6))
    torch.nn.utils.clip_grad_norm_(params, clip_norm)
    return pre, coef


def _save_rng(path: str, payload: dict) -> None:
    blob = dict(payload)
    blob["torch_rng"] = torch.get_rng_state()
    blob["py_rng"] = random.getstate()
    blob["np_rng"] = np.random.get_state()
    if torch.cuda.is_available():
        blob["cuda_rng"] = torch.cuda.get_rng_state_all()
    torch.save(blob, path)


def _load_rng(blob: dict) -> None:
    torch.set_rng_state(blob["torch_rng"])
    random.setstate(blob["py_rng"])
    np.random.set_state(blob["np_rng"])
    if blob.get("cuda_rng") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda_rng"])


RESUME_KEYS = (
    "model",
    "dataset",
    "seed",
    "beta",
    "beta0",
    "sft_weight",
    "loss_mode",
    "batch_size",
    "lr",
    "max_steps",
    "adam_eps",
    "weight_decay",
    "lora",
    "logprob_precision",
    "metrics_version",
    "kl_estimator_version",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(payload) -> str:
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _sha256_bytes(blob)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return ""


def check_calibration_transfer(lam_payload: dict, args, *, precision: str, lora: dict, model_name: str) -> dict:
    """Allow one saved calibration to train several seeds when the transfer is explicit."""
    training_seed = int(args.seed)
    calib_seed = lam_payload.get("model_seed")
    requested = getattr(args, "calibration_model_seed", None)
    if float(lam_payload.get("lambda0", float("nan"))) != float(args.sft_weight):
        raise RuntimeError(
            f"sft-weight {args.sft_weight} does not match lambda0={lam_payload.get('lambda0')}"
        )
    if lam_payload.get("logprob_precision") not in (None, precision):
        raise RuntimeError(
            f"calibration precision {lam_payload.get('logprob_precision')} != training precision {precision}"
        )
    if "beta0" in lam_payload and float(lam_payload["beta0"]) != float(args.beta0):
        raise RuntimeError(f"calibration beta0 {lam_payload['beta0']} != training beta0 {args.beta0}")
    if "batch_size" in lam_payload and int(lam_payload["batch_size"]) != int(args.batch_size):
        raise RuntimeError(
            f"calibration batch_size {lam_payload['batch_size']} != training batch_size {args.batch_size}"
        )
    if lam_payload.get("model") not in (None, model_name):
        raise RuntimeError(f"calibration model {lam_payload.get('model')} != training model {model_name}")
    saved_lora = lam_payload.get("lora") or {}
    for key in ("r", "alpha", "dropout"):
        if key in saved_lora and key in lora and float(saved_lora[key]) != float(lora[key]):
            raise RuntimeError(f"calibration LoRA {key}={saved_lora[key]} != training {lora[key]}")
    if calib_seed is None:
        raise RuntimeError("calibration file has no model_seed")
    calib_seed = int(calib_seed)
    if requested is not None and int(requested) != calib_seed:
        raise RuntimeError(
            f"--calibration-model-seed {requested} != calibration file model_seed {calib_seed}"
        )
    transferred = training_seed != calib_seed
    if transferred and requested is None:
        raise RuntimeError(
            f"training seed {training_seed} != calibration model_seed {calib_seed}; "
            "pass --calibration-model-seed to reuse the saved calibration"
        )
    if requested is not None and int(requested) != calib_seed:
        raise RuntimeError("calibration-model-seed does not match the calibration file")
    return {
        "training_seed": training_seed,
        "calibration_model_seed": calib_seed,
        "calibration_transferred": bool(transferred),
    }


def resume_config_mismatches(previous: dict, current: dict) -> list:
    """Old runs missing the v2 keys are incompatible with a new resume."""
    mismatches = []
    for key in RESUME_KEYS:
        if key not in previous:
            mismatches.append(f"{key}: saved=<missing> current={current.get(key)!r}")
        elif previous.get(key) != current.get(key):
            mismatches.append(f"{key}: saved={previous.get(key)!r} current={current.get(key)!r}")
    return mismatches


def _lora_record(policy_model) -> dict:
    peft_map = getattr(policy_model, "peft_config", None) or {}
    if not peft_map:
        return {}
    cfg = next(iter(peft_map.values()))
    targets = getattr(cfg, "target_modules", None)
    return {
        "r": int(cfg.r),
        "alpha": int(cfg.lora_alpha),
        "dropout": float(cfg.lora_dropout),
        "bias": str(getattr(cfg, "bias", "none")),
        "target_modules": sorted(targets) if targets is not None else [],
    }


def train_dpo_sft(args) -> None:
    from utils.config import BASE_MODEL_CHOICES
    from utils.datasets import build_dpo_datasets
    from utils.models import load_models_and_tokenizer
    from utils.seed import set_seed
    from utils.training import ensure_output_dir_lock

    if args.dataset != "helpsteer3":
        raise ValueError("dpo_sft_steer is wired to HelpSteer3-Preference only")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    ensure_output_dir_lock(output_dir)
    log = _Logger(os.path.join(output_dir, "train.log"))
    latest = os.path.join(output_dir, "latest")
    load_from = latest
    if args.resume:
        load_from = os.path.join(os.path.abspath(args.resume), "latest")
    state_path = os.path.join(load_from, "trainer_state.pt")
    resuming = os.path.isfile(state_path)
    if args.resume and not resuming:
        raise FileNotFoundError(f"--resume has no {state_path}")

    set_seed(int(args.seed))
    log(f"Loading HelpSteer3-Preference (seed={args.seed}, resume={resuming})")
    train_ds, val_ds = build_dpo_datasets()
    need = int(args.max_steps) * int(args.batch_size)
    if need > len(train_ds):
        raise ValueError(f"max_steps*batch_size={need} exceeds train size {len(train_ds)}")

    resume_adapter = load_from if resuming else None
    model_name = BASE_MODEL_CHOICES[args.base_model]
    precision = getattr(args, "logprob_precision", "fp32")
    tokenizer, policy, ref, device = load_models_and_tokenizer(
        model_name,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        resume_from=resume_adapter,
        tokenizer_from=output_dir if resuming else None,
    )
    if device != "cuda" and not bool(getattr(args, "allow_cpu", False)):
        raise RuntimeError("DPO+SFT pilot training requires CUDA")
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
    start_step = 0
    elapsed_before = 0.0
    if resuming:
        optimizer_path = os.path.join(load_from, "optimizer.pt")
        if not os.path.isfile(optimizer_path):
            raise FileNotFoundError(
                f"--resume needs {optimizer_path}; this checkpoint did not save optimizer state"
            )
        optimizer.load_state_dict(
            torch.load(optimizer_path, map_location="cpu", weights_only=False)
        )
        blob = torch.load(state_path, map_location="cpu", weights_only=False)
        start_step = int(blob["global_step"])
        elapsed_before = float(blob.get("elapsed_sec", 0.0))
        if "scheduler" in blob:
            scheduler.load_state_dict(blob["scheduler"])
        else:
            for _ in range(start_step):
                scheduler.step()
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
    n_diag = max(1, int(args.gradient_diagnostics_batches))
    diag_batches = splits["train_batches"][:n_diag]
    lora = _lora_record(policy)
    config = {
        "loss_mode": args.loss_mode,
        "beta": float(args.beta),
        "beta0": float(args.beta0),
        "sft_weight": float(args.sft_weight),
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
        "diag_batches": len(diag_batches),
        "calibration_seed": splits["calibration_seed"],
        "val_split_seed": splits["val_split_seed"],
        "log2": LOG2,
        "training_seed": int(args.seed),
        "calibration_data_seed": int(splits["calibration_seed"]),
        "validation_split_seed": int(splits["val_split_seed"]),
        "diagnostics_version": DIAGNOSTICS_VERSION,
        "diagnostic_reduction": DIAGNOSTIC_REDUCTION,
        "git_commit": _git_commit(),
        "train_order_sha256": _sha256_json(order),
        "val_subset_sha256": _sha256_json(splits["val_subset"]),
        "calibration_batches_sha256": _sha256_json(splits["train_batches"]),
        "kl_prompts_sha256": _sha256_json(splits["kl_prompts"]),
        "model_revision": getattr(getattr(policy, "config", None), "_commit_hash", None),
    }
    config_path = os.path.join(output_dir, "config.json")
    if resuming and os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as handle:
            previous = json.load(handle)
        mismatches = resume_config_mismatches(previous, config)
        if mismatches:
            raise RuntimeError(
                "resume config mismatch; refusing to overwrite results:\n" + "\n".join(mismatches)
            )
    lam_path = getattr(args, "lambda0_json", None)
    transfer = {
        "training_seed": int(args.seed),
        "calibration_model_seed": int(args.seed),
        "calibration_transferred": False,
    }
    if lam_path:
        with open(lam_path, encoding="utf-8") as handle:
            lam_payload = json.load(handle)
        transfer = check_calibration_transfer(
            lam_payload, args, precision=precision, lora=lora, model_name=model_name
        )
        saved_revision = lam_payload.get("model_revision")
        current_revision = config.get("model_revision")
        if saved_revision and current_revision and saved_revision != current_revision:
            raise RuntimeError(
                f"calibration model_revision {saved_revision} != training revision {current_revision}"
            )
        if lam_payload.get("fixed_index_sha256"):
            index_blob = json.dumps(splits["train_batches"], separators=(",", ":")).encode("utf-8")
            if hashlib.sha256(index_blob).hexdigest() != lam_payload["fixed_index_sha256"]:
                raise RuntimeError("calibration fixed indices do not match the current split file")
        if "calibration_seed" in lam_payload and int(lam_payload["calibration_seed"]) != int(splits["calibration_seed"]):
            raise RuntimeError("calibration_data_seed does not match the fixed split")
        config.update(transfer)
        config["lambda0"] = float(lam_payload["lambda0"])
        config["lambda0_source"] = os.path.abspath(lam_path)
        config["lambda0_file_hash"] = _file_sha256(lam_path)
    else:
        config.update(transfer)
        config["lambda0"] = float(args.sft_weight)
        config["lambda0_source"] = ""
        config["lambda0_file_hash"] = ""
    save_json(config_path, config)
    log("config " + json.dumps(config, sort_keys=True))
    log(
        "LoRA r={r} alpha={alpha} dropout={dropout} targets={targets}".format(
            r=lora.get("r"),
            alpha=lora.get("alpha"),
            dropout=lora.get("dropout"),
            targets=",".join(lora.get("target_modules") or []),
        )
    )

    if resuming:
        _truncate_step_logs(output_dir, start_step)

    step_csv = _Csv(
        os.path.join(output_dir, "train_steps.csv"),
        [
            "global_step",
            "learning_rate",
            "total_loss",
            "standard_dpo_loss",
            "normalized_dpo_loss",
            "sft_loss",
            "chosen_logps",
            "rejected_logps",
            "chosen_nll_per_token",
            "rejected_nll_per_token",
            "reference_adjusted_margin",
            "preference_accuracy",
            "grad_norm_preclip",
            "clip_coef",
            "gpu_memory_gb",
            "elapsed_sec",
        ],
    )
    grad_csv = _Csv(
        os.path.join(output_dir, "grad_diag.csv"),
        [
            "global_step",
            "g_dpo",
            "g_sft",
            "g_pref_weighted",
            "g_sft_weighted",
            "R",
            "cos_dpo_sft",
            "cos_total_dpo",
            "cos_total_sft",
            "adam_update_norm",
        ],
    )
    adam_csv = _Csv(
        os.path.join(output_dir, "adam_direction.csv"),
        [
            "global_step",
            "beta",
            "beta0",
            "loss_mode",
            "batch",
            "actual_lr",
            "diagnostic_lr",
            "cos_adaptive_to_beta0",
            "cos_full_update_to_beta0",
            "cos_grad_to_beta0",
            "sign_flip_adaptive",
            "update_norm_adaptive",
            "update_norm_full",
            "clip_coef",
            "cosine_precision",
            "cosine_valid",
            "self_cosine_error",
            "active_coordinates",
            "total_coordinates",
            "sign_flip_count",
            "sign_flip_fraction",
            "cosine_invalid_reason",
        ],
    )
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

    def batch_at(step: int) -> dict:
        start = step * int(args.batch_size)
        idx = order[start : start + int(args.batch_size)]
        return rows_to_batch(train_ds, idx)

    def measure(fn):
        was = policy.training
        with _frozen_rng():
            saved_dropout = enable_dropout_free_checkpointing(policy)
            try:
                return fn()
            finally:
                restore_dropout(saved_dropout)
                policy.train(was)

    def component_on_batches(batches, beta: float):
        """Per-batch flat grads at one beta, dropout off, RNG restored by the caller."""
        rows = []
        for indices in batches:
            grad_dpo, grad_sft, _parts = component_grads(
                rows_to_batch(train_ds, indices),
                tokenizer,
                policy,
                ref,
                device,
                params,
                beta=beta,
                use_chat_template=USE_CHAT_TEMPLATE,
                precision=precision,
            )
            rows.append((grad_dpo, grad_sft))
        return rows

    def write_grad_row(step: int, adam_norm: float) -> None:
        pref_scale, sft_scale = loss_scales(
            args.loss_mode, float(args.beta), float(args.beta0), float(args.sft_weight)
        )
        ratios = []
        cos_ds = []
        cos_td = []
        cos_ts = []
        g_dpo_norms = []
        g_sft_norms = []
        g_pref_norms = []
        g_sft_w_norms = []

        def _one():
            return component_on_batches(diag_batches, float(args.beta))

        packed = measure(_one)
        for raw_dpo, raw_sft in packed:
            g_pref = combine_grads(raw_dpo, raw_sft, pref_scale, 0.0)
            g_sft_w = combine_grads(raw_dpo, raw_sft, 0.0, sft_scale)
            total = combine_grads(raw_dpo, raw_sft, pref_scale, sft_scale)
            g_dpo_norms.append(grad_list_norm(raw_dpo))
            g_sft_norms.append(grad_list_norm(raw_sft))
            g_pref_norms.append(grad_list_norm(g_pref))
            g_sft_w_norms.append(grad_list_norm(g_sft_w))
            denom = grad_list_norm(g_sft_w)
            # Pure DPO sets the SFT weight to 0, so R = ||g_dpo|| / ||0|| is undefined.
            if float(sft_scale) == 0.0:
                ratios.append(float("nan"))
            else:
                ratios.append(grad_list_norm(g_pref) / denom if denom > 0 else float("inf"))
            cos_ds.append(grad_list_cosine(raw_dpo, raw_sft))
            cos_td.append(grad_list_cosine(total, g_pref))
            cos_ts.append(grad_list_cosine(total, g_sft_w))

        def med(values):
            return float(np.median(np.asarray(values, dtype=np.float64)))

        grad_csv.write(
            {
                "global_step": step,
                "g_dpo": med(g_dpo_norms),
                "g_sft": med(g_sft_norms),
                "g_pref_weighted": med(g_pref_norms),
                "g_sft_weighted": med(g_sft_w_norms),
                "R": med(ratios),
                "cos_dpo_sft": med(cos_ds),
                "cos_total_dpo": med(cos_td),
                "cos_total_sft": med(cos_ts),
                "adam_update_norm": adam_norm,
            }
        )
        r_median = med(ratios)
        r_text = "undefined" if float(sft_scale) == 0.0 else f"{r_median:.4g}"
        log(
            f"[step {step}] grad_diag R={r_text} "
            f"g_dpo={med(g_dpo_norms):.4g} g_sft={med(g_sft_norms):.4g}"
        )

    def write_adam_direction(step: int) -> None:
        betas = list(ADAM_BETAS)
        beta0 = float(args.beta0)
        if beta0 not in betas:
            betas.append(beta0)
        diagnostic_lr = float(args.lr)
        actual_lr = float(optimizer.param_groups[0]["lr"])

        def _all():
            by_beta = {}
            for beta in betas:
                by_beta[beta] = component_on_batches(diag_batches, beta)
            return by_beta

        by_beta = measure(_all)
        # Same checkpoint, batches, and Adam moments. diagnostic_lr stays args.lr
        # even when the scheduler learning rate is 0.
        for mode in ADAM_MODES:
            per_batch = []
            for batch_index in range(len(diag_batches)):
                updates = {}
                by_beta_total = {}
                clips = {}
                for beta in betas:
                    raw_dpo, raw_sft = by_beta[beta][batch_index]
                    pref_scale, sft_scale = loss_scales(
                        mode, beta, beta0, float(args.sft_weight)
                    )
                    total = combine_grads(raw_dpo, raw_sft, pref_scale, sft_scale)
                    adaptive, full, clip_coef, _pre = adamw_hypothetical_update(
                        params,
                        total,
                        optimizer,
                        lr=diagnostic_lr,
                        clip_norm=float(args.grad_clip_norm),
                    )
                    updates[beta] = (adaptive, full)
                    by_beta_total[beta] = total
                    clips[beta] = clip_coef
                ref_adaptive, ref_full = updates[beta0]
                for beta in betas:
                    adaptive, full = updates[beta]
                    adaptive_cos = cosine_report(adaptive, ref_adaptive)
                    full_cos = cosine_report(full, ref_full)
                    grad_cos = grad_list_cosine_report(by_beta_total[beta], by_beta_total[beta0])
                    flips = sign_flip_stats(adaptive, ref_adaptive)
                    valid = bool(adaptive_cos["valid"] and full_cos["valid"] and grad_cos["valid"])
                    reasons = [
                        item["reason"]
                        for item in (adaptive_cos, full_cos, grad_cos)
                        if item["reason"]
                    ]
                    self_error = ""
                    if abs(float(beta) - float(beta0)) < 1e-12:
                        errors = []
                        for item in (adaptive_cos, full_cos, grad_cos):
                            if item["valid"]:
                                errors.append(abs(float(item["cosine"]) - 1.0))
                            else:
                                errors.append(float("inf"))
                        self_error = max(errors) if errors else float("nan")
                        if (
                            (not valid)
                            or self_error >= COSINE_MACHINE_EPS
                            or float(flips["sign_flip_count"]) != 0.0
                        ):
                            valid = False
                            reasons.append("self_cosine_check_failed")
                            log(
                                f"[step {step}] diagnostic cosine warning mode={mode} "
                                f"batch={batch_index} beta={beta}: self-cosine check failed "
                                f"adaptive={adaptive_cos['raw_cosine']} full={full_cos['raw_cosine']} "
                                f"grad={grad_cos['raw_cosine']} flips={flips['sign_flip_count']}"
                            )
                    elif not valid:
                        log(
                            f"[step {step}] diagnostic cosine warning mode={mode} "
                            f"batch={batch_index} beta={beta}: {','.join(reasons)} "
                            f"raw_adaptive={adaptive_cos['raw_cosine']}"
                        )
                    row = {
                        "global_step": step,
                        "beta": beta,
                        "beta0": beta0,
                        "loss_mode": mode,
                        "batch": batch_index,
                        "actual_lr": actual_lr,
                        "diagnostic_lr": diagnostic_lr,
                        "cos_adaptive_to_beta0": adaptive_cos["cosine"] if adaptive_cos["valid"] else float("nan"),
                        "cos_full_update_to_beta0": full_cos["cosine"] if full_cos["valid"] else float("nan"),
                        "cos_grad_to_beta0": grad_cos["cosine"] if grad_cos["valid"] else float("nan"),
                        "sign_flip_adaptive": flips["sign_flip_fraction"],
                        "update_norm_adaptive": l2_norm(adaptive),
                        "update_norm_full": l2_norm(full),
                        "clip_coef": clips[beta],
                        "cosine_precision": DIAGNOSTIC_REDUCTION,
                        "cosine_valid": int(valid),
                        "self_cosine_error": self_error,
                        "active_coordinates": flips["active_coordinates"],
                        "total_coordinates": flips["total_coordinates"],
                        "sign_flip_count": flips["sign_flip_count"],
                        "sign_flip_fraction": flips["sign_flip_fraction"],
                        "cosine_invalid_reason": ",".join(reasons),
                    }
                    adam_csv.write(row)
                    per_batch.append(row)
            for beta in betas:
                rows = [row for row in per_batch if row["beta"] == beta]
                adam_csv.write(adam_median_row(rows))
        log(
            f"[step {step}] adam_direction betas={betas} modes={list(ADAM_MODES)} "
            f"diagnostic_lr={diagnostic_lr:.3e} actual_lr={actual_lr:.3e}"
        )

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
            _loss, parts = reduce_losses(
                chosen,
                rejected,
                ref_c,
                ref_r,
                clen,
                rlen,
                mode="pure_dpo",
                beta=float(args.beta),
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
        legacy_all = torch.cat(legacy_vals) if legacy_vals else torch.zeros(0)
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
                # Write KL on every split of a step where KL was measured, including 0.0.
                if kl["kl_per_token"] is not None:
                    row.update(kl)
                val_csv.write(row)
                if examples is not None:
                    import numpy as np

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

    def _log_disk(next_write_bytes: int) -> None:
        snap = disk_snapshot(output_dir)
        log(format_disk(snap, next_write_bytes))

    def save_checkpoint(step: int) -> None:
        adapter_guess = 140 * 1024 * 1024
        latest_bytes = disk_snapshot(output_dir)["latest_bytes"]
        next_write = estimate_next_write_bytes(latest_bytes, adapter_guess)
        _log_disk(next_write)
        require_free_space(output_dir, float(getattr(args, "min_free_disk_gb", 8.0)), next_write)

        def _write(tmp_dir: str) -> None:
            policy.save_pretrained(tmp_dir)
            _save_rng(
                os.path.join(tmp_dir, "trainer_state.pt"),
                {
                    "global_step": int(step),
                    "elapsed_sec": elapsed(),
                    "scheduler": scheduler.state_dict(),
                },
            )
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
                "chat_template.jinja",
            ):
                stale = os.path.join(tmp_dir, name)
                if os.path.isfile(stale):
                    os.remove(stale)

        replace_latest(output_dir, _write)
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
                    "beta": float(args.beta),
                    "seed": int(args.seed),
                },
            )
            log(f"[step {step}] adapter snapshot")

    pref_scale, sft_scale = loss_scales(
        args.loss_mode, float(args.beta), float(args.beta0), float(args.sft_weight)
    )
    log(
        f"lambda0={float(args.sft_weight):.8g} effective_sft_weight={sft_scale:.8g} "
        f"preference_scale={pref_scale:.8g} sft_scale={sft_scale:.8g} "
        f"logprob_precision={precision}"
    )
    global_step = start_step

    def _train_loop() -> None:
        nonlocal global_step
        _log_disk(estimate_next_write_bytes(0, 140 * 1024 * 1024))
        require_free_space(
            output_dir,
            float(getattr(args, "min_free_disk_gb", 8.0)),
            estimate_next_write_bytes(0, 140 * 1024 * 1024),
        )
        if global_step == 0:
            validate(0)
            if int(args.gradient_diagnostics_interval) > 0:
                write_grad_row(0, float("nan"))
                write_adam_direction(0)
        log(
            f"train_dpo_sft start mode={args.loss_mode} beta={args.beta} "
            f"beta0={args.beta0} sft_weight={args.sft_weight} max_steps={args.max_steps} "
            f"from_step={global_step}"
        )
        while global_step < int(args.max_steps):
            batch = batch_at(global_step)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = compute_dpo_sft_loss(
                batch,
                tokenizer,
                policy,
                ref,
                device,
                mode=args.loss_mode,
                beta=float(args.beta),
                beta0=float(args.beta0),
                sft_weight=float(args.sft_weight),
                use_chat_template=USE_CHAT_TEMPLATE,
                precision=precision,
            )
            if not torch.isfinite(loss):
                log(f"[step {global_step}] non-finite loss {loss}")
                raise RuntimeError(f"non-finite loss at step {global_step}")
            loss.backward()
            preclip, clip_coef = _grad_norm_and_clip(params, float(args.grad_clip_norm))
            lr_used = float(optimizer.param_groups[0]["lr"])
            track_update = (
                args.gradient_diagnostics_interval > 0
                and (global_step + 1) % int(args.gradient_diagnostics_interval) == 0
            )
            before = [p.detach().float().clone() for p in params] if track_update else None
            optimizer.step()
            scheduler.step()
            adam_norm = float("nan")
            if before is not None:
                sq = None
                for param, old in zip(params, before):
                    piece = (param.detach().float() - old).pow(2).sum()
                    sq = piece if sq is None else sq + piece
                adam_norm = 0.0 if sq is None else float(torch.sqrt(sq).detach().cpu())
            global_step += 1
            chosen_nll = float(parts["sft_mean"].detach())
            row = {
                "global_step": global_step,
                "learning_rate": lr_used,
                "total_loss": float(loss.detach()),
                "standard_dpo_loss": float(parts["dpo_mean"].detach()),
                "normalized_dpo_loss": float(parts["centered_normalized_dpo"].detach()),
                "sft_loss": chosen_nll,
                "chosen_logps": float(parts["chosen_logps_mean"].detach()),
                "rejected_logps": float(parts["rejected_logps_mean"].detach()),
                "chosen_nll_per_token": chosen_nll,
                "rejected_nll_per_token": float(parts["rejected_nll_mean"].detach()),
                "reference_adjusted_margin": float(parts["delta"].detach().mean()),
                "preference_accuracy": float(parts["accuracy"].detach()),
                "grad_norm_preclip": preclip,
                "clip_coef": clip_coef,
                "gpu_memory_gb": _gpu_gb(),
                "elapsed_sec": elapsed(),
            }
            step_csv.write(row)
            if global_step % int(args.log_every) == 0:
                log(
                    f"[step {global_step}] lr={lr_used:.3e} loss={row['total_loss']:.4f} "
                    f"dpo={row['standard_dpo_loss']:.4f} sft={row['sft_loss']:.4f} "
                    f"margin={row['reference_adjusted_margin']:.4f} "
                    f"acc={row['preference_accuracy']:.3f} grad_norm={preclip:.4e} "
                    f"clip={clip_coef:.3f}"
                )
            if track_update:
                write_grad_row(global_step, adam_norm)
            if global_step in (100, 250, 500):
                write_adam_direction(global_step)
            if global_step % int(args.val_every) == 0 or global_step == int(args.max_steps):
                validate(global_step)
            save_every = int(getattr(args, "save_every", 50))
            if global_step % save_every == 0 or global_step == int(args.max_steps):
                save_checkpoint(global_step)

    try:
        _train_loop()
    except Exception as exc:
        log(f"Run status: FAIL {type(exc).__name__}: {exc}")
        step_csv.close()
        grad_csv.close()
        adam_csv.close()
        val_csv.close()
        raise

    log("Run status: SUCCESS")
    log(f"Run duration: {elapsed() / 3600.0:.2f}h")
    log(f"max_vram_gb={_gpu_gb():.3f}")
    _log_disk(0)
    step_csv.close()
    grad_csv.close()
    adam_csv.close()
    val_csv.close()

