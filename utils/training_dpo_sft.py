# -*- coding: utf-8 -*-
"""Step-budget DPO+SFT loop. Does not call ``train_dpo`` and does not change it."""
from __future__ import annotations

import csv
import json
import os
import random
import time
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

from config.base_config import USE_CHAT_TEMPLATE
from utils.dpo_sft_grads import (
    adamw_hypothetical_update,
    combine_grads,
    cosine,
    enable_dropout_free_checkpointing,
    flat_of,
    l2_norm,
    restore_dropout,
    sign_flip_fraction,
    trainable_parameters,
)
from utils.dpo_sft_schedule import linear_decay_factor
from utils.dpo_sft_splits import ensure_fixed_splits, rows_to_batch, save_json
from utils.losses.dpo_sft import (
    LOG2,
    component_grads,
    compute_dpo_sft_loss,
    forward_pair_logps,
    loss_scales,
    pair_nll_beta1,
    reduce_losses,
)

ADAM_BETAS = (0.01, 0.1, 0.5)
ADAM_MODES = ("standard_sft", "normalized_sft", "corrected_sft", "pure_dpo")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fixed_split_path() -> str:
    return os.path.join(REPO_ROOT, "experiments", "dpo_sft_coupling", "fixed_split.json")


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
        payload = {key: row.get(key, "") for key in self.fieldnames}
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
    sq = torch.zeros((), device="cpu")
    for param in params:
        if param.grad is None:
            continue
        sq = sq + param.grad.detach().float().cpu().pow(2).sum()
    pre = float(torch.sqrt(sq))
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
    tokenizer, policy, ref, device = load_models_and_tokenizer(
        model_name,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        resume_from=resume_adapter,
    )
    if device != "cuda":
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
        optimizer.load_state_dict(
            torch.load(os.path.join(load_from, "optimizer.pt"), map_location="cpu", weights_only=False)
        )
        blob = torch.load(state_path, map_location="cpu", weights_only=False)
        start_step = int(blob["global_step"])
        elapsed_before = float(blob.get("elapsed_sec", 0.0))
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
    }
    save_json(os.path.join(output_dir, "config.json"), config)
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
            "loss_mode",
            "cos_adaptive_to_beta0",
            "sign_flip_adaptive",
            "update_norm_adaptive",
            "update_norm_full",
            "clip_coef",
        ],
    )
    val_csv = _Csv(
        os.path.join(output_dir, "val_metrics.csv"),
        [
            "global_step",
            "split",
            "n_pairs",
            "pair_nll_beta1",
            "pair_accuracy",
            "margin_mean",
            "margin_median",
            "chosen_nll_per_token",
            "rejected_nll_per_token",
            "chosen_logps",
            "rejected_logps",
            "standard_dpo_loss",
            "centered_normalized_dpo_loss",
            "kl_per_token",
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
            )
            rows.append((flat_of(grad_dpo), flat_of(grad_sft), grad_dpo, grad_sft))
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
        for g_dpo, g_sft, _raw_dpo, _raw_sft in packed:
            g_pref = pref_scale * g_dpo
            g_sft_w = sft_scale * g_sft
            total = g_pref + g_sft_w
            g_dpo_norms.append(l2_norm(g_dpo))
            g_sft_norms.append(l2_norm(g_sft))
            g_pref_norms.append(l2_norm(g_pref))
            g_sft_w_norms.append(l2_norm(g_sft_w))
            denom = l2_norm(g_sft_w)
            ratios.append(l2_norm(g_pref) / denom if denom > 0 else float("inf"))
            cos_ds.append(cosine(g_dpo, g_sft))
            cos_td.append(cosine(total, g_pref))
            cos_ts.append(cosine(total, g_sft_w))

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
        log(
            f"[step {step}] grad_diag R={med(ratios):.4g} "
            f"g_dpo={med(g_dpo_norms):.4g} g_sft={med(g_sft_norms):.4g}"
        )

    def write_adam_direction(step: int) -> None:
        def _all():
            by_beta = {}
            for beta in ADAM_BETAS:
                by_beta[beta] = component_on_batches(diag_batches[:1], beta)
            return by_beta

        by_beta = measure(_all)
        lr_now = float(optimizer.param_groups[0]["lr"])
        # One diagnostic batch, mean is that batch. Compare modes at each beta
        # against the same mode at beta0, on this checkpoint and optimizer state.
        for mode in ADAM_MODES:
            updates = {}
            clips = {}
            for beta in ADAM_BETAS:
                _g_dpo, _g_sft, raw_dpo, raw_sft = by_beta[beta][0]
                pref_scale, sft_scale = loss_scales(
                    mode, beta, float(args.beta0), float(args.sft_weight)
                )
                total = combine_grads(raw_dpo, raw_sft, pref_scale, sft_scale)
                adaptive, full, clip_coef, _pre = adamw_hypothetical_update(
                    params,
                    total,
                    optimizer,
                    lr=lr_now,
                    clip_norm=float(args.grad_clip_norm),
                )
                updates[beta] = (adaptive, full)
                clips[beta] = clip_coef
            ref_adaptive = updates[0.1][0]
            for beta in ADAM_BETAS:
                adaptive, full = updates[beta]
                adam_csv.write(
                    {
                        "global_step": step,
                        "beta": beta,
                        "loss_mode": mode,
                        "cos_adaptive_to_beta0": cosine(adaptive, ref_adaptive),
                        "sign_flip_adaptive": sign_flip_fraction(adaptive, ref_adaptive),
                        "update_norm_adaptive": l2_norm(adaptive),
                        "update_norm_full": l2_norm(full),
                        "clip_coef": clips[beta],
                    }
                )
        log(f"[step {step}] adam_direction betas={list(ADAM_BETAS)} modes={list(ADAM_MODES)}")

    @torch.no_grad()
    def eval_indices(indices: Sequence[int]) -> dict:
        sums = {key: 0.0 for key in (
            "nll", "acc", "dpo", "centered", "chosen_lp", "rejected_lp", "chosen_nll", "rejected_nll"
        )}
        deltas = []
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
            nll = pair_nll_beta1(chosen, rejected)
            sums["nll"] += float(nll) * b
            sums["acc"] += float(parts["accuracy"]) * b
            sums["dpo"] += float(parts["dpo_mean"]) * b
            sums["centered"] += float(parts["centered_normalized_dpo"]) * b
            sums["chosen_lp"] += float(parts["chosen_logps_mean"]) * b
            sums["rejected_lp"] += float(parts["rejected_logps_mean"]) * b
            sums["chosen_nll"] += float(parts["sft_mean"]) * b
            sums["rejected_nll"] += float(parts["rejected_nll_mean"]) * b
            deltas.append(parts["delta"].detach().float().cpu())
            n += b
        delta = torch.cat(deltas) if deltas else torch.zeros(0)
        inv = 1.0 / max(1, n)
        return {
            "n_pairs": n,
            "pair_nll_beta1": sums["nll"] * inv,
            "pair_accuracy": sums["acc"] * inv,
            "margin_mean": float(delta.mean()) if delta.numel() else float("nan"),
            "margin_median": float(delta.median()) if delta.numel() else float("nan"),
            "chosen_nll_per_token": sums["chosen_nll"] * inv,
            "rejected_nll_per_token": sums["rejected_nll"] * inv,
            "chosen_logps": sums["chosen_lp"] * inv,
            "rejected_logps": sums["rejected_lp"] * inv,
            "standard_dpo_loss": sums["dpo"] * inv,
            "centered_normalized_dpo_loss": sums["centered"] * inv,
        }

    def maybe_kl(step: int) -> str:
        run_end = step == int(args.max_steps) and int(args.max_steps) >= 500
        if args.skip_kl or not (step == 0 or run_end):
            return ""
        from utils.metrics import estimate_val_kl_mc

        prompts = [val_ds[i]["prompt"] for i in splits["kl_prompts"]]
        log(f"[step {step}] validation KL_MC prompts={len(prompts)} samples=4")
        with torch.no_grad():
            stats = estimate_val_kl_mc(
                policy,
                ref,
                tokenizer,
                prompts,
                device,
                num_samples_per_prompt=int(args.kl_samples),
                max_new_tokens=128,
                use_chat_template=USE_CHAT_TEMPLATE,
                prompt_batch_size=4,
                show_progress=False,
            )
        torch.cuda.empty_cache()
        return f"{stats['per_token']:.8g}"

    def validate(step: int) -> None:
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
        kl = maybe_kl(step) if full else ""
        for name, indices in subsets:
            metrics = eval_indices(indices)
            row = {"global_step": step, "split": name, "kl_per_token": kl if name == "full" else ""}
            row.update(metrics)
            val_csv.write(row)
            log(
                f"[step {step}] val {name} n={metrics['n_pairs']} "
                f"pair_nll_beta1={metrics['pair_nll_beta1']:.4f} "
                f"acc={metrics['pair_accuracy']:.4f} "
                f"margin_mean={metrics['margin_mean']:.4f} "
                f"chosen_nll={metrics['chosen_nll_per_token']:.4f}"
            )
        policy.train()

    def save_checkpoint(step: int) -> None:
        os.makedirs(latest, exist_ok=True)
        policy.save_pretrained(latest)
        torch.save(optimizer.state_dict(), os.path.join(latest, "optimizer.pt"))
        _save_rng(
            os.path.join(latest, "trainer_state.pt"),
            {"global_step": int(step), "elapsed_sec": elapsed()},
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
            stale = os.path.join(latest, name)
            if os.path.isfile(stale):
                os.remove(stale)
        log(f"[step {step}] checkpoint {latest}")

    global_step = start_step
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
        before = [p.detach().float().cpu().clone() for p in params] if track_update else None
        optimizer.step()
        scheduler.step()
        adam_norm = float("nan")
        if before is not None:
            delta = []
            for param, old in zip(params, before):
                delta.append((param.detach().float().cpu() - old).reshape(-1))
            adam_norm = l2_norm(torch.cat(delta))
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
        if global_step in (100, 250, 500) or (
            global_step == int(args.max_steps) and global_step in (100, 250, 500)
        ):
            write_adam_direction(global_step)
        if global_step % int(args.val_every) == 0 or global_step == int(args.max_steps):
            validate(global_step)
        if global_step % 10 == 0 or global_step == int(args.max_steps):
            save_checkpoint(global_step)

    log("Run status: SUCCESS")
    log(f"Run duration: {elapsed() / 3600.0:.2f}h")
    step_csv.close()
    grad_csv.close()
    adam_csv.close()
    val_csv.close()
