# -*- coding: utf-8 -*-
"""Automatic checker for A/B/C/D strict smokes. Reports the first error."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.lsc_abcd_loss import expected_inside_and_multiplier, expected_total_loss

PROTOCOL = "lsc_abcd_strict_v1"
ROLES = ("A", "B", "C", "D")
STAGES = ("before_forward", "after_forward", "after_backward", "after_optimizer")
BETA0 = 0.1
LOG2 = math.log(2.0)
# BF16 unit roundoff is about 2^-7. A factor-of-three map of a BF16-computed
# gradient can accumulate a few percent. 5% relative on GPU norms is the
# predeclared smoke bound. CPU FP32 uses a tighter bound. Identical-prefix
# checks stay exact.
GPU_SCALE_RTOL = 5e-2
CPU_SCALE_RTOL = 1e-4
CPU_SCALE_ATOL = 1e-6
PREFIX_ATOL = 1e-6


class SmokeError(RuntimeError):
    def __init__(self, step, role, stage, field, detail):
        self.step = step
        self.role = role
        self.stage = stage
        self.field = field
        self.detail = detail
        super().__init__(
            f"step={step} role={role} stage={stage} field={field}: {detail}"
        )


def _read_csv(path: str) -> List[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _status(run_dir: str) -> str:
    path = os.path.join(run_dir, "train.log")
    if not os.path.isfile(path):
        return "missing"
    text = open(path, encoding="utf-8").read()
    if "Run status: SUCCESS" in text:
        return "success"
    if "Run status: FAIL" in text or "Traceback" in text:
        return "failed"
    return "incomplete"


def _finite(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _fail(step, role, stage, field, detail):
    raise SmokeError(step, role, stage, field, detail)


def _index_diag(rows: List[dict]) -> Dict[Tuple[int, str], dict]:
    out = {}
    for row in rows:
        key = (int(row["step"]), str(row["stage"]))
        if key in out:
            _fail(key[0], row.get("role"), key[1], "duplicate", "duplicate diagnostic row")
        out[key] = row
    return out


def compare(
    root: str,
    *,
    seed: int = 43,
    expected_steps: int = 4,
    mode: str = "synthetic",
    device: str = "gpu",
) -> dict:
    dirs = {role: os.path.join(root, f"seed_{int(seed)}", role) for role in ROLES}
    for role, path in dirs.items():
        status = _status(path)
        if status != "success":
            _fail(0, role, "status", "SUCCESS", f"{path} status={status}")
        cfg_path = os.path.join(path, "config.json")
        if not os.path.isfile(cfg_path):
            _fail(0, role, "config", "config.json", "missing")
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        if cfg.get("protocol") != PROTOCOL:
            _fail(0, role, "config", "protocol", cfg.get("protocol"))
        if cfg.get("determinism_mode") != "strict":
            _fail(0, role, "config", "determinism_mode", cfg.get("determinism_mode"))
        if int(cfg.get("stop_after_steps", -1)) != int(expected_steps):
            _fail(0, role, "config", "stop_after_steps", cfg.get("stop_after_steps"))
        if int(expected_steps) == 4 and int(cfg.get("max_steps", -1)) not in (4, 500):
            _fail(0, role, "config", "max_steps", cfg.get("max_steps"))
        if int(cfg.get("max_steps", -1)) == 500 and int(expected_steps) == 4:
            pass
        elif int(cfg.get("max_steps", -1)) != int(expected_steps) and int(cfg.get("max_steps", -1)) != 500:
            _fail(0, role, "config", "max_steps", cfg.get("max_steps"))

    steps = {}
    diags = {}
    for role, path in dirs.items():
        rows = _read_csv(os.path.join(path, "train_steps.csv"))
        indexed = {}
        for row in rows:
            step = int(float(row["global_step"]))
            if step in indexed:
                _fail(step, role, "csv", "duplicate", "duplicate step")
            indexed[step] = row
        if sorted(indexed) != list(range(1, expected_steps + 1)):
            _fail(0, role, "csv", "steps", f"expected 1..{expected_steps}, got {sorted(indexed)}")
        steps[role] = indexed
        diag_rows = _read_jsonl(os.path.join(path, "diag_hashes.jsonl"))
        diags[role] = _index_diag(diag_rows)
        for step in range(1, expected_steps + 1):
            for stage in STAGES:
                if (step, stage) not in diags[role]:
                    _fail(step, role, stage, "missing", "missing diagnostic stage")

    expected_beta = {
        "synthetic": {1: 0.1, 2: 0.1, 3: 0.3, 4: 0.3},
        "online": None,
    }[mode]
    expected_lr = {1: 0.0, 2: 4e-8, 3: 8e-8, 4: 1.2e-7}

    for step in range(1, expected_steps + 1):
        hashes = [steps[role][step].get("batch_hash") for role in ROLES]
        if len(set(hashes)) != 1 or not hashes[0]:
            _fail(step, "ABCD", "csv", "batch_hash", hashes)
        rngs = [steps[role][step].get("rng_sha256") for role in ROLES]
        if len(set(rngs)) != 1 or not rngs[0]:
            _fail(step, "ABCD", "csv", "rng_sha256", rngs)
        betas = [_finite(steps[role][step].get("beta_t")) for role in ROLES]
        if any(item is None for item in betas) or len({round(item, 15) for item in betas}) != 1:
            _fail(step, "ABCD", "csv", "beta_t", betas)
        beta_t = float(betas[0])
        if expected_beta is not None and abs(beta_t - expected_beta[step]) > 1e-12:
            _fail(step, "B", "csv", "beta_t", f"{beta_t} != {expected_beta[step]}")
        if mode == "online" and step == 1:
            if int(float(steps["B"][step].get("controller_active", 0))) != 1:
                _fail(step, "B", "csv", "controller_active", "controller did not activate")
            margin = _finite(steps["B"][step].get("controller_reference_adjusted_margin"))
            if margin is not None and abs(margin) <= 1e-12:
                expect = 0.1 * math.exp(0.04)
                if abs(beta_t - expect) > 1e-12:
                    _fail(step, "B", "csv", "beta_t", f"{beta_t} != {expect}")
            elif abs(beta_t - 0.1) <= 0.0:
                _fail(step, "B", "csv", "beta_t", "online controller did not change beta")
        lrs = [_finite(steps[role][step].get("learning_rate")) for role in ROLES]
        if any(item is None for item in lrs) or max(lrs) - min(lrs) > 1e-18:
            _fail(step, "ABCD", "csv", "learning_rate", lrs)
        horizon = 500
        cfg_path = os.path.join(dirs["A"], "config.json")
        if os.path.isfile(cfg_path):
            horizon = int(json.load(open(cfg_path, encoding="utf-8")).get("max_steps", 500))
        if horizon == 500 and step in expected_lr and abs(float(lrs[0]) - expected_lr[step]) > 1e-18:
            _fail(step, "ABCD", "csv", "learning_rate", f"{lrs[0]} != {expected_lr[step]}")
        for role in ROLES:
            inside, mult = expected_inside_and_multiplier(role, beta_t, BETA0)
            got_inside = _finite(steps[role][step].get("beta_inside"))
            got_mult = _finite(steps[role][step].get("loss_multiplier"))
            if got_inside is None or abs(got_inside - inside) > 1e-12:
                _fail(step, role, "csv", "beta_inside", f"{got_inside} != {inside}")
            if got_mult is None or abs(got_mult - mult) > 1e-12:
                _fail(step, role, "csv", "loss_multiplier", f"{got_mult} != {mult}")
            raw = _finite(steps[role][step].get("standard_dpo_loss"))
            total = _finite(steps[role][step].get("total_loss"))
            if raw is None or total is None:
                _fail(step, role, "csv", "loss", "missing loss")
            expect = expected_total_loss(role, raw, beta_t, BETA0)
            if abs(total - expect) > 2e-5 + 2e-5 * abs(expect):
                _fail(step, role, "csv", "total_loss", f"{total} != {expect}")

        identical_beta = abs(beta_t - BETA0) <= 0.0
        first_active = (mode == "synthetic" and step == 3) or (mode == "online" and step == 1)
        if identical_beta or first_active:
            for stage in STAGES:
                payloads = []
                for role in ROLES:
                    row = dict(diags[role][(step, stage)])
                    row.pop("worker_id", None)
                    row.pop("role", None)
                    payloads.append(row)
                for role, payload in zip(ROLES[1:], payloads[1:]):
                    if stage == "before_forward" and payload != payloads[0]:
                        _fail(step, role, stage, "diag", "identical prefix mismatch")
                    if stage == "after_forward":
                        for field in (
                            "chosen_logps",
                            "rejected_logps",
                            "ref_chosen_logps",
                            "ref_rejected_logps",
                            "margin",
                        ):
                            if payload.get(field) != payloads[0].get(field):
                                _fail(step, role, stage, field, "prefix mismatch")
                    if identical_beta and stage in ("after_backward", "after_optimizer"):
                        left = dict(payloads[0])
                        right = dict(payload)
                        if right != left:
                            _fail(step, role, stage, "diag", "identical prefix mismatch")
            if identical_beta:
                raws = [_finite(steps[role][step]["standard_dpo_loss"]) for role in ROLES]
                if max(raws) - min(raws) > PREFIX_ATOL:
                    _fail(step, "ABCD", "csv", "standard_dpo_loss", raws)
                totals = {role: _finite(steps[role][step]["total_loss"]) for role in ROLES}
                if abs(totals["C"] - (totals["B"] - LOG2)) > 2e-5:
                    _fail(step, "C", "csv", "total_loss", "C must differ from B by log(2)")
            if mode == "synthetic" and step == 3:
                raw = {role: _finite(steps[role][step]["standard_dpo_loss"]) for role in ROLES}
                total = {role: _finite(steps[role][step]["total_loss"]) for role in ROLES}
                if abs(raw["A"] - raw["D"]) > PREFIX_ATOL:
                    _fail(step, "D", "csv", "standard_dpo_loss", "raw_dpo_A != raw_dpo_D")
                if abs(raw["B"] - raw["C"]) > PREFIX_ATOL:
                    _fail(step, "C", "csv", "standard_dpo_loss", "raw_dpo_B != raw_dpo_C")
                if abs(total["A"] - raw["A"]) > PREFIX_ATOL:
                    _fail(step, "A", "csv", "total_loss", "total_A != raw_A")
                if abs(total["B"] - raw["B"]) > PREFIX_ATOL:
                    _fail(step, "B", "csv", "total_loss", "total_B != raw_B")
                if abs(total["C"] - (raw["C"] - LOG2) / 3.0) > 2e-5:
                    _fail(step, "C", "csv", "total_loss", "total_C formula")
                if abs(total["D"] - 3.0 * raw["D"]) > 2e-5:
                    _fail(step, "D", "csv", "total_loss", "total_D formula")
                g = {role: _finite(steps[role][step]["gradient_norm"]) for role in ROLES}
                rtol = GPU_SCALE_RTOL if device == "gpu" else CPU_SCALE_RTOL
                atol = 0.0 if device == "gpu" else CPU_SCALE_ATOL
                if abs(g["D"] - 3.0 * g["A"]) > atol + rtol * max(abs(g["D"]), abs(3.0 * g["A"])):
                    _fail(step, "D", "after_backward", "gradient_norm", f"g_D={g['D']} 3*g_A={3*g['A']}")
                if abs(g["B"] - 3.0 * g["C"]) > atol + rtol * max(abs(g["B"]), abs(3.0 * g["C"])):
                    _fail(step, "B", "after_backward", "gradient_norm", f"g_B={g['B']} 3*g_C={3*g['C']}")

    return {
        "ok": True,
        "protocol": PROTOCOL,
        "seed": seed,
        "steps": expected_steps,
        "mode": mode,
        "gpu_scale_rtol": GPU_SCALE_RTOL,
        "cpu_scale_rtol": CPU_SCALE_RTOL,
        "note": (
            "GPU scaled-gradient check uses a 5% relative bound because BF16 "
            "roundoff is about 2^-7 and a factor-of-three map can accumulate "
            "a few percent. Identical-prefix stages stay exact."
        ),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--expected-steps", type=int, default=4)
    parser.add_argument("--mode", choices=("synthetic", "online"), default="synthetic")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args(argv)
    try:
        report = compare(
            args.root,
            seed=args.seed,
            expected_steps=args.expected_steps,
            mode=args.mode,
            device=args.device,
        )
    except SmokeError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        raise SystemExit(1)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
