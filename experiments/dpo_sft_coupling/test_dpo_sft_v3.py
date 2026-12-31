# -*- coding: utf-8 -*-
"""CPU checks for FP64 diagnostics, seed transfer, and multi-seed launch prep."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.dpo_sft_checkpoint import REQUIRED_LATEST, latest_is_readable  # noqa: E402
from utils.dpo_sft_grads import (  # noqa: E402
    cosine,
    cosine_report,
    grad_list_cosine,
    grad_list_dot,
    grad_list_norm,
    old_fp32_cosine,
    sign_flip_stats,
)
from utils.dpo_sft_schedule import default_output_dir  # noqa: E402
from utils.dpo_sft_splits import (  # noqa: E402
    load_fixed_splits,
    train_permutation,
    validation_indices,
)
from utils.training_dpo_sft import adam_median_row, check_calibration_transfer  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CosinePrecision(unittest.TestCase):
    def test_long_vector_self_cosine_is_one(self):
        torch.manual_seed(0)
        vec = torch.randn(1_000_000, dtype=torch.float32) * 1e-4
        report = cosine_report(vec, vec)
        self.assertTrue(report["valid"])
        self.assertLess(abs(float(report["cosine"]) - 1.0), 1e-10)

    def test_lora_scale_vector_if_ram_allows(self):
        n = 33_000_000
        try:
            vec = torch.randn(n, dtype=torch.float32) * 1e-4
        except RuntimeError:
            self.skipTest("not enough RAM for 33e6 coordinates")
        old = old_fp32_cosine(vec, vec)
        new = cosine(vec, vec)
        self.assertGreater(old, 1.0)
        self.assertLess(abs(new - 1.0), 1e-10)

    def test_small_values(self):
        torch.manual_seed(1)
        vec = torch.randn(200_000, dtype=torch.float32) * 1e-10
        self.assertLess(abs(cosine(vec, vec) - 1.0), 1e-10)

    def test_collinear_and_opposite(self):
        a = torch.linspace(-1.0, 1.0, 10000)
        self.assertLess(abs(cosine(a, 3.0 * a) - 1.0), 1e-10)
        self.assertLess(abs(cosine(a, -2.0 * a) + 1.0), 1e-10)

    def test_chunked_matches_reference_fp64(self):
        torch.manual_seed(2)
        a = torch.randn(250_000, dtype=torch.float32)
        b = torch.randn(250_000, dtype=torch.float32)
        ref = float(torch.dot(a.double(), b.double()) / (a.double().norm() * b.double().norm()))
        self.assertLess(abs(cosine(a, b) - ref), 1e-12)

    def test_zero_and_none_grads(self):
        zeros = [torch.zeros(8), None]
        self.assertTrue(np.isnan(grad_list_cosine(zeros, zeros)))
        left = [torch.tensor([1.0, 0.0, -1.0]), None]
        right = [torch.tensor([1.0, 0.0, -1.0]), torch.zeros(3)]
        self.assertLess(abs(grad_list_cosine(left, right) - 1.0), 1e-12)
        self.assertEqual(grad_list_norm([None, None]), 0.0)
        self.assertEqual(grad_list_dot([None], [None]), 0.0)
        stats = sign_flip_stats(torch.zeros(4), torch.zeros(4))
        self.assertTrue(np.isnan(stats["sign_flip_fraction"]))

    def test_inputs_are_not_modified_and_chunks_agree(self):
        torch.manual_seed(3)
        a = torch.randn(10000)
        b = torch.randn(10000)
        a_before = a.clone()
        b_before = b.clone()
        first = cosine(a, b)
        second = cosine(a, b)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(a, a_before))
        self.assertTrue(torch.equal(b, b_before))


class DiagnosticsDoNotChangeTraining(unittest.TestCase):
    def test_diagnostics_leave_small_model_trajectory_unchanged(self):
        def run(with_diag: bool):
            torch.manual_seed(0)
            model = nn.Linear(4, 3, bias=False)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            for step in range(6):
                x = torch.ones(5, 4) * (step + 1)
                loss = model(x).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                if with_diag:
                    grads = [p.grad.detach().clone() for p in model.parameters()]
                    flat = torch.cat([g.reshape(-1) for g in grads])
                    _ = cosine(flat, flat)
                    _ = sign_flip_stats(flat, flat)
                opt.step()
            return [p.detach().clone() for p in model.parameters()]

        left = run(False)
        right = run(True)
        for a, b in zip(left, right):
            self.assertTrue(torch.equal(a, b))


class SeedAndCalibration(unittest.TestCase):
    def _args(self, seed, calib=None):
        class Args:
            pass
        args = Args()
        args.seed = seed
        args.sft_weight = 6.664604570455764
        args.beta0 = 0.1
        args.batch_size = 24
        args.calibration_model_seed = calib
        return args

    def _payload(self):
        return {
            "lambda0": 6.664604570455764,
            "model_seed": 43,
            "beta0": 0.1,
            "batch_size": 24,
            "logprob_precision": "fp32",
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        }

    def test_calibration_seed_43_transfers_to_44_and_45(self):
        lora = {"r": 16, "alpha": 32, "dropout": 0.05}
        for seed in (44, 45):
            info = check_calibration_transfer(
                self._payload(),
                self._args(seed, 43),
                precision="fp32",
                lora=lora,
                model_name="Qwen/Qwen3-4B-Instruct-2507",
            )
            self.assertTrue(info["calibration_transferred"])
            self.assertEqual(info["calibration_model_seed"], 43)
            self.assertEqual(info["training_seed"], seed)

    def test_transfer_requires_explicit_flag_and_matching_config(self):
        lora = {"r": 16, "alpha": 32, "dropout": 0.05}
        with self.assertRaises(RuntimeError):
            check_calibration_transfer(
                self._payload(), self._args(44, None), precision="fp32", lora=lora,
                model_name="Qwen/Qwen3-4B-Instruct-2507",
            )
        bad = self._payload()
        bad["batch_size"] = 8
        with self.assertRaises(RuntimeError):
            check_calibration_transfer(
                bad, self._args(44, 43), precision="fp32", lora=lora,
                model_name="Qwen/Qwen3-4B-Instruct-2507",
            )

    def test_validation_indices_do_not_depend_on_training_seed(self):
        left = validation_indices(1920, 512, seed=7)
        right = validation_indices(1920, 512, seed=7)
        self.assertEqual(left, right)

    def test_train_order_differs_across_seeds_and_matches_within_seed(self):
        a = train_permutation(1000, 43)
        b = train_permutation(1000, 44)
        c = train_permutation(1000, 44)
        self.assertNotEqual(a, b)
        self.assertEqual(b, c)

    def test_seed43_output_dirs_do_not_overlap_new_seeds(self):
        old = default_output_dir("/repo", loss_mode="standard_sft", beta=0.01, lr=1e-6, batch_size=24, seed=43)
        new = default_output_dir("/repo", loss_mode="standard_sft", beta=0.01, lr=1e-6, batch_size=24, seed=44)
        self.assertIn("seed_43", old)
        self.assertIn("seed_44", new)
        self.assertNotEqual(old, new)


class AggregationAndKl(unittest.TestCase):
    def test_three_seed_aggregation_does_not_mix_rows(self):
        module = _load("collect_results", "collect_results.py")
        rows = []
        for seed, value in ((43, 1.0), (44, 2.0), (45, 3.0)):
            rows.append({
                "run_id": f"run_{seed}",
                "training_seed": seed,
                "seed": seed,
                "loss_mode": "standard_sft",
                "beta": "0.01",
                "split": "subset512",
                "global_step": "500",
                "smoke": 0,
                "R": str(value),
                "pair_nll_beta1_exact": str(value),
                "chosen_nll_per_token": str(value),
                "pair_accuracy": "0.4",
                "kl_per_token": "0.1",
                "sign_flip_fraction": "0.01",
            })
        agg = module.aggregate_seeds(rows, split="subset512", step=500)
        self.assertEqual(len(agg), 1)
        self.assertEqual(agg[0]["n_seeds"], 3)
        self.assertAlmostEqual(agg[0]["R_mean"], 2.0)
        self.assertAlmostEqual(agg[0]["R_std"], 1.0)

    def test_shared_step_ignores_unmatched_later_steps(self):
        module = _load("collect_results", "collect_results.py")
        rows = [
            {"training_seed": 43, "loss_mode": "standard_sft", "beta": "0.01", "split": "subset512", "global_step": "200", "smoke": 0},
            {"training_seed": 43, "loss_mode": "standard_sft", "beta": "0.01", "split": "subset512", "global_step": "500", "smoke": 0},
            {"training_seed": 44, "loss_mode": "standard_sft", "beta": "0.01", "split": "subset512", "global_step": "200", "smoke": 0},
            {"training_seed": 43, "loss_mode": "smoke", "beta": "0.1", "split": "subset512", "global_step": "3", "smoke": 1},
        ]
        self.assertEqual(module.shared_step(rows, split="subset512"), 200)

    def test_reeval_reads_existing_split_without_n_train_one(self):
        module = _load("reeval_kl_mc", "reeval_kl_mc.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixed_split.json")
            payload = {
                "n_train": 36299,
                "n_val": 8,
                "batch_size": 24,
                "train_batches": [[0]],
                "val_subset": [1, 2, 3],
                "kl_prompts": [1, 2],
                "calibration_seed": 12345,
                "val_split_seed": 7,
            }
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            with open(path, "rb") as handle:
                before = handle.read()
            indices = module.kl_prompt_indices(path, n_val=8, kl_prompts=2)
            self.assertEqual(indices, [1, 2])
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before)
            loaded = load_fixed_splits(path)
            self.assertEqual(loaded["n_train"], 36299)


class AdamMedianEmptySelfCosine(unittest.TestCase):
    def _row(self, beta, batch, self_error, cosine):
        return {
            "global_step": 0,
            "beta": beta,
            "beta0": 0.1,
            "loss_mode": "standard_sft",
            "batch": batch,
            "actual_lr": 0.0,
            "diagnostic_lr": 1e-6,
            "cos_adaptive_to_beta0": cosine,
            "cos_full_update_to_beta0": cosine,
            "cos_grad_to_beta0": cosine,
            "sign_flip_adaptive": 0.2,
            "update_norm_adaptive": 0.0042,
            "update_norm_full": 0.0042,
            "clip_coef": 1.0,
            "cosine_precision": "fp64",
            "cosine_valid": 1,
            "self_cosine_error": self_error,
            "active_coordinates": 10,
            "total_coordinates": 20,
            "sign_flip_count": 2.0,
            "sign_flip_fraction": 0.2,
            "cosine_invalid_reason": "",
        }

    def test_empty_self_cosine_error_stays_empty_off_beta0(self):
        rows = [self._row(0.01, batch, "", 0.58 + 0.01 * batch) for batch in range(4)]
        median = adam_median_row(rows)
        self.assertEqual(median["batch"], "median")
        self.assertEqual(median["self_cosine_error"], "")
        self.assertAlmostEqual(median["cos_adaptive_to_beta0"], 0.595)

    def test_numeric_self_cosine_error_is_median_at_beta0(self):
        rows = [
            self._row(0.1, 0, 0.0, 1.0),
            self._row(0.1, 1, 0.0, 1.0),
            self._row(0.1, 2, 2e-12, 1.0),
            self._row(0.1, 3, 0.0, 1.0),
        ]
        median = adam_median_row(rows)
        self.assertEqual(median["self_cosine_error"], 0.0)
        self.assertEqual(median["cosine_valid"], 1)


class CheckpointWithoutOptimizer(unittest.TestCase):
    def test_latest_is_readable_without_optimizer(self):
        self.assertNotIn("optimizer.pt", REQUIRED_LATEST)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "adapter_model.safetensors"), "wb") as handle:
                handle.write(b"adapter")
            with open(os.path.join(tmp, "adapter_config.json"), "w", encoding="utf-8") as handle:
                handle.write("{}")
            torch.save({"global_step": 50}, os.path.join(tmp, "trainer_state.pt"))
            self.assertTrue(latest_is_readable(tmp))
            self.assertFalse(os.path.isfile(os.path.join(tmp, "optimizer.pt")))


class LaunchDryRun(unittest.TestCase):
    def test_multiseed_dry_run_lists_sixteen_commands(self):
        script = "/home/jovyan/kruzhilov/universal_batch_dpo_sft_multiseed.sh"
        if not os.path.isfile(script):
            self.skipTest("launcher is installed on onlyjobs")
        env = os.environ.copy()
        env["DRY_RUN"] = "1"
        proc = subprocess.run(["bash", script], check=True, capture_output=True, text=True, env=env)
        text = proc.stdout
        self.assertEqual(text.count("CMD:"), 16)
        self.assertIn("seed=44", text)
        self.assertIn("seed=45", text)
        self.assertNotIn("output=/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/dpo_sft_coupling_v2/hsteer_4b_batch24_lr1e6_standard_sft_beta0_01_seed_43", text)
        self.assertIn("lambda0=6.664604570455764", text.replace(" ", ""))


if __name__ == "__main__":
    unittest.main()
