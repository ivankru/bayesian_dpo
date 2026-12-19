# -*- coding: utf-8 -*-
"""CPU checks for the DPO+SFT v2 fixes. No Qwen download and no GPU training."""
from __future__ import annotations

import csv
import json
import os
import random
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.dpo_sft_checkpoint import replace_latest, require_free_space  # noqa: E402
from utils.dpo_sft_grads import adamw_hypothetical_update, sign_flip_fraction  # noqa: E402
from utils.dpo_sft_schedule import linear_decay_factor  # noqa: E402
from utils.dpo_sft_splits import calibration_batches  # noqa: E402
from utils.losses.dpo_sft import (  # noqa: E402
    pair_nll_beta1_exact_values,
    pair_nll_beta1_legacy_values,
)
from utils.metrics.dpo_logps import get_logps, sum_response_logprobs  # noqa: E402
from utils.metrics.val_kl_mc import (  # noqa: E402
    full_distribution_generate_kwargs,
    generated_response_mask,
)
from utils.training_dpo_sft import _Csv, _frozen_rng, resume_config_mismatches  # noqa: E402


class PairNllExact(unittest.TestCase):
    def test_exact_matches_softplus_and_legacy_caps(self):
        diffs = torch.tensor([-200.0, -100.0, -30.0, -10.0, 0.0, 10.0, 30.0, 100.0, 200.0])
        chosen = diffs
        rejected = torch.zeros_like(diffs)
        exact = pair_nll_beta1_exact_values(chosen, rejected)
        legacy = pair_nll_beta1_legacy_values(chosen, rejected)
        ref = F.softplus(-diffs)
        self.assertTrue(torch.allclose(exact, ref, atol=1e-5, rtol=1e-5))
        self.assertAlmostEqual(float(legacy[1]), 27.631021115928547, places=4)
        self.assertGreater(float(exact[1]), 99.0)
        self.assertTrue(torch.allclose(exact[4:], legacy[4:], atol=1e-5))


class LogprobPrecision(unittest.TestCase):
    def test_fp32_sum_matches_reference_on_long_bf16_row(self):
        torch.manual_seed(0)
        length = 256
        vocab = 32
        logits = torch.randn(length + 1, vocab, dtype=torch.bfloat16)
        ids = torch.randint(0, vocab, (length + 1,))
        got = sum_response_logprobs(logits, ids, 1, length + 1, precision="fp32")
        ref = torch.log_softmax(logits[:-1].float(), dim=-1).gather(-1, ids[1:].unsqueeze(-1)).squeeze(-1)
        self.assertEqual(got.dtype, torch.float32)
        self.assertTrue(torch.allclose(got, ref.sum(dtype=torch.float32), atol=1e-4, rtol=1e-4))

    def test_legacy_bf16_sum_can_lose_small_differences(self):
        length = 2048
        vocab = 8
        logits = torch.zeros(length + 1, vocab, dtype=torch.bfloat16)
        ids = torch.zeros(length + 1, dtype=torch.long)
        legacy = sum_response_logprobs(logits, ids, 1, length + 1, precision="legacy")
        fp32 = sum_response_logprobs(logits, ids, 1, length + 1, precision="fp32")
        ref = torch.log_softmax(logits[:-1].float(), dim=-1)[:, 0].sum(dtype=torch.float32)
        self.assertLess(abs(float(fp32) - float(ref)), 1e-3)
        self.assertEqual(legacy.dtype, torch.bfloat16)

    def test_fp32_backward_matches_reference(self):
        torch.manual_seed(1)
        logits = torch.randn(6, 5, requires_grad=True)
        ids = torch.tensor([0, 1, 2, 3, 4, 1])
        got = sum_response_logprobs(logits, ids, 1, 6, precision="fp32")
        got.backward()
        grad_got = logits.grad.detach().clone()
        logits.grad = None
        ref = torch.log_softmax(logits[:-1].float(), dim=-1).gather(-1, ids[1:].unsqueeze(-1)).squeeze(-1).sum()
        ref.backward()
        self.assertTrue(torch.allclose(grad_got, logits.grad, atol=1e-5, rtol=1e-5))

    def test_default_get_logps_precision_stays_legacy(self):
        self.assertEqual(get_logps.__defaults__[-1], "legacy")


class _ChatTok:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [2, 3]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(piece) for piece in str(text).split()]}


class _ConstModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.1))

    def forward(self, input_ids, attention_mask=None, **kwargs):
        batch, time = input_ids.shape
        logits = self.bias + torch.arange(8, dtype=torch.float32).view(1, 1, 8)
        return type("Out", (), {"logits": logits.expand(batch, time, 8).clone()})()


class ChatTemplateLogps(unittest.TestCase):
    def test_chat_template_branch_counts_response_tokens(self):
        logps, lengths = get_logps(
            _ConstModel(),
            _ChatTok(),
            ["hello"],
            ["4 5 6"],
            "cpu",
            16,
            32,
            use_chat_template=True,
            return_lengths=True,
            precision="fp32",
        )
        self.assertEqual(int(lengths[0]), 3)
        self.assertTrue(torch.isfinite(logps).all())


class KlGenerationAndMask(unittest.TestCase):
    def test_top_p_one_is_explicit(self):
        tok = type("Tok", (), {"pad_token_id": 0, "eos_token_id": 1})()
        kwargs = full_distribution_generate_kwargs(
            tok, max_new_tokens=8, num_return_sequences=2, temperature=1.0, top_k=0, top_p=1.0
        )
        self.assertEqual(kwargs["do_sample"], True)
        self.assertEqual(kwargs["temperature"], 1.0)
        self.assertEqual(kwargs["top_k"], 0)
        self.assertEqual(kwargs["top_p"], 1.0)
        self.assertEqual(kwargs["repetition_penalty"], 1.0)
        self.assertIsNone(kwargs["min_p"])
        self.assertEqual(kwargs["no_repeat_ngram_size"], 0)

    def test_first_eos_counts_when_pad_equals_eos(self):
        suffix = torch.tensor([[5, 7, 1, 1, 1], [4, 6, 8, 0, 0]])
        mask = generated_response_mask(suffix, eos_token_id=1, pad_token_id=1)
        self.assertEqual(mask[0].tolist(), [True, True, True, False, False])
        mask_pad = generated_response_mask(suffix, eos_token_id=9, pad_token_id=0)
        self.assertEqual(mask_pad[1].tolist(), [True, True, True, False, False])

    def test_identical_policy_and_reference_have_zero_log_ratio(self):
        torch.manual_seed(0)
        logits = torch.randn(5, 7)
        ids = torch.tensor([0, 1, 2, 3, 4])
        left = sum_response_logprobs(logits, ids, 1, 5, precision="fp32")
        right = sum_response_logprobs(logits.clone(), ids, 1, 5, precision="fp32")
        self.assertAlmostEqual(float(left - right), 0.0, places=6)

    def test_csv_keeps_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "val.csv")
            writer = _Csv(path, ["kl_per_token", "other"])
            writer.write({"kl_per_token": 0.0, "other": None})
            writer.close()
            with open(path, encoding="utf-8", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["kl_per_token"], "0.0")
            self.assertEqual(row["other"], "")


class AdamDirection(unittest.TestCase):
    def test_diagnostic_lr_is_finite_when_scheduler_lr_is_zero(self):
        param = nn.Parameter(torch.tensor([0.2, -0.1]))
        opt = torch.optim.AdamW([param], lr=1e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: linear_decay_factor(step, 500))
        self.assertEqual(float(opt.param_groups[0]["lr"]), 0.0)
        grad = torch.tensor([0.3, -0.2])
        adaptive, full, _coef, _pre = adamw_hypothetical_update(
            [param], [grad], opt, lr=1e-6, clip_norm=0.0
        )
        self.assertTrue(torch.isfinite(adaptive).all())
        self.assertGreater(float(adaptive.norm()), 0.0)
        self.assertEqual(float(sched.get_last_lr()[0]), 0.0)

    def test_hypothetical_matches_after_nonzero_moments_and_clip(self):
        torch.manual_seed(2)
        param = nn.Parameter(torch.tensor([0.4, -0.3, 0.2]))
        opt = torch.optim.AdamW([param], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        for scale in (0.2, -0.1, 0.05):
            param.grad = torch.tensor([scale, -scale, 0.5 * scale])
            opt.step()
        grad = torch.tensor([0.7, -0.2, 0.1])
        before_state = {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[param].items()}
        adaptive, full, coef, pre = adamw_hypothetical_update(
            [param], [grad], opt, lr=1e-3, clip_norm=0.2
        )
        self.assertLess(coef, 1.0)
        self.assertGreater(pre, 0.2)
        for key, value in before_state.items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(opt.state[param][key], value))
        clone = nn.Parameter(param.detach().clone())
        opt2 = torch.optim.AdamW([clone], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        opt2.state[clone] = {
            key: (value.clone() if torch.is_tensor(value) else value)
            for key, value in opt.state[param].items()
        }
        clone.grad = grad.clone()
        torch.nn.utils.clip_grad_norm_([clone], 0.2)
        before = clone.detach().clone()
        opt2.step()
        actual = (clone.detach() - before).reshape(-1)
        self.assertTrue(torch.allclose(full, actual.cpu(), atol=1e-6, rtol=1e-5))

    def test_none_grad_skips_weight_decay(self):
        param = nn.Parameter(torch.tensor([1.0, -1.0]))
        opt = torch.optim.AdamW([param], lr=1e-3, weight_decay=0.1)
        _adaptive, full, _coef, _pre = adamw_hypothetical_update(
            [param], [None], opt, lr=1e-3, clip_norm=0.0
        )
        self.assertTrue(torch.equal(full, torch.zeros(2)))

    def test_sign_flip_ignores_double_zeros(self):
        a = torch.tensor([1.0, 0.0, -1.0, 0.0])
        b = torch.tensor([-1.0, 0.0, -1.0, 0.0])
        self.assertAlmostEqual(sign_flip_fraction(a, b), 0.5)


class RngAndResume(unittest.TestCase):
    def test_frozen_rng_restores_python_numpy_torch(self):
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        before = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        with _frozen_rng():
            random.random()
            np.random.rand()
            torch.rand(1)
        after = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        self.assertEqual(before, after)

    def test_resume_rejects_missing_v2_keys(self):
        previous = {"model": "m", "seed": 43}
        current = {
            "model": "m",
            "dataset": "helpsteer3",
            "seed": 43,
            "beta": 0.1,
            "beta0": 0.1,
            "sft_weight": 1.0,
            "loss_mode": "pure_dpo",
            "batch_size": 24,
            "lr": 1e-6,
            "max_steps": 20,
            "adam_eps": 1e-8,
            "weight_decay": 0.01,
            "lora": {},
            "logprob_precision": "fp32",
            "metrics_version": "dpo_sft_v2",
            "kl_estimator_version": "mc_full_policy_v2",
        }
        mismatches = resume_config_mismatches(previous, current)
        self.assertTrue(any(item.startswith("metrics_version:") for item in mismatches))

    def test_cpu_resume_matches_continuous_training(self):
        def run(steps, state=None):
            torch.manual_seed(0)
            model = nn.Linear(3, 2, bias=False)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lr_lambda=lambda step: linear_decay_factor(step, 20)
            )
            start = 0
            if state is not None:
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["sched"])
                start = int(state["step"])
            for step in range(start, steps):
                x = torch.ones(4, 3) * (step + 1)
                loss = model(x).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            blob = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "step": steps,
                "lr": float(opt.param_groups[0]["lr"]),
            }
            return blob

        continuous = run(20)
        first = run(10)
        resumed = run(20, first)
        self.assertEqual(resumed["step"], 20)
        self.assertAlmostEqual(resumed["lr"], continuous["lr"], places=8)
        for key in continuous["model"]:
            self.assertTrue(torch.allclose(resumed["model"][key], continuous["model"][key], atol=1e-6))
        left = resumed["opt"]["state"][0]["exp_avg"]
        right = continuous["opt"]["state"][0]["exp_avg"]
        self.assertTrue(torch.allclose(left, right, atol=1e-6))


class CheckpointAndDisk(unittest.TestCase):
    def test_failed_write_keeps_previous_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            latest = os.path.join(tmp, "latest")
            os.makedirs(latest)
            marker = os.path.join(latest, "adapter_config.json")
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write("{}")

            def boom(_tmp_dir):
                raise OSError("simulated disk full")

            with self.assertRaises(OSError):
                replace_latest(tmp, boom)
            self.assertTrue(os.path.isfile(marker))

    def test_rotation_keeps_one_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(name):
                def _write(directory):
                    for filename in (
                        "adapter_model.safetensors",
                        "adapter_config.json",
                        "trainer_state.pt",
                    ):
                        path = os.path.join(directory, filename)
                        if filename.endswith(".pt"):
                            torch.save({"name": name}, path)
                        else:
                            with open(path, "w", encoding="utf-8") as handle:
                                handle.write(name)
                return _write

            replace_latest(tmp, write("one"))
            replace_latest(tmp, write("two"))
            self.assertTrue(os.path.isdir(os.path.join(tmp, "latest")))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "latest.prev")))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "latest.tmp")))
            with open(os.path.join(tmp, "latest", "adapter_config.json"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "two")
            self.assertFalse(os.path.isfile(os.path.join(tmp, "latest", "optimizer.pt")))

    def test_low_disk_raises_before_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                require_free_space(tmp, min_free_gb=10 ** 9, next_write_bytes=1)


class CollectAndCalibration(unittest.TestCase):
    def test_calibration_batches_are_reproducible(self):
        left = calibration_batches(1000, batch_size=24, n_batches=2, seed=12345)
        right = calibration_batches(1000, batch_size=24, n_batches=2, seed=12345)
        self.assertEqual(left, right)

    def test_collect_keeps_splits_apart_and_incomplete_runs(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "collect_results",
            os.path.join(os.path.dirname(__file__), "collect_results.py"),
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        collect = module.collect

        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "run_a")
            os.makedirs(run)
            with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "seed": 43,
                        "beta": 0.01,
                        "beta0": 0.1,
                        "sft_weight": 1.0,
                        "loss_mode": "standard_sft",
                        "logprob_precision": "fp32",
                    },
                    handle,
                )
            with open(os.path.join(run, "val_metrics.csv"), "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["global_step", "split", "pair_nll_beta1"])
                writer.writeheader()
                writer.writerow({"global_step": 0, "split": "subset512", "pair_nll_beta1": 1.5})
                writer.writerow({"global_step": 0, "split": "full", "pair_nll_beta1": 2.5})
            rows = collect(tmp)
            splits = {(row["global_step"], row["split"], row["pair_nll_beta1"]) for row in rows}
            self.assertIn(("0", "subset512", "1.5"), splits)
            self.assertIn(("0", "full", "2.5"), splits)
            self.assertEqual(rows[0]["run_status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
