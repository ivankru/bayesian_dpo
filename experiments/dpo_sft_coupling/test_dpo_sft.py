# -*- coding: utf-8 -*-
"""CPU checks for the DPO+SFT coupling losses. No dataset and no GPU."""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.dpo_sft_grads import adamw_hypothetical_update, l2_norm  # noqa: E402
from utils.dpo_sft_schedule import (  # noqa: E402
    default_output_dir,
    linear_decay_factor,
    lr_tag,
    warmup_steps,
)
from utils.dpo_sft_splits import calibration_batches, train_permutation  # noqa: E402
from utils.losses.dpo_sft import (  # noqa: E402
    LOG2,
    compute_dpo_sft_loss,
    dpo_per_example,
    loss_scales,
    reduce_losses,
    sft_per_example,
    theory_R,
)
from utils.metrics.dpo_logps import get_logps  # noqa: E402


def _pack(theta, fc, fr, ref_c, ref_r, length, mode, beta, beta0, lam):
    chosen = fc @ theta
    rejected = fr @ theta
    return reduce_losses(
        chosen,
        rejected,
        ref_c,
        ref_r,
        length,
        length,
        mode=mode,
        beta=beta,
        beta0=beta0,
        sft_weight=lam,
    )


class LossIdentities(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.beta0 = 0.1
        self.lam = 0.37
        self.theta = nn.Parameter(torch.randn(5))
        self.fc = torch.randn(8, 5)
        self.fr = torch.randn(8, 5)
        self.length = torch.full((8,), 4)
        self.ref_c = torch.randn(8)
        self.ref_r = torch.randn(8)

    def test_softplus_matches_logsigmoid(self):
        delta = torch.randn(16)
        for beta in (0.01, 0.1, 0.5):
            got = dpo_per_example(delta, beta)
            ref = -F.logsigmoid(beta * delta.float())
            self.assertTrue(torch.allclose(got, ref, atol=1e-6, rtol=1e-6))

    def test_value_and_grad_identity(self):
        for beta in (0.01, 0.1, 0.5):
            loss_b, _ = _pack(
                self.theta, self.fc, self.fr, self.ref_c, self.ref_r, self.length,
                "normalized_sft", beta, self.beta0, self.lam,
            )
            loss_c, _ = _pack(
                self.theta, self.fc, self.fr, self.ref_c, self.ref_r, self.length,
                "corrected_sft", beta, self.beta0, self.lam,
            )
            self.assertTrue(
                torch.allclose(loss_c, (beta / self.beta0) * loss_b + LOG2, atol=1e-5)
            )
            grad_b = torch.autograd.grad(loss_b, self.theta, retain_graph=True)[0]
            grad_c = torch.autograd.grad(loss_c, self.theta)[0]
            self.assertTrue(torch.allclose(grad_c, (beta / self.beta0) * grad_b, atol=1e-5))

    def test_same_grad_at_beta0(self):
        grads = {}
        losses = {}
        for mode in ("standard_sft", "normalized_sft", "corrected_sft"):
            loss, _ = _pack(
                self.theta, self.fc, self.fr, self.ref_c, self.ref_r, self.length,
                mode, self.beta0, self.beta0, self.lam,
            )
            losses[mode] = loss.detach()
            grads[mode] = torch.autograd.grad(loss, self.theta)[0]
        self.assertTrue(torch.allclose(grads["standard_sft"], grads["normalized_sft"], atol=1e-5))
        self.assertTrue(torch.allclose(grads["standard_sft"], grads["corrected_sft"], atol=1e-5))
        self.assertTrue(torch.allclose(losses["standard_sft"], losses["corrected_sft"], atol=1e-5))
        self.assertTrue(
            torch.allclose(losses["normalized_sft"], losses["standard_sft"] - LOG2, atol=1e-5)
        )

    def test_normalized_pref_grad_independent_of_beta_at_delta0(self):
        theta = nn.Parameter(torch.zeros(5))
        grads = []
        for beta in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
            chosen = self.fc @ theta
            rejected = self.fr @ theta
            delta = chosen - rejected
            dpo = dpo_per_example(delta, beta).mean()
            pref = (self.beta0 / beta) * (dpo - LOG2)
            grads.append(torch.autograd.grad(pref, theta)[0])
        for grad in grads[1:]:
            self.assertTrue(torch.allclose(grads[0], grad, atol=1e-5))

    def test_R_matches_theory_at_delta0(self):
        theta = nn.Parameter(torch.zeros(5))
        length = self.length

        def components(beta):
            chosen = self.fc @ theta
            rejected = self.fr @ theta
            delta = chosen - rejected
            dpo = dpo_per_example(delta, beta).mean()
            sft = sft_per_example(chosen, length).mean()
            g_dpo = torch.autograd.grad(dpo, theta, retain_graph=True)[0]
            g_sft = torch.autograd.grad(sft, theta)[0]
            return g_dpo, g_sft

        g_dpo0, g_sft = components(self.beta0)
        lam = l2_norm(g_dpo0.detach()) / l2_norm(g_sft.detach())
        for beta in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
            g_dpo, g_sft_b = components(beta)
            for mode in ("standard_sft", "normalized_sft", "corrected_sft"):
                pref_scale, sft_scale = loss_scales(mode, beta, self.beta0, lam)
                numer = l2_norm((pref_scale * g_dpo).detach())
                denom = l2_norm((sft_scale * g_sft_b).detach())
                ratio = numer / denom
                self.assertAlmostEqual(ratio, theory_R(mode, beta, self.beta0), places=4)

    def test_sft_ignores_zero_length(self):
        logps = torch.tensor([1.0, 2.0, 3.0])
        length = torch.tensor([2, 0, 4])
        got = sft_per_example(logps, length)
        self.assertEqual(float(got[1]), 0.0)
        self.assertAlmostEqual(float(got[0]), -0.5, places=6)


class ScheduleAndSplits(unittest.TestCase):
    def test_warmup_is_five_percent_of_500(self):
        self.assertEqual(warmup_steps(500), 25)
        self.assertEqual(linear_decay_factor(0, 500), 0.0)
        self.assertEqual(linear_decay_factor(25, 500), 1.0)
        self.assertEqual(linear_decay_factor(500, 500), 0.0)
        self.assertGreater(linear_decay_factor(499, 500), 0.0)

    def test_lr_tag_matches_existing_launcher(self):
        self.assertEqual(lr_tag(1e-6), "1e6")
        self.assertEqual(lr_tag(2e-4), "2e4")

    def test_output_names_share_seed_and_budget(self):
        left = default_output_dir("/repo", loss_mode="standard_sft", beta=0.01, lr=1e-6, batch_size=24, seed=43)
        right = default_output_dir("/repo", loss_mode="normalized_sft", beta=0.01, lr=1e-6, batch_size=24, seed=43)
        self.assertIn("standard_sft_beta0_01_seed_43", left)
        self.assertIn("normalized_sft_beta0_01_seed_43", right)
        pure = default_output_dir("/repo", loss_mode="pure_sft", beta=0.1, lr=1e-6, batch_size=24, seed=43)
        self.assertNotIn("beta", pure.split("pure_sft")[-1])

    def test_calibration_split_does_not_use_training_generator(self):
        torch.manual_seed(43)
        before = torch.rand(1)
        batches = calibration_batches(1000, batch_size=24, n_batches=2, seed=12345)
        after = torch.rand(1)
        torch.manual_seed(43)
        again = torch.rand(1)
        self.assertTrue(torch.equal(before, again))
        self.assertFalse(torch.equal(before, after))
        order_a = train_permutation(1000, 43)
        order_b = train_permutation(1000, 43)
        self.assertEqual(order_a, order_b)
        self.assertEqual(len(batches[0]), 24)
        self.assertEqual(len(set(batches[0] + batches[1])), 48)


class _Batch(dict):
    def to(self, device):
        out = _Batch()
        for key, value in self.items():
            out[key] = value.to(device) if torch.is_tensor(value) else value
        return out


class _Tok:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, padding=True, truncation=True, max_length=32, return_tensors="pt"):
        encoded = []
        for text in texts:
            ids = [int(piece) for piece in text.split()][:max_length]
            encoded.append(ids)
        width = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(encoded), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for i, ids in enumerate(encoded):
            input_ids[i, : len(ids)] = torch.tensor(ids)
            attention[i, : len(ids)] = 1
        return _Batch(input_ids=input_ids, attention_mask=attention)


class _ConstModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.25))

    def forward(self, input_ids, attention_mask=None, **kwargs):
        batch, time = input_ids.shape
        logits = self.bias + torch.arange(8, dtype=torch.float32).view(1, 1, 8)
        logits = logits.expand(batch, time, 8).clone()
        return type("Out", (), {"logits": logits})()


class LogprobContract(unittest.TestCase):
    def test_prompt_and_padding_are_excluded(self):
        model = _ConstModel()
        tok = _Tok()
        short = get_logps(
            model, tok, ["1 2"], ["3 4"], "cpu", 16, 32, use_chat_template=False, return_lengths=True
        )
        long_prompt = get_logps(
            model, tok, ["5 6 7"], ["3 4"], "cpu", 16, 32, use_chat_template=False, return_lengths=True
        )
        padded = get_logps(
            model, tok, ["1 2", "1 2"], ["3 4 5", "3 4"], "cpu", 16, 32,
            use_chat_template=False, return_lengths=True,
        )
        self.assertTrue(torch.allclose(short[0], long_prompt[0], atol=1e-5))
        self.assertEqual(int(short[1]), 2)
        self.assertEqual(int(padded[1][0]), 3)
        self.assertEqual(int(padded[1][1]), 2)
        self.assertGreater(float(padded[0][0].abs()), float(padded[0][1].abs()))

    def test_reference_gets_no_grad_and_matched_policy_has_zero_delta(self):
        torch.manual_seed(1)
        policy = _ConstModel()
        ref = _ConstModel()
        ref.load_state_dict(policy.state_dict())
        policy.eval()
        ref.eval()
        batch = {"prompt": ["1 2", "1 2"], "chosen": ["3 4", "3 5"], "rejected": ["6 7", "6 7"]}
        loss, parts = compute_dpo_sft_loss(
            batch, _Tok(), policy, ref, "cpu",
            mode="standard_sft", beta=0.1, beta0=0.1, sft_weight=0.2, use_chat_template=False,
        )
        self.assertLess(float(parts["delta"].abs().max()), 1e-5)
        loss.backward()
        self.assertIsNotNone(policy.bias.grad)
        self.assertIsNone(ref.bias.grad)


class AdamMatchesTorch(unittest.TestCase):
    def test_hypothetical_update_matches_adamw_step(self):
        torch.manual_seed(0)
        param = nn.Parameter(torch.tensor([0.5, -0.25, 0.1]))
        opt = torch.optim.AdamW([param], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        grad = torch.tensor([0.2, -0.4, 0.05])
        param.grad = grad.clone()
        adaptive, full, coef, pre = adamw_hypothetical_update(
            [param], [grad], opt, lr=1e-3, clip_norm=0.0
        )
        before = param.detach().clone()
        opt.step()
        actual = (param.detach() - before).reshape(-1)
        self.assertEqual(coef, 1.0)
        self.assertAlmostEqual(pre, float(grad.norm()), places=5)
        self.assertTrue(torch.allclose(full, actual.cpu(), atol=1e-7, rtol=1e-5))
        # Adaptive part is the step without the decoupled weight-decay term.
        wd_only = -1e-3 * 0.01 * before.reshape(-1)
        self.assertTrue(torch.allclose(adaptive, (actual - wd_only).cpu(), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
