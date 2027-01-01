# -*- coding: utf-8 -*-
"""CPU checks for Dynamic DPO vs Dynamic Normalized DPO. No model download."""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from multiprocessing import Process, Queue
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from utils.losses.dpo_sft import LOG2, reduce_losses  # noqa: E402
from utils.dpo_sft_splits import ensure_fixed_splits  # noqa: E402
from utils.lsc_dpo_checkpoint import (  # noqa: E402
    replace_lsc_latest,
    save_step_checkpoint,
    validated_pair_step,
    write_pair_confirmed,
)
from utils.lsc_dpo_controller import LSCController  # noqa: E402
from utils.lsc_dpo_ipc import (  # noqa: E402
    PairBetaChannel,
    PairIPCError,
    RoleLock,
    agree_pair_start,
    batch_index_hash,
    negotiate_pair_attempt,
)
from utils.lsc_dpo_shadow import (  # noqa: E402
    TORCH_QUANTILE_MAX,
    ShadowAdamW,
    _fp64_quantile_stats,
    compare_adaptive_updates,
    current_grads,
    second_moment_report,
    shadow_diagnostics,
)
from collect_results import CollectError, collect  # noqa: E402


TEST_TIMEOUT = 20.0


def _pair_tensors(theta, feat_c, feat_r, ref_c, ref_r):
    chosen = feat_c @ theta
    rejected = feat_r @ theta
    length = torch.full((chosen.shape[0],), 4)
    return chosen, rejected, ref_c, ref_r, length, length


def _loss(theta, feat_c, feat_r, ref_c, ref_r, role, beta, beta0):
    packed = _pair_tensors(theta, feat_c, feat_r, ref_c, ref_r)
    mode = "pure_dpo" if role == "B" else "normalized_sft"
    loss, parts = reduce_losses(
        *packed, mode=mode, beta=beta, beta0=beta0, sft_weight=0.0
    )
    return loss, parts


def _write_adapter(directory: str, tensor: torch.Tensor) -> None:
    path = os.path.join(directory, "adapter_model.safetensors")
    try:
        from safetensors.torch import save_file

        save_file({"weight": tensor.detach().cpu()}, path)
    except Exception:
        torch.save({"weight": tensor.detach().cpu()}, path)
    with open(os.path.join(directory, "adapter_config.json"), "w", encoding="utf-8") as handle:
        handle.write("{}")


class LossAndControllerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.beta0 = 0.1
        self.theta = nn.Parameter(torch.randn(5))
        self.feat_c = torch.randn(8, 5)
        self.feat_r = torch.randn(8, 5)
        self.ref_c = torch.randn(8)
        self.ref_r = torch.randn(8)

    def test_same_grad_at_beta0(self):
        loss_b, _ = _loss(
            self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r, "B", self.beta0, self.beta0
        )
        loss_c, _ = _loss(
            self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r, "C", self.beta0, self.beta0
        )
        grad_b = torch.autograd.grad(loss_b, self.theta, retain_graph=True)[0]
        grad_c = torch.autograd.grad(loss_c, self.theta)[0]
        self.assertTrue(torch.allclose(grad_b, grad_c, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(loss_c, loss_b - LOG2, atol=1e-6))

    def test_normalized_grad_scale(self):
        beta_t = 0.27
        loss_b, _ = _loss(
            self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r, "B", beta_t, self.beta0
        )
        loss_c, _ = _loss(
            self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r, "C", beta_t, self.beta0
        )
        grad_b = torch.autograd.grad(loss_b, self.theta, retain_graph=True)[0]
        grad_c = torch.autograd.grad(loss_c, self.theta)[0]
        scale = self.beta0 / beta_t
        self.assertTrue(torch.allclose(grad_c, scale * grad_b, atol=1e-6, rtol=1e-5))

    def test_beta_has_no_gradient(self):
        beta = torch.tensor(0.2, requires_grad=True)
        packed = _pair_tensors(self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r)
        delta = (packed[0] - packed[1]) - (packed[2] - packed[3])
        controller = LSCController(beta0=0.1)
        info = controller.step(delta)
        loss = F.softplus(-float(info["beta_t"]) * delta).mean()
        loss.backward()
        self.assertIsNone(beta.grad)
        self.assertFalse(delta.requires_grad and info["beta_t"] is delta)

    def test_controller_activation_and_stays_on(self):
        controller = LSCController(beta0=0.1, z_target=0.4, gain=0.1, tau_start=0.45)
        inactive = controller.step(torch.zeros(4))
        self.assertFalse(inactive["controller_active"])
        self.assertAlmostEqual(inactive["beta_t"], 0.1)
        active = controller.step(torch.full((4,), 3.0))
        self.assertTrue(active["controller_active"])
        self.assertNotAlmostEqual(active["beta_t"], active["beta_prev"])
        stayed = controller.step(torch.zeros(4))
        self.assertTrue(stayed["controller_active"])

    def test_forced_activation_zero_delta(self):
        controller = LSCController(beta0=0.1, z_target=0.4, gain=0.1, tau_start=0.5)
        info = controller.step(torch.zeros(4))
        self.assertTrue(info["controller_active"])
        self.assertAlmostEqual(info["beta_t"], 0.1 * math.exp(0.04), places=12)


class ShadowAdamTests(unittest.TestCase):
    def test_shadow_matches_torch_adamw(self):
        torch.manual_seed(1)
        param = nn.Parameter(torch.randn(6))
        shadow = ShadowAdamW([param], betas=(0.9, 0.999), eps=1e-8)
        ref = torch.optim.AdamW([param], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        scale = 0.4
        for _ in range(5):
            grad = torch.randn_like(param)
            update = torch.cat([piece.reshape(-1) for piece in shadow.hypothetical_update([grad], scale=scale, lr=1e-3)])
            param.grad = grad * scale
            before = param.detach().clone()
            ref.step()
            actual = (param.detach() - before).reshape(-1)
            self.assertTrue(torch.allclose(update, actual, atol=1e-6, rtol=1e-5))
            state = ref.state[param]
            self.assertTrue(torch.allclose(shadow.exp_avg[0], state["exp_avg"], atol=1e-6))
            self.assertTrue(torch.allclose(shadow.exp_avg_sq[0], state["exp_avg_sq"], atol=1e-6))

    def test_shadow_skips_none_grad_like_adamw(self):
        torch.manual_seed(3)
        left = nn.Parameter(torch.randn(4))
        right = nn.Parameter(torch.randn(4))
        shadow = ShadowAdamW([left, right], betas=(0.9, 0.999), eps=1e-8)
        ref = torch.optim.AdamW([left, right], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        sequence = [
            (torch.randn_like(left), torch.randn_like(right)),
            (torch.randn_like(left), None),
            (None, torch.randn_like(right)),
            (torch.randn_like(left), torch.randn_like(right)),
        ]
        for grad_l, grad_r in sequence:
            shadow.hypothetical_update([grad_l, grad_r], scale=1.0, lr=1e-3)
            left.grad = None if grad_l is None else grad_l.clone()
            right.grad = None if grad_r is None else grad_r.clone()
            ref.step()
        self.assertEqual(shadow.steps[0], int(ref.state[left]["step"]))
        self.assertEqual(shadow.steps[1], int(ref.state[right]["step"]))
        self.assertTrue(torch.allclose(shadow.exp_avg[0], ref.state[left]["exp_avg"], atol=1e-6))
        self.assertTrue(torch.allclose(shadow.exp_avg[1], ref.state[right]["exp_avg"], atol=1e-6))
        self.assertTrue(torch.allclose(shadow.exp_avg_sq[0], ref.state[left]["exp_avg_sq"], atol=1e-6))
        self.assertTrue(torch.allclose(shadow.exp_avg_sq[1], ref.state[right]["exp_avg_sq"], atol=1e-6))

    def test_none_grad_adaptive_update_is_zero_after_moments(self):
        torch.manual_seed(4)
        left = nn.Parameter(torch.randn(4))
        right = nn.Parameter(torch.randn(4))
        opt = torch.optim.AdamW([left, right], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        shadow = ShadowAdamW([left, right], betas=(0.9, 0.999), eps=1e-8)
        first = [torch.randn_like(left), torch.randn_like(right)]
        shadow.update_moments(first, scale=1.0)
        left.grad = first[0].clone()
        right.grad = first[1].clone()
        opt.step()
        moments_before = [tensor.detach().clone() for tensor in shadow.exp_avg]
        steps_before = list(shadow.steps)
        grads = [torch.randn_like(left), None]
        shadow.update_moments(grads, scale=1.0)
        updates = shadow.adaptive_updates(lr=1e-3, grads=grads)
        self.assertTrue(torch.equal(updates[1], torch.zeros_like(right, dtype=torch.float32)))
        self.assertEqual(shadow.steps, [steps_before[0] + 1, steps_before[1]])
        self.assertTrue(torch.equal(shadow.exp_avg[1], moments_before[1]))
        report = shadow_diagnostics(
            params=[left, right],
            optimizer=opt,
            shadow=shadow,
            grads=grads,
            beta0=0.1,
            beta_t=0.1,
            lr=1e-3,
            update_shadow=False,
        )
        self.assertTrue(math.isfinite(report["adaptive_update_norm_N"]))
        hypo = shadow.hypothetical_update(grads, scale=1.0, lr=1e-3)
        self.assertTrue(torch.equal(hypo[1], torch.zeros_like(right, dtype=torch.float32)))
        self.assertEqual(shadow.steps[1], steps_before[1])

    def test_second_moment_formula(self):
        eps = 1e-8
        beta2 = 0.999
        for step in (1, 150, 500):
            value = (2.0 * eps) ** 2 * (1.0 - beta2 ** step)
            tensor = torch.full((8,), float(value))
            stats = second_moment_report([tensor], step=step, beta2=beta2, eps=eps)
            self.assertAlmostEqual(stats["mean"], 2.0, places=5)
            self.assertAlmostEqual(stats["p10"], 2.0, places=5)
            self.assertAlmostEqual(stats["p50"], 2.0, places=5)
            self.assertAlmostEqual(stats["p90"], 2.0, places=5)
            self.assertEqual(stats["frac_le_eps"], 0.0)

    def test_diagnostics_do_not_change_trajectory_or_rng(self):
        def run(with_diag: bool):
            torch.manual_seed(2)
            theta = nn.Parameter(torch.tensor([0.3, -0.2, 0.1]))
            opt = torch.optim.AdamW([theta], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            shadow = ShadowAdamW([theta], betas=(0.9, 0.999), eps=1e-8)
            for _ in range(4):
                opt.zero_grad()
                loss = (theta ** 2).sum() + 0.1 * theta.sum()
                loss.backward()
                if with_diag:
                    shadow_diagnostics(
                        params=[theta],
                        optimizer=opt,
                        shadow=shadow,
                        grads=current_grads([theta]),
                        beta0=0.1,
                        beta_t=0.2,
                        lr=1e-2,
                    )
                else:
                    shadow.update_moments(current_grads([theta]), scale=0.5)
                opt.step()
            noise = torch.rand(3)
            return theta.detach().clone(), torch.get_rng_state().clone(), noise

        left_w, left_rng, left_noise = run(False)
        right_w, right_rng, right_noise = run(True)
        self.assertTrue(torch.equal(left_w, right_w))
        self.assertTrue(torch.equal(left_rng, right_rng))
        self.assertTrue(torch.equal(left_noise, right_noise))

    def test_zero_lr_marks_comparison_invalid(self):
        update = [torch.zeros(3)]
        report = compare_adaptive_updates(update, update, lr=0.0)
        self.assertEqual(report["comparison_valid"], 0)

    def test_quantile_stats_accept_lora_sized_vector(self):
        n = TORCH_QUANTILE_MAX + 17
        values = torch.linspace(0.0, 1.0, n, dtype=torch.float32)
        stats = _fp64_quantile_stats(values)
        self.assertTrue(math.isfinite(stats["p10"]))
        self.assertTrue(math.isfinite(stats["p50"]))
        self.assertTrue(math.isfinite(stats["p90"]))
        self.assertLess(stats["p10"], stats["p50"])
        self.assertLess(stats["p50"], stats["p90"])
        self.assertAlmostEqual(stats["mean"], 0.5, places=5)


def _ipc_worker(pair_dir, role, seed, experiment_id, attempt_id, queue, mode):
    channel = PairBetaChannel(
        pair_dir,
        role=role,
        seed=seed,
        experiment_id=experiment_id,
        attempt_id=attempt_id,
        timeout_sec=1.0,
        poll_sec=0.01,
    )
    digest = batch_index_hash([3, 1, 2])
    try:
        if mode == "ok":
            if role == "B":
                channel.publish_beta(
                    1,
                    {
                        "beta_prev": 0.1,
                        "beta_t": 0.11,
                        "controller_active": True,
                        "controller_signal": 0.4,
                        "scaled_margin": 0.5,
                        "reference_adjusted_margin": 5.0,
                        "batch_hash": digest,
                    },
                )
                channel.wait_ack(1, digest)
                queue.put(("B", 0.11))
            else:
                payload = channel.wait_beta(1, digest)
                channel.publish_ack(1, digest)
                queue.put(("C", float(payload["beta_t"])))
        elif mode == "timeout":
            if role == "C":
                channel.wait_beta(1, digest)
        elif mode == "desync":
            if role == "B":
                channel.publish_beta(
                    1,
                    {
                        "beta_prev": 0.1,
                        "beta_t": 0.11,
                        "controller_active": False,
                        "controller_signal": 0.5,
                        "scaled_margin": 0.0,
                        "reference_adjusted_margin": 0.0,
                        "batch_hash": "deadbeef",
                    },
                )
            else:
                channel.wait_beta(1, digest)
        elif mode == "partner_error":
            if role == "B":
                channel.publish_error("boom", step=1)
            else:
                channel.wait_beta(1, digest)
        elif mode == "foreign":
            if role == "B":
                path = os.path.join(channel.ipc_dir, "beta_step_000001.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "kind": "beta",
                            "role": "B",
                            "seed": seed,
                            "experiment_id": experiment_id,
                            "attempt_id": "other_attempt",
                            "global_step": 1,
                            "batch_hash": digest,
                            "beta_t": 0.2,
                        },
                        handle,
                    )
                time.sleep(1.2)
            else:
                channel.wait_beta(1, digest)
    except Exception as exc:
        queue.put((role, type(exc).__name__, str(exc)))


class IPCTests(unittest.TestCase):
    def _run_pair(self, mode, attempt_id="attemptA"):
        with tempfile.TemporaryDirectory() as pair_dir:
            queue = Queue()
            workers = [
                Process(
                    target=_ipc_worker,
                    args=(pair_dir, role, 43, "expA", attempt_id, queue, mode),
                )
                for role in ("B", "C")
            ]
            for worker in workers:
                worker.start()
            started = time.monotonic()
            for worker in workers:
                worker.join(timeout=TEST_TIMEOUT)
                self.assertFalse(worker.is_alive(), "IPC worker exceeded timeout")
            self.assertLess(time.monotonic() - started, TEST_TIMEOUT)
            results = []
            while not queue.empty():
                results.append(queue.get())
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
            return results

    def test_beta_transfer(self):
        results = self._run_pair("ok")
        values = {item[0]: item[1] for item in results if len(item) == 2}
        self.assertEqual(values.get("B"), 0.11)
        self.assertEqual(values.get("C"), 0.11)

    def test_timeout_and_desync(self):
        timeout = self._run_pair("timeout")
        self.assertTrue(any(item[1] == "PairIPCError" and "timeout" in item[2] for item in timeout if len(item) == 3))
        desync = self._run_pair("desync")
        self.assertTrue(any(item[1] == "PairIPCError" and "hash" in item[2] for item in desync if len(item) == 3))
        failed = self._run_pair("partner_error")
        self.assertTrue(any(item[1] == "PairIPCError" and "partner" in item[2] for item in failed if len(item) == 3))

    def test_foreign_attempt_does_not_bypass_timeout_or_accept(self):
        results = self._run_pair("foreign")
        self.assertTrue(
            any(item[1] == "PairIPCError" for item in results if len(item) == 3),
            results,
        )

    def test_residual_previous_attempt_is_ignored(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            old = PairBetaChannel(
                pair_dir, role="B", seed=43, experiment_id="expA", attempt_id="old", timeout_sec=1.0
            )
            digest = batch_index_hash([1, 2, 3])
            old.publish_beta(
                1,
                {
                    "beta_prev": 0.1,
                    "beta_t": 0.99,
                    "controller_active": True,
                    "controller_signal": 0.1,
                    "scaled_margin": 1.0,
                    "reference_adjusted_margin": 10.0,
                    "batch_hash": digest,
                },
            )
            old.publish_error("old crash", step=1)
            channel = PairBetaChannel(
                pair_dir,
                role="C",
                seed=43,
                experiment_id="expA",
                attempt_id="new",
                timeout_sec=0.3,
                poll_sec=0.01,
            )
            with self.assertRaises(PairIPCError) as ctx:
                channel.wait_beta(1, digest)
            self.assertIn("timeout", str(ctx.exception))

    def test_negotiate_requires_shared_attempt(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            lock_b = RoleLock(pair_dir, "B")
            lock_b.acquire()
            queue = Queue()
            worker_b = Process(target=_negotiate_join, args=(pair_dir, "B", "same", queue))
            worker_b.start()
            time.sleep(0.1)
            worker_c = Process(target=_negotiate_join, args=(pair_dir, "C", "other", queue))
            worker_c.start()
            worker_b.join(timeout=5)
            worker_c.join(timeout=5)
            lock_b.release()
            results = []
            while not queue.empty():
                results.append(queue.get())
            self.assertTrue(any(item[1] == "PairIPCError" for item in results if len(item) == 3), results)

    def test_role_lock_blocks_second_launch(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            first = RoleLock(pair_dir, "B")
            first.acquire()
            second = RoleLock(pair_dir, "B")
            with self.assertRaises(PairIPCError):
                second.acquire()
            first.release()

    def test_mixed_success_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as root:
            dir_b = os.path.join(root, "B")
            dir_c = os.path.join(root, "C")
            os.makedirs(dir_b)
            os.makedirs(dir_c)
            with open(os.path.join(dir_b, "train.log"), "w", encoding="utf-8") as handle:
                handle.write("Run status: SUCCESS\n")
            pair_dir = os.path.join(root, "pair")
            start_dir = os.path.join(pair_dir, "attempts", "a1")
            os.makedirs(start_dir, exist_ok=True)
            with open(os.path.join(start_dir, "start_C.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "kind": "start",
                        "role": "C",
                        "seed": 43,
                        "experiment_id": "expA",
                        "attempt_id": "a1",
                        "status_b": "success",
                        "status_c": "missing",
                        "resume": False,
                    },
                    handle,
                )
            with self.assertRaises(PairIPCError):
                agree_pair_start(
                    pair_dir=pair_dir,
                    role="B",
                    seed=43,
                    experiment_id="expA",
                    attempt_id="a1",
                    output_b=dir_b,
                    output_c=dir_c,
                    resume=False,
                    timeout_sec=1,
                )


class SplitAndCheckpointTests(unittest.TestCase):
    def test_split_init_is_locked_and_keeps_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixed_split.json")
            first = ensure_fixed_splits(path, n_train=80, n_val=16, batch_size=2, val_subset=8, kl_prompts=4)
            second = ensure_fixed_splits(path, n_train=80, n_val=16, batch_size=2, val_subset=8, kl_prompts=4)
            self.assertEqual(first["val_subset"], second["val_subset"])
            self.assertTrue(os.path.isfile(path))

    def test_pair_checkpoint_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_b = os.path.join(tmp, "B")
            dir_c = os.path.join(tmp, "C")
            os.makedirs(dir_b)
            os.makedirs(dir_c)

            def writer(folder, role, shadow):
                def _write(tmp_dir):
                    _write_adapter(tmp_dir, torch.tensor([1.0, 2.0]))
                    torch.save(
                        {
                            "global_step": 2,
                            "role": role,
                            "seed": 43,
                            "experiment_id": "expA",
                            "run_id": "expA",
                            "train_order_sha256": "abc",
                            "scheduler": {"last_epoch": 2},
                            "torch_rng": torch.get_rng_state(),
                            "py_rng": (3, tuple(range(625)), None),
                            "np_rng": ("MT19937", None, 0, 0, 0.0),
                            "controller": {
                                "beta0": 0.1,
                                "beta_prev": 0.1,
                                "z_target": 0.4,
                                "gain": 0.1,
                                "tau_start": 0.45,
                                "active": False,
                            },
                        },
                        os.path.join(tmp_dir, "trainer_state.pt"),
                    )
                    torch.save({"state": {0: {"step": 2}}, "param_groups": [{}]}, os.path.join(tmp_dir, "optimizer.pt"))
                    if shadow:
                        torch.save(
                            {"exp_avg": [torch.zeros(2)], "exp_avg_sq": [torch.zeros(2)], "steps": [2], "step": 2, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
                            os.path.join(tmp_dir, "shadow_adam.pt"),
                        )

                latest = replace_lsc_latest(folder, _write, require_shadow=shadow)
                step_dir = save_step_checkpoint(folder, 2, latest, keep_last=2)
                latest_opt = os.stat(os.path.join(latest, "optimizer.pt"))
                step_opt = os.stat(os.path.join(step_dir, "optimizer.pt"))
                self.assertEqual(latest_opt.st_ino, step_opt.st_ino)

            writer(dir_b, "B", True)
            writer(dir_c, "C", False)
            self.assertEqual(
                validated_pair_step(dir_b, dir_c, seed=43, experiment_id="expA", train_order_sha256="abc"),
                2,
            )
            write_pair_confirmed(tmp, 2, "expA", 43, attempt_id="a1")
            os.remove(os.path.join(dir_c, "ckpt", "step_000002", "optimizer.pt"))
            with self.assertRaises(RuntimeError):
                validated_pair_step(dir_b, dir_c, seed=43, experiment_id="expA")


class CollectResultsTests(unittest.TestCase):
    def test_success_without_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as root_a, tempfile.TemporaryDirectory() as root_bc:
            for seed in (43, 44, 45, 46):
                for role, root, name in (
                    ("A", root_a, f"hsteer_4b_batch24_lr1e6_pure_dpo_beta0_1_seed_{seed}"),
                    ("B", root_bc, f"hsteer_4b_batch24_lr1e6_dynamic_dpo_seed_{seed}"),
                    ("C", root_bc, f"hsteer_4b_batch24_lr1e6_dynamic_normalized_dpo_seed_{seed}"),
                ):
                    path = os.path.join(root, name)
                    os.makedirs(path)
                    with open(os.path.join(path, "train.log"), "w", encoding="utf-8") as handle:
                        handle.write("Run status: SUCCESS\n")
                    with open(os.path.join(path, "val_metrics.csv"), "w", encoding="utf-8", newline="") as handle:
                        writer = csv.DictWriter(
                            handle,
                            fieldnames=["global_step", "split", "n_pairs", "pair_nll_beta1_exact"],
                        )
                        writer.writeheader()
                        writer.writerow(
                            {
                                "global_step": 500,
                                "split": "full",
                                "n_pairs": 24,
                                "pair_nll_beta1_exact": 0.5,
                            }
                        )
            args = SimpleNamespace(
                root_a=root_a, root_bc=root_bc, step=500, max_steps=500, monitor=False
            )
            with self.assertRaises(CollectError):
                collect(args)


class TinyPolicy(nn.Module):
    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        self.weight = nn.Parameter(torch.randn(4, generator=generator))

    def save_pretrained(self, directory):
        os.makedirs(directory, exist_ok=True)
        _write_adapter(directory, self.weight.detach().cpu())


class TinyDataset:
    def __init__(self, n, seed):
        generator = torch.Generator().manual_seed(int(seed))
        self.prompt = [f"p{i}" for i in range(n)]
        self.chosen = [torch.randn(4, generator=generator) for _ in range(n)]
        self.rejected = [torch.randn(4, generator=generator) for _ in range(n)]

    def __len__(self):
        return len(self.prompt)

    def __getitem__(self, indices):
        if isinstance(indices, (list, tuple)):
            return {
                "prompt": [self.prompt[i] for i in indices],
                "chosen": [self.chosen[i] for i in indices],
                "rejected": [self.rejected[i] for i in indices],
            }
        return {
            "prompt": self.prompt[indices],
            "chosen": self.chosen[indices],
            "rejected": self.rejected[indices],
        }


def _install_tiny_mocks(resume_from=None):
    train_ds = TinyDataset(80, 1)
    val_ds = TinyDataset(16, 2)

    def build_dpo_datasets():
        return train_ds, val_ds

    def load_models_and_tokenizer(model_name, use_lora=True, lora_r=16, lora_alpha=32, resume_from=None, tokenizer_from=None):
        policy = TinyPolicy(11)
        ref = TinyPolicy(11)
        if resume_from:
            adapter_path = os.path.join(resume_from, "adapter_model.safetensors")
            try:
                from safetensors.torch import load_file

                policy.weight.data.copy_(load_file(adapter_path)["weight"])
            except Exception:
                blob = torch.load(adapter_path, map_location="cpu", weights_only=False)
                policy.weight.data.copy_(blob["weight"])
        tokenizer = SimpleNamespace(save_pretrained=lambda path: open(os.path.join(path, "tokenizer.json"), "w").write("{}"))
        return tokenizer, policy, ref, "cpu"

    def forward_pair_logps(batch, tokenizer, policy, ref, device, use_chat_template, precision="fp32"):
        chosen_feat = torch.stack(list(batch["chosen"]))
        rejected_feat = torch.stack(list(batch["rejected"]))
        chosen = chosen_feat @ policy.weight
        rejected = rejected_feat @ policy.weight
        ref_c = chosen_feat @ ref.weight
        ref_r = rejected_feat @ ref.weight
        length = torch.full((chosen.shape[0],), 4.0)
        return chosen, rejected, ref_c.detach(), ref_r.detach(), length, length

    mock.patch("utils.datasets.build_dpo_datasets", build_dpo_datasets).start()
    mock.patch("utils.models.load_models_and_tokenizer", load_models_and_tokenizer).start()
    mock.patch("utils.losses.dpo_sft.forward_pair_logps", forward_pair_logps).start()
    mock.patch("utils.training_lsc_dpo.forward_pair_logps", forward_pair_logps).start()


def _train_worker(payload):
    _install_tiny_mocks()
    from lsc_dpo_steer import parse_args
    from utils.training_lsc_dpo import train_lsc_dpo

    args = parse_args(payload["argv"])
    try:
        train_lsc_dpo(args)
        payload["queue"].put((args.role, "ok"))
    except Exception as exc:
        payload["queue"].put((args.role, type(exc).__name__, str(exc)))


def _argv(role, root, split, attempt, resume=False, tau=0.45, steps=4):
    mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
    output = os.path.join(root, f"hsteer_4b_batch2_lr1e6_{mode}_seed_43")
    argv = [
        "--role", role,
        "--seed", "43",
        "--run-id", "exp_test",
        "--experiment-id", "exp_test",
        "--attempt-id", attempt,
        "--pair-dir", os.path.join(root, "pair_seed_43"),
        "--output-dir", output,
        "--output-root", root,
        "--fixed-split", split,
        "--beta0", "0.1",
        "--z-target", "0.4",
        "--gain", "0.1",
        "--tau-start", str(tau),
        "--lr", "1e-6",
        "--batch-size", "2",
        "--max-steps", str(steps),
        "--base-model", "4b",
        "--save-every", "1",
        "--save-adapter-steps", "4",
        "--val-every", "4",
        "--val-subset-size", "8",
        "--kl-prompts", "4",
        "--skip-kl",
        "--max-val-pairs", "8",
        "--allow-cpu",
        "--ipc-timeout-sec", "15",
        "--diag-every", "1",
        "--dataset", "helpsteer3",
    ]
    if resume:
        argv.append("--resume")
    return argv


class IntegrationTests(unittest.TestCase):
    def _run_pair(self, root, split, attempt, resume=False, tau=0.45, steps=4, fail_after=None):
        queue = Queue()
        env_fail = fail_after
        workers = []
        for role in ("B", "C"):
            proc = Process(
                target=_integration_entry,
                args=(
                    {
                        "argv": _argv(role, root, split, attempt, resume=resume, tau=tau, steps=steps),
                        "queue": queue,
                        "fail_after": env_fail,
                    },
                ),
            )
            workers.append(proc)
            proc.start()
        started = time.monotonic()
        results = []
        for proc in workers:
            proc.join(timeout=60)
            self.assertFalse(proc.is_alive(), "integration worker exceeded timeout")
        self.assertLess(time.monotonic() - started, 60)
        while not queue.empty():
            results.append(queue.get())
        return results

    def test_cpu_pair_start_resume_and_forced_activation(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            continuous = os.path.join(tmp, "continuous")
            os.makedirs(continuous)
            results = self._run_pair(continuous, split, "attempt_cont", tau=0.45, steps=4)
            self.assertEqual(sorted(item[1] for item in results), ["ok", "ok"], results)
            self.assertTrue(os.path.isfile(split))

            crashed = os.path.join(tmp, "crashed")
            os.makedirs(crashed)
            crash_results = self._run_pair(
                crashed, split, "attempt_crash", tau=0.45, steps=4, fail_after=2
            )
            self.assertTrue(any(item[1] != "ok" for item in crash_results), crash_results)
            resume_results = self._run_pair(
                crashed, split, "attempt_resume", resume=True, tau=0.45, steps=4
            )
            self.assertEqual(sorted(item[1] for item in resume_results), ["ok", "ok"], resume_results)

            def load_weight(root, role):
                mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
                path = os.path.join(
                    root,
                    f"hsteer_4b_batch2_lr1e6_{mode}_seed_43",
                    "latest",
                    "adapter_model.safetensors",
                )
                try:
                    from safetensors.torch import load_file

                    return load_file(path)["weight"]
                except Exception:
                    return torch.load(path, map_location="cpu", weights_only=False)["weight"]

            for role in ("B", "C"):
                self.assertTrue(
                    torch.allclose(load_weight(continuous, role), load_weight(crashed, role), atol=0, rtol=0)
                )
                mode = "dynamic_dpo" if role == "B" else "dynamic_normalized_dpo"
                left = os.path.join(continuous, f"hsteer_4b_batch2_lr1e6_{mode}_seed_43", "train_steps.csv")
                right = os.path.join(crashed, f"hsteer_4b_batch2_lr1e6_{mode}_seed_43", "train_steps.csv")
                with open(left, encoding="utf-8", newline="") as handle:
                    rows_l = list(csv.DictReader(handle))
                with open(right, encoding="utf-8", newline="") as handle:
                    rows_r = list(csv.DictReader(handle))
                self.assertEqual([row["global_step"] for row in rows_l], ["1", "2", "3", "4"])
                self.assertEqual([row["beta_t"] for row in rows_l], [row["beta_t"] for row in rows_r])
                self.assertEqual([row["batch_hash"] for row in rows_l], [row["batch_hash"] for row in rows_r])

            active = os.path.join(tmp, "active")
            os.makedirs(active)
            active_results = self._run_pair(active, split, "attempt_active", tau=0.5, steps=3)
            self.assertEqual(sorted(item[1] for item in active_results), ["ok", "ok"], active_results)
            path_b = os.path.join(active, "hsteer_4b_batch2_lr1e6_dynamic_dpo_seed_43", "train_steps.csv")
            path_c = os.path.join(active, "hsteer_4b_batch2_lr1e6_dynamic_normalized_dpo_seed_43", "train_steps.csv")
            with open(path_b, encoding="utf-8", newline="") as handle:
                rows_b = list(csv.DictReader(handle))
            with open(path_c, encoding="utf-8", newline="") as handle:
                rows_c = list(csv.DictReader(handle))
            self.assertAlmostEqual(float(rows_b[0]["beta_t"]), 0.1 * math.exp(0.04), places=6)
            self.assertEqual(rows_b[0]["beta_t"], rows_c[0]["beta_t"])


class LauncherAttemptIdTest(unittest.TestCase):
    def _launcher(self):
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "universal_batch_lsc_dpo_8gpu.sh")
        )

    def _share_id(self, extra_env):
        env = os.environ.copy()
        env.update(
            {
                "SHARE_RUN_ID_TEST": "1",
                "SMOKE": "1",
                "OMPI_COMM_WORLD_SIZE": "4",
                "DRY_RUN": "0",
            }
        )
        env.pop("ATTEMPT_ID", None)
        env.pop("SLURM_JOB_ID", None)
        env.pop("PBS_JOBID", None)
        env.pop("PMIX_NAMESPACE", None)
        env.pop("PMI_JOBID", None)
        env.pop("OMPI_MCA_ess_base_jobid", None)
        env.pop("OMPI_MCA_orte_hnp_uri", None)
        env.update(extra_env)
        ids = []
        sources = []
        for rank in ("0", "1"):
            env["OMPI_COMM_WORLD_RANK"] = rank
            out = subprocess.check_output(["bash", self._launcher()], env=env, text=True)
            attempt = None
            source = None
            for line in out.splitlines():
                if line.startswith("attempt_id="):
                    attempt = line.split("=", 1)[1]
                if line.startswith("attempt_id_source="):
                    source = line.split("=", 1)[1]
            self.assertIsNotNone(attempt, out)
            ids.append(attempt)
            sources.append(source)
        return ids, sources

    def test_mpi_ranks_share_hostname_uuid(self):
        host = "lm-mpi-job-a0c3c471-4c11-44f5-b88e-180e12d2dde2-mpimaster-0"
        ids, sources = self._share_id({"LSC_JOB_HOSTNAME": host})
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(sources, ["hostname", "hostname"])
        self.assertEqual(ids[0], "lsc_smoke_lmmijob_a0c3c471-4c11-44f5-b88e-180e12d2dde2")

    def test_mpi_ranks_share_pmix_namespace(self):
        ids, sources = self._share_id({"PMIX_NAMESPACE": "lsc-test-ns"})
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(sources, ["pmix", "pmix"])
        self.assertEqual(ids[0], "lsc_smoke_pmix_lsc-test-ns")

    def test_mpi_without_shared_id_fails(self):
        env = os.environ.copy()
        env.update(
            {
                "SHARE_RUN_ID_TEST": "1",
                "SMOKE": "1",
                "OMPI_COMM_WORLD_SIZE": "4",
                "OMPI_COMM_WORLD_RANK": "0",
                "LSC_JOB_HOSTNAME": "kruzhilov-free-0",
            }
        )
        for key in (
            "ATTEMPT_ID",
            "SLURM_JOB_ID",
            "PBS_JOBID",
            "PMIX_NAMESPACE",
            "PMI_JOBID",
            "OMPI_MCA_ess_base_jobid",
            "OMPI_MCA_orte_hnp_uri",
        ):
            env.pop(key, None)
        proc = subprocess.run(["bash", self._launcher()], env=env, text=True, capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("shared ATTEMPT_ID", proc.stderr + proc.stdout)


def _negotiate_join(pair_dir, role, attempt, queue):
    try:
        negotiate_pair_attempt(
            pair_dir,
            role=role,
            seed=43,
            experiment_id="expA",
            attempt_id=attempt,
            timeout_sec=1.0,
            poll_sec=0.01,
        )
        queue.put((role, "ok"))
    except Exception as exc:
        queue.put((role, type(exc).__name__, str(exc)))


def _integration_entry(payload):
    if payload.get("fail_after") is not None:
        os.environ["LSC_FAIL_AFTER_STEP"] = str(payload["fail_after"])
    else:
        os.environ.pop("LSC_FAIL_AFTER_STEP", None)
    _train_worker(payload)


if __name__ == "__main__":
    unittest.main()
