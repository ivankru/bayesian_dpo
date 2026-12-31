# -*- coding: utf-8 -*-
"""CPU checks for Dynamic DPO vs Dynamic Normalized DPO. No model download."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest
from multiprocessing import Process, Queue

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.losses.dpo_sft import LOG2, reduce_losses  # noqa: E402
from utils.lsc_dpo_checkpoint import (  # noqa: E402
    confirmed_pair_step,
    replace_lsc_latest,
    save_step_checkpoint,
)
from utils.lsc_dpo_controller import LSCController  # noqa: E402
from utils.lsc_dpo_ipc import (  # noqa: E402
    PairBetaChannel,
    PairIPCError,
    batch_index_hash,
    negotiate_pair_run_id,
)
from utils.lsc_dpo_shadow import ShadowAdamW, compare_adaptive_updates, current_grads  # noqa: E402
from utils.lsc_dpo_shadow import (  # noqa: E402
    TORCH_QUANTILE_MAX,
    _fp64_quantile_stats,
    adaptive_update_from_optimizer,
    shadow_diagnostics,
)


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
        # sigmoid(-z) <= 0.45 when z >= -logit(0.45) ≈ 0.20067
        active = controller.step(torch.full((4,), 3.0))
        self.assertTrue(active["controller_active"])
        self.assertNotAlmostEqual(active["beta_t"], active["beta_prev"])
        stayed = controller.step(torch.zeros(4))
        self.assertTrue(stayed["controller_active"])


class ShadowAdamTests(unittest.TestCase):
    def test_shadow_matches_torch_adamw(self):
        torch.manual_seed(1)
        param = nn.Parameter(torch.randn(6))
        shadow = ShadowAdamW([param], betas=(0.9, 0.999), eps=1e-8)
        ref = torch.optim.AdamW([param], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        scale = 0.4
        for _ in range(5):
            grad = torch.randn_like(param)
            update = shadow.hypothetical_update([grad], scale=scale, lr=1e-3)
            param.grad = grad * scale
            before = param.detach().clone()
            ref.step()
            actual = (param.detach() - before).reshape(-1)
            self.assertTrue(torch.allclose(update, actual, atol=1e-6, rtol=1e-5))
            state = ref.state[param]
            self.assertTrue(torch.allclose(shadow.exp_avg[0], state["exp_avg"], atol=1e-6))
            self.assertTrue(torch.allclose(shadow.exp_avg_sq[0], state["exp_avg_sq"], atol=1e-6))

    def test_diagnostics_do_not_change_trajectory(self):
        torch.manual_seed(2)

        def run(with_diag: bool):
            theta = nn.Parameter(torch.tensor([0.3, -0.2, 0.1]))
            opt = torch.optim.AdamW([theta], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
            shadow = ShadowAdamW([theta], betas=(0.9, 0.999), eps=1e-8)
            for step in range(4):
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
                opt.step()
            return theta.detach().clone()

        left = run(False)
        right = run(True)
        self.assertTrue(torch.equal(left, right))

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


def _ipc_worker(pair_dir, role, seed, run_id, queue, mode):
    channel = PairBetaChannel(
        pair_dir, role=role, seed=seed, run_id=run_id, timeout_sec=1.0, poll_sec=0.01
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
    except Exception as exc:
        queue.put((role, type(exc).__name__, str(exc)))


class IPCTests(unittest.TestCase):
    def _run_pair(self, mode):
        with tempfile.TemporaryDirectory() as pair_dir:
            queue = Queue()
            workers = [
                Process(target=_ipc_worker, args=(pair_dir, role, 43, "runA", queue, mode))
                for role in ("B", "C")
            ]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=5)
            results = []
            while not queue.empty():
                results.append(queue.get())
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

    def test_negotiate_joins_live_partner(self):
        import subprocess

        with tempfile.TemporaryDirectory() as pair_dir:
            repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            stub = os.path.join(pair_dir, "lsc_dpo_steer.py")
            with open(stub, "w", encoding="utf-8") as handle:
                handle.write(
                    "import sys, time\n"
                    f"sys.path.insert(0, {repo!r})\n"
                    "from utils.lsc_dpo_ipc import negotiate_pair_run_id\n"
                    "pair_dir, role, proposed, out_path = sys.argv[1:5]\n"
                    "run_id = negotiate_pair_run_id("
                    "pair_dir, role=role, seed=43, proposed_run_id=proposed)\n"
                    "open(out_path, 'w', encoding='utf-8').write(run_id)\n"
                    "time.sleep(1.0)\n"
                )
            outs = {
                "B": os.path.join(pair_dir, "b.id"),
                "C": os.path.join(pair_dir, "c.id"),
            }
            procs = [
                subprocess.Popen(
                    [sys.executable, stub, pair_dir, role, proposed, outs[role]]
                )
                for role, proposed in (("B", "proposed_B"), ("C", "proposed_C"))
            ]
            for proc in procs:
                self.assertEqual(proc.wait(timeout=5), 0)
            with open(outs["B"], encoding="utf-8") as handle:
                run_b = handle.read()
            with open(outs["C"], encoding="utf-8") as handle:
                run_c = handle.read()
            self.assertEqual(run_b, run_c)
            self.assertIn(run_b, {"proposed_B", "proposed_C"})

    def test_negotiate_replaces_dead_session(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            stale = os.path.join(pair_dir, "run_id.json")
            with open(stale, "w", encoding="utf-8") as handle:
                json.dump(
                    {"run_id": "stale_run", "seed": 43, "pid_b": 1, "pid_c": 1},
                    handle,
                )
            run_id = negotiate_pair_run_id(
                pair_dir,
                role="B",
                seed=43,
                proposed_run_id="fresh_run",
                resume=False,
            )
            self.assertEqual(run_id, "fresh_run")

    def test_negotiate_resume_reuses_stored_id(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            path = os.path.join(pair_dir, "run_id.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(
                    {"run_id": "kept_run", "seed": 43, "pid_b": 1, "pid_c": 1},
                    handle,
                )
            run_id = negotiate_pair_run_id(
                pair_dir,
                role="C",
                seed=43,
                proposed_run_id="ignored",
                resume=True,
            )
            self.assertEqual(run_id, "kept_run")


class TinyResumeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.2, -0.1, 0.05, 0.0]))


def _synthetic_delta(model, batch):
    chosen = batch["c"] @ model.weight
    rejected = batch["r"] @ model.weight
    return chosen - rejected, chosen, rejected


def _run_synthetic(steps, resume_from=None, diagnostics=True):
    torch.manual_seed(7)
    model = TinyResumeModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    controller = LSCController(beta0=0.1, tau_start=0.45)
    shadow = ShadowAdamW(list(model.parameters()), betas=(0.9, 0.999), eps=1e-8)
    start = 0
    if resume_from is not None:
        blob = torch.load(resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["optimizer"])
        controller.load_state_dict(blob["controller"])
        shadow.load_state_dict(blob["shadow"])
        start = int(blob["step"])
        torch.set_rng_state(blob["rng"])
    history = []
    batches = []
    generator = torch.Generator().manual_seed(11)
    for _ in range(steps):
        batches.append(
            {
                "c": torch.randn(5, 4, generator=generator),
                "r": torch.randn(5, 4, generator=generator),
            }
        )
    for step in range(start, steps):
        opt.zero_grad()
        delta, chosen, rejected = _synthetic_delta(model, batches[step])
        info = controller.step(delta)
        beta_t = float(info["beta_t"])
        loss = F.softplus(-beta_t * delta).mean()
        loss.backward()
        if diagnostics:
            shadow_diagnostics(
                params=list(model.parameters()),
                optimizer=opt,
                shadow=shadow,
                grads=current_grads(list(model.parameters())),
                beta0=0.1,
                beta_t=beta_t,
                lr=1e-2,
            )
        opt.step()
        history.append((beta_t, float(loss.detach()), model.weight.detach().clone()))
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "controller": controller.state_dict(),
        "shadow": shadow.state_dict(),
        "step": steps,
        "rng": torch.get_rng_state(),
        "weight": model.weight.detach().clone(),
        "history": history,
    }
    return state


class ResumeTests(unittest.TestCase):
    def test_resume_matches_continuous_training(self):
        continuous = _run_synthetic(6)
        first = _run_synthetic(3)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "state.pt")
            torch.save(first, path)
            resumed = _run_synthetic(6, resume_from=path)
        self.assertTrue(torch.allclose(continuous["weight"], resumed["weight"], atol=0, rtol=0))
        self.assertEqual(
            [row[0] for row in continuous["history"][3:]],
            [row[0] for row in resumed["history"]],
        )

    def test_pair_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            dir_b = os.path.join(tmp, "B")
            dir_c = os.path.join(tmp, "C")
            os.makedirs(dir_b)
            os.makedirs(dir_c)

            def writer(folder, shadow):
                def _write(tmp_dir):
                    with open(os.path.join(tmp_dir, "adapter_model.safetensors"), "wb") as handle:
                        handle.write(b"adapter")
                    with open(os.path.join(tmp_dir, "adapter_config.json"), "w", encoding="utf-8") as handle:
                        handle.write("{}")
                    torch.save({"global_step": 2}, os.path.join(tmp_dir, "trainer_state.pt"))
                    torch.save({"ok": True}, os.path.join(tmp_dir, "optimizer.pt"))
                    if shadow:
                        torch.save({"ok": True}, os.path.join(tmp_dir, "shadow_adam.pt"))

                latest = replace_lsc_latest(folder, _write, require_shadow=shadow)
                save_step_checkpoint(folder, 2, latest, keep_last=2)

            writer(dir_b, True)
            writer(dir_c, False)
            self.assertEqual(confirmed_pair_step(dir_b, dir_c), 2)


if __name__ == "__main__":
    unittest.main()
