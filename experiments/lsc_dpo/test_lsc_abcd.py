# -*- coding: utf-8 -*-
"""CPU checks for the A/B/C/D dynamic-beta protocol. No model download."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from multiprocessing import Process, Queue
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from collect_abcd import CollectError, collect, inspect_quartet  # noqa: E402
from compare_aa_diag import compare as compare_aa  # noqa: E402
from compare_abcd_diag import compare as compare_abcd  # noqa: E402
from plan_abcd import plan, slice_plan, wave_seeds  # noqa: E402
from utils.losses.dpo_sft import reduce_losses  # noqa: E402
from utils.lsc_abcd_loss import abcd_loss, expected_total_loss  # noqa: E402
from utils.lsc_dpo_checkpoint import validated_group_step  # noqa: E402
from utils.lsc_dpo_group_ipc import (  # noqa: E402
    GroupBetaChannel,
    GroupIPCError,
    negotiate_group_attempt,
)
from utils.lsc_dpo_ipc import PairIPCError, RoleLock, negotiate_pair_attempt  # noqa: E402
from utils.training_lsc_scale import scale_only_loss  # noqa: E402

N_TRAIN = 80
N_VAL = 16
BATCH = 2
SEED = 43
STEPS = 4
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PYTHON = sys.executable


def _write_adapter(directory, weight):
    os.makedirs(directory, exist_ok=True)
    payload = {"weight": weight.detach().cpu()}
    try:
        from safetensors.torch import save_file

        save_file(payload, os.path.join(directory, "adapter_model.safetensors"))
    except Exception:
        torch.save(payload, os.path.join(directory, "adapter_model.safetensors"))
    with open(os.path.join(directory, "adapter_config.json"), "w", encoding="utf-8") as handle:
        json.dump({"r": 16, "lora_alpha": 32}, handle)


class TinyPolicy(nn.Module):
    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        self.weight = nn.Parameter(torch.randn(4, generator=generator))
        self.dropout = nn.Dropout(0.05)

    def encode(self, feat):
        return self.dropout(feat) @ self.weight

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


def _install_tiny_mocks():
    train_ds = TinyDataset(N_TRAIN, 1)
    val_ds = TinyDataset(N_VAL, 2)

    def build_dpo_datasets():
        return train_ds, val_ds

    def load_models_and_tokenizer(
        model_name, use_lora=True, lora_r=16, lora_alpha=32, resume_from=None, tokenizer_from=None
    ):
        policy = TinyPolicy(11)
        ref = TinyPolicy(11)
        ref.dropout.eval()
        if resume_from:
            adapter_path = os.path.join(resume_from, "adapter_model.safetensors")
            try:
                from safetensors.torch import load_file

                policy.weight.data.copy_(load_file(adapter_path)["weight"])
            except Exception:
                blob = torch.load(adapter_path, map_location="cpu", weights_only=False)
                policy.weight.data.copy_(blob["weight"])
        tokenizer = SimpleNamespace(
            save_pretrained=lambda path: open(os.path.join(path, "tokenizer.json"), "w").write("{}")
        )
        return tokenizer, policy, ref, "cpu"

    def forward_pair_logps(batch, tokenizer, policy, ref, device, use_chat_template, precision="fp32"):
        chosen_feat = torch.stack(list(batch["chosen"]))
        rejected_feat = torch.stack(list(batch["rejected"]))
        chosen = policy.encode(chosen_feat)
        rejected = policy.encode(rejected_feat)
        ref_c = (chosen_feat @ ref.weight).detach()
        ref_r = (rejected_feat @ ref.weight).detach()
        length = torch.full((chosen.shape[0],), 4.0)
        return chosen, rejected, ref_c, ref_r, length, length

    mock.patch("utils.datasets.build_dpo_datasets", build_dpo_datasets).start()
    mock.patch("utils.models.load_models_and_tokenizer", load_models_and_tokenizer).start()
    mock.patch("utils.losses.dpo_sft.forward_pair_logps", forward_pair_logps).start()
    mock.patch("utils.training_lsc_abcd.forward_pair_logps", forward_pair_logps).start()


def _argv(role, root, split, attempt, resume=False, schedule="0.1,0.1,0.3,0.3", tau=0.45, steps=STEPS, skip_val=True):
    output = os.path.join(root, f"seed_{SEED}", role)
    argv = [
        "--role", role,
        "--seed", str(SEED),
        "--run-id", "exp_abcd_test",
        "--experiment-id", "exp_abcd_test",
        "--attempt-id", attempt,
        "--group-dir", os.path.join(root, f"seed_{SEED}", "ipc"),
        "--output-dir", output,
        "--output-root", root,
        "--fixed-split", split,
        "--beta0", "0.1",
        "--tau-start", str(tau),
        "--lr", "1e-6",
        "--batch-size", str(BATCH),
        "--max-steps", str(steps),
        "--stop-after-steps", str(steps),
        "--base-model", "4b",
        "--save-every", "1",
        "--save-adapter-steps", str(steps),
        "--val-every", str(steps),
        "--val-subset-size", "8",
        "--kl-prompts", "4",
        "--skip-kl",
        "--max-val-pairs", "8",
        "--allow-cpu",
        "--ipc-timeout-sec", "20",
        "--dataset", "helpsteer3",
        "--diag-level", "heavy",
        "--determinism-mode", "strict",
    ]
    if skip_val:
        argv.append("--skip-validation")
    if schedule:
        argv.extend(["--beta-schedule", schedule])
    if resume:
        argv.append("--resume")
    return argv


def _abcd_worker(payload):
    _install_tiny_mocks()
    from lsc_abcd_steer import parse_args
    from utils.training_lsc_abcd import train_lsc_abcd

    if payload.get("fail_after") is not None:
        os.environ["LSC_FAIL_AFTER_STEP"] = str(payload["fail_after"])
        os.environ["LSC_FAIL_ROLE"] = str(payload.get("fail_role", "D"))
    else:
        os.environ.pop("LSC_FAIL_AFTER_STEP", None)
        os.environ.pop("LSC_FAIL_ROLE", None)
    args = parse_args(payload["argv"])
    try:
        train_lsc_abcd(args)
        payload["queue"].put((args.role, "ok"))
    except Exception as exc:
        payload["queue"].put((args.role, type(exc).__name__, str(exc)))


class MathTests(unittest.TestCase):
    def test_fp64_independent_gradients(self):
        torch.manual_seed(43)
        delta = torch.randn(128, dtype=torch.float64, requires_grad=True)
        beta0 = 0.1
        for beta in (0.01, 0.05, 0.1, 0.3, 0.5):
            c = beta / beta0
            A = F.softplus(-beta0 * delta).mean()
            B = F.softplus(-beta * delta).mean()
            C = (B - math.log(2.0)) / c
            D = c * A
            gA = torch.autograd.grad(A, delta, retain_graph=True)[0]
            gB = torch.autograd.grad(B, delta, retain_graph=True)[0]
            gC = torch.autograd.grad(C, delta, retain_graph=True)[0]
            gD = torch.autograd.grad(D, delta, retain_graph=True)[0]
            torch.testing.assert_close(gD, c * gA, rtol=1e-12, atol=1e-14)
            torch.testing.assert_close(gB, c * gC, rtol=1e-12, atol=1e-14)

    def test_production_helpers(self):
        torch.manual_seed(43)
        chosen = torch.randn(16, dtype=torch.float32, requires_grad=True)
        rejected = torch.randn(16, dtype=torch.float32, requires_grad=True)
        ref_c = torch.randn(16, dtype=torch.float32)
        ref_r = torch.randn(16, dtype=torch.float32)
        length = torch.full((16,), 4.0)
        tensors = (chosen, rejected, ref_c, ref_r, length, length)
        beta0 = 0.1
        for beta in (0.01, 0.05, 0.1, 0.3, 0.5):
            losses = {}
            grads = {}
            for role in ("A", "B", "C", "D"):
                loss, parts, inside, mult = abcd_loss(role, tensors, beta, beta0)
                losses[role] = loss
                grads[role] = torch.autograd.grad(loss, chosen, retain_graph=True)[0]
            c = beta / beta0
            torch.testing.assert_close(grads["D"], c * grads["A"], rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(grads["B"], c * grads["C"], rtol=2e-5, atol=2e-6)
            if abs(beta - beta0) < 1e-15:
                torch.testing.assert_close(grads["A"], grads["B"], rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(grads["A"], grads["C"], rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(grads["A"], grads["D"], rtol=2e-5, atol=2e-6)


class GroupIPCTests(unittest.TestCase):
    def test_stale_ready_without_live_partner(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair_dir = os.path.join(tmp, "pair")
            os.makedirs(pair_dir)
            with open(os.path.join(pair_dir, "attempt.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "experiment_id": "expAD",
                        "attempt_id": "attempt_old",
                        "seed": 43,
                        "roles": {
                            "D": {
                                "ready": True,
                                "owner": "1:dead",
                                "attempt_id": "attempt_old",
                                "pid": 999999,
                            }
                        },
                    },
                    handle,
                )
            with self.assertRaises(PairIPCError):
                negotiate_pair_attempt(
                    pair_dir,
                    role="A",
                    seed=43,
                    experiment_id="expAD",
                    attempt_id="attempt_old",
                    timeout_sec=0.3,
                    poll_sec=0.05,
                    worker_id="A",
                    partner_worker_id="D",
                )

    def test_group_duplicate_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = os.path.join(tmp, "ipc")
            lock = RoleLock(group, "A", worker_id="A")
            lock.acquire()
            try:
                negotiate_group_attempt(
                    group,
                    role="A",
                    seed=43,
                    experiment_id="exp",
                    attempt_id="att1",
                    timeout_sec=0.2,
                    poll_sec=0.05,
                )
                self.fail("expected timeout or duplicate")
            except GroupIPCError:
                pass
            finally:
                lock.release()

    def test_wrong_batch_hash_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = os.path.join(tmp, "ipc")
            channel_b = GroupBetaChannel(
                group, role="B", seed=43, experiment_id="exp", attempt_id="att", timeout_sec=0.4
            )
            channel_a = GroupBetaChannel(
                group, role="A", seed=43, experiment_id="exp", attempt_id="att", timeout_sec=0.4
            )
            channel_b.publish_beta(
                1,
                {
                    "beta_prev": 0.1,
                    "beta_t": 0.1,
                    "controller_active": False,
                    "controller_signal": 0.5,
                    "reference_adjusted_margin": 0.0,
                    "batch_hash": "aaa",
                },
            )
            with self.assertRaises(GroupIPCError):
                channel_a.wait_beta(1, "bbb")
            channel_bad = GroupBetaChannel(
                group, role="C", seed=44, experiment_id="exp", attempt_id="att", timeout_sec=0.3
            )
            with self.assertRaises(GroupIPCError):
                channel_bad.wait_beta(1, "aaa")
            channel_wrong_attempt = GroupBetaChannel(
                group, role="D", seed=43, experiment_id="exp", attempt_id="other", timeout_sec=0.3
            )
            with self.assertRaises(GroupIPCError):
                channel_wrong_attempt.wait_beta(1, "aaa")

    def test_stale_group_ready_without_live_partner(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = os.path.join(tmp, "ipc")
            os.makedirs(group)
            with open(os.path.join(group, "attempt.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "protocol": "lsc_abcd_strict_v1",
                        "experiment_id": "exp",
                        "attempt_id": "attempt_old",
                        "seed": 43,
                        "roles": {
                            "B": {
                                "ready": True,
                                "owner": "1:dead",
                                "attempt_id": "attempt_old",
                                "pid": 999999,
                            }
                        },
                    },
                    handle,
                )
            with self.assertRaises(GroupIPCError):
                negotiate_group_attempt(
                    group,
                    role="A",
                    seed=43,
                    experiment_id="exp",
                    attempt_id="attempt_old",
                    timeout_sec=0.3,
                    poll_sec=0.05,
                )

    def test_duplicate_role_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = os.path.join(tmp, "ipc")
            os.makedirs(group)
            with open(os.path.join(group, "attempt.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "protocol": "lsc_abcd_strict_v1",
                        "experiment_id": "exp",
                        "attempt_id": "att",
                        "seed": 43,
                        "roles": {
                            "A": {
                                "ready": True,
                                "owner": "live:other",
                                "attempt_id": "att",
                                "pid": os.getpid(),
                            }
                        },
                    },
                    handle,
                )
            with self.assertRaises(GroupIPCError):
                negotiate_group_attempt(
                    group,
                    role="A",
                    seed=43,
                    experiment_id="exp",
                    attempt_id="att",
                    timeout_sec=0.3,
                    poll_sec=0.05,
                )

    def test_crash_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = os.path.join(tmp, "ipc")
            channel_b = GroupBetaChannel(
                group, role="B", seed=43, experiment_id="exp", attempt_id="att", timeout_sec=0.4
            )
            channel_a = GroupBetaChannel(
                group, role="A", seed=43, experiment_id="exp", attempt_id="att", timeout_sec=0.4
            )
            channel_b.publish_error("role B crashed")
            with self.assertRaises(GroupIPCError):
                channel_a.wait_beta(1, "aaa")


class IntegrationTests(unittest.TestCase):
    def _run_group(self, root, split, attempt, resume=False, fail_after=None, schedule="0.1,0.1,0.3,0.3", tau=0.45, skip_val=True):
        queue = Queue()
        procs = []
        for role in ("A", "B", "C", "D"):
            proc = Process(
                target=_abcd_worker,
                args=(
                    {
                        "argv": _argv(
                            role, root, split, attempt, resume=resume, schedule=schedule, tau=tau, skip_val=skip_val
                        ),
                        "queue": queue,
                        "fail_after": fail_after,
                        "fail_role": "D",
                    },
                ),
            )
            procs.append(proc)
            proc.start()
        results = []
        for proc in procs:
            proc.join(timeout=90)
            self.assertFalse(proc.is_alive(), "ABCD worker exceeded timeout")
        while not queue.empty():
            results.append(queue.get())
        return results

    def _rows(self, root, role):
        path = os.path.join(root, f"seed_{SEED}", role, "train_steps.csv")
        with open(path, encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_synthetic_four_process_prefix_and_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            root = os.path.join(tmp, "run")
            os.makedirs(root)
            results = self._run_group(root, split, "attempt_synth")
            self.assertEqual(sorted(item[1] for item in results), ["ok"] * 4, results)
            report = compare_abcd(root, seed=SEED, expected_steps=STEPS, mode="synthetic", device="cpu")
            self.assertTrue(report["ok"], report)
            rows = {role: self._rows(root, role) for role in ("A", "B", "C", "D")}
            self.assertEqual(rows["A"][0]["learning_rate"], "0.0")
            self.assertNotEqual(rows["A"][0]["adaptive_update_norm"], "")
            for step in (1, 2):
                hashes = {rows[role][step - 1]["lora_sha256"] for role in rows}
                self.assertEqual(len(hashes), 1)
            self.assertNotEqual(rows["A"][3]["lora_sha256"], rows["D"][3]["lora_sha256"])

    def test_online_controller_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            cont = os.path.join(tmp, "cont")
            os.makedirs(cont)
            results = self._run_group(cont, split, "attempt_online", schedule="", tau=0.5)
            self.assertEqual(sorted(item[1] for item in results), ["ok"] * 4, results)
            report = compare_abcd(cont, seed=SEED, expected_steps=STEPS, mode="online", device="cpu")
            self.assertTrue(report["ok"], report)
            rows_b = self._rows(cont, "B")
            self.assertEqual(int(float(rows_b[0]["controller_active"])), 1)
            self.assertNotAlmostEqual(float(rows_b[0]["beta_t"]), 0.1, places=12)

            stopped = os.path.join(tmp, "stopped")
            os.makedirs(stopped)
            failed = self._run_group(stopped, split, "attempt_fail", fail_after=2, schedule="", tau=0.5)
            self.assertTrue(any(item[1] != "ok" for item in failed), failed)
            resumed = self._run_group(stopped, split, "attempt_resume", resume=True, schedule="", tau=0.5)
            self.assertEqual(sorted(item[1] for item in resumed), ["ok"] * 4, resumed)
            for role in ("A", "B", "C", "D"):
                left = self._rows(cont, role)
                right = self._rows(stopped, role)
                self.assertEqual(len(left), len(right))
                for a, b in zip(left, right):
                    for key in (
                        "batch_hash",
                        "beta_t",
                        "beta_inside",
                        "loss_multiplier",
                        "learning_rate",
                        "standard_dpo_loss",
                        "total_loss",
                        "rng_sha256",
                    ):
                        self.assertEqual(a[key], b[key], f"{role} {key} step {a['global_step']}")
                self._assert_latest_equal(cont, stopped, role)
            left_ctrl = torch.load(
                os.path.join(cont, f"seed_{SEED}", "B", "latest", "trainer_state.pt"),
                map_location="cpu",
                weights_only=False,
            )["controller"]
            right_ctrl = torch.load(
                os.path.join(stopped, f"seed_{SEED}", "B", "latest", "trainer_state.pt"),
                map_location="cpu",
                weights_only=False,
            )["controller"]
            self.assertEqual(left_ctrl, right_ctrl)
            left_shadow = torch.load(
                os.path.join(cont, f"seed_{SEED}", "B", "latest", "shadow_adam.pt"),
                map_location="cpu",
                weights_only=False,
            )
            right_shadow = torch.load(
                os.path.join(stopped, f"seed_{SEED}", "B", "latest", "shadow_adam.pt"),
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(left_shadow.keys(), right_shadow.keys())
            for key in left_shadow:
                left_val = left_shadow[key]
                right_val = right_shadow[key]
                if isinstance(left_val, list):
                    self.assertEqual(len(left_val), len(right_val))
                    for left_item, right_item in zip(left_val, right_val):
                        torch.testing.assert_close(left_item, right_item)
                elif torch.is_tensor(left_val):
                    torch.testing.assert_close(left_val, right_val)
                else:
                    self.assertEqual(left_val, right_val)

    def _assert_latest_equal(self, left_root, right_root, role):
        left_dir = os.path.join(left_root, f"seed_{SEED}", role, "latest")
        right_dir = os.path.join(right_root, f"seed_{SEED}", role, "latest")
        try:
            from safetensors.torch import load_file

            left_w = load_file(os.path.join(left_dir, "adapter_model.safetensors"))["weight"]
            right_w = load_file(os.path.join(right_dir, "adapter_model.safetensors"))["weight"]
        except Exception:
            left_w = torch.load(
                os.path.join(left_dir, "adapter_model.safetensors"),
                map_location="cpu",
                weights_only=False,
            )["weight"]
            right_w = torch.load(
                os.path.join(right_dir, "adapter_model.safetensors"),
                map_location="cpu",
                weights_only=False,
            )["weight"]
        torch.testing.assert_close(left_w, right_w)
        left_opt = torch.load(
            os.path.join(left_dir, "optimizer.pt"), map_location="cpu", weights_only=False
        )
        right_opt = torch.load(
            os.path.join(right_dir, "optimizer.pt"), map_location="cpu", weights_only=False
        )
        self.assertEqual(left_opt["state"].keys(), right_opt["state"].keys())
        for key in left_opt["state"]:
            for name in ("exp_avg", "exp_avg_sq", "step"):
                if name in left_opt["state"][key]:
                    torch.testing.assert_close(
                        torch.as_tensor(left_opt["state"][key][name]),
                        torch.as_tensor(right_opt["state"][key][name]),
                    )
        left_state = torch.load(
            os.path.join(left_dir, "trainer_state.pt"), map_location="cpu", weights_only=False
        )
        right_state = torch.load(
            os.path.join(right_dir, "trainer_state.pt"), map_location="cpu", weights_only=False
        )
        self.assertEqual(left_state["global_step"], right_state["global_step"])
        self.assertEqual(left_state["scheduler"], right_state["scheduler"])
        self.assertTrue(torch.equal(left_state["torch_rng"], right_state["torch_rng"]))

    def test_incomplete_checkpoint_is_not_a_group_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            root = os.path.join(tmp, "run")
            os.makedirs(root)
            failed = self._run_group(root, split, "attempt_partial", fail_after=2, schedule="", tau=0.5)
            self.assertTrue(any(item[1] != "ok" for item in failed), failed)
            dirs = {role: os.path.join(root, f"seed_{SEED}", role) for role in ("A", "B", "C", "D")}
            confirmed = validated_group_step(dirs, seed=SEED, experiment_id="exp_abcd_test")
            self.assertGreaterEqual(confirmed, 1)
            victim = os.path.join(dirs["D"], "ckpt", f"step_{confirmed:06d}")
            self.assertTrue(os.path.isdir(victim), victim)
            shutil.rmtree(victim)
            rolled = validated_group_step(dirs, seed=SEED, experiment_id="exp_abcd_test")
            self.assertLess(rolled, confirmed)

    def test_validation_rng_does_not_change_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            skipped = os.path.join(tmp, "skip")
            valued = os.path.join(tmp, "val")
            os.makedirs(skipped)
            os.makedirs(valued)
            self.assertEqual(
                sorted(item[1] for item in self._run_group(skipped, split, "att_skip", skip_val=True)),
                ["ok"] * 4,
            )
            self.assertEqual(
                sorted(item[1] for item in self._run_group(valued, split, "att_val", skip_val=False)),
                ["ok"] * 4,
            )
            for role in ("A", "B", "C", "D"):
                left = self._rows(skipped, role)
                right = self._rows(valued, role)
                for a, b in zip(left, right):
                    self.assertEqual(a["lora_sha256"], b["lora_sha256"])
                    self.assertEqual(a["rng_sha256"], b["rng_sha256"])


class CollectorTests(unittest.TestCase):
    def _valid_tree(self, root):
        for role in ("A", "B", "C", "D"):
            path = os.path.join(root, f"seed_{SEED}", role)
            os.makedirs(path)
            cfg = {
                "protocol": "lsc_abcd_strict_v1",
                "determinism_mode": "strict",
                "role": role,
                "seed": SEED,
                "model": "Qwen/Qwen3-4B-Instruct-2507",
                "lr": 1e-6,
                "batch_size": 24,
                "max_steps": 500,
                "beta0": 0.1,
                "tau_start": 0.45,
                "sft_weight": 0.0,
                "experiment_id": "exp",
                "train_order_sha256": "order",
            }
            with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
                json.dump(cfg, handle)
            with open(os.path.join(path, "train.log"), "w", encoding="utf-8") as handle:
                handle.write("Run status: SUCCESS\n")
            fields = [
                "global_step", "seed", "role", "protocol", "attempt_id", "learning_rate",
                "beta_prev", "beta_t", "beta_inside", "loss_multiplier", "controller_active",
                "controller_signal", "own_reference_adjusted_margin",
                "controller_reference_adjusted_margin", "standard_dpo_loss", "total_loss",
                "gradient_norm", "adaptive_update_norm", "batch_hash", "rng_sha256",
                "train_order_sha256",
            ]
            with open(os.path.join(path, "train_steps.csv"), "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for step in range(1, 501):
                    beta = 0.1 if step < 3 else 0.3
                    raw = 0.7 if role in ("A", "D") or beta == 0.1 else 0.6
                    if role in ("B", "C") and beta != 0.1:
                        raw = 0.6
                    if role in ("A", "D"):
                        raw = 0.7
                    inside = 0.1 if role in ("A", "D") else beta
                    mult = {"A": 1.0, "B": 1.0, "C": 0.1 / beta, "D": beta / 0.1}[role]
                    writer.writerow(
                        {
                            "global_step": step,
                            "seed": SEED,
                            "role": role,
                            "protocol": "lsc_abcd_strict_v1",
                            "attempt_id": "att",
                            "learning_rate": 1e-6,
                            "beta_prev": 0.1,
                            "beta_t": beta,
                            "beta_inside": inside,
                            "loss_multiplier": mult,
                            "controller_active": int(beta != 0.1),
                            "controller_signal": 0.4,
                            "own_reference_adjusted_margin": 0.2,
                            "controller_reference_adjusted_margin": 0.2,
                            "standard_dpo_loss": raw,
                            "total_loss": expected_total_loss(role, raw, beta, 0.1),
                            "gradient_norm": 1.0,
                            "adaptive_update_norm": 0.1,
                            "batch_hash": f"h{step}",
                            "rng_sha256": f"r{step}",
                            "train_order_sha256": "order",
                        }
                    )
            with open(os.path.join(path, "val_metrics.csv"), "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "global_step", "split", "n_pairs", "pair_nll_beta1_exact",
                        "kl_per_token", "margin_mean", "pair_accuracy",
                        "reference_adjusted_accuracy", "chosen_nll_per_token",
                        "rejected_nll_per_token",
                    ],
                )
                writer.writeheader()
                for step in (0, 500):
                    writer.writerow(
                        {
                            "global_step": step,
                            "split": "full",
                            "n_pairs": 1920,
                            "pair_nll_beta1_exact": 0.5,
                            "kl_per_token": 0.01,
                            "margin_mean": 0.2,
                            "pair_accuracy": 0.6,
                            "reference_adjusted_accuracy": 0.55,
                            "chosen_nll_per_token": 1.0 if step == 0 else 0.9,
                            "rejected_nll_per_token": 1.1,
                        }
                    )

    def _mutate_and_reject(self, mutator):
        with tempfile.TemporaryDirectory() as tmp:
            self._valid_tree(tmp)
            mutator(tmp)
            row, errors = inspect_quartet(tmp, SEED, experiment_id="exp")
            self.assertTrue(errors, row)

    def test_valid_quartet_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._valid_tree(tmp)
            row, errors = inspect_quartet(tmp, SEED, experiment_id="exp")
            self.assertEqual(errors, [])
            self.assertTrue(row["valid"])

    def test_collector_rejects_single_field_damage(self):
        def mix_mode(root):
            path = os.path.join(root, f"seed_{SEED}", "D", "config.json")
            cfg = json.load(open(path, encoding="utf-8"))
            cfg["determinism_mode"] = "legacy"
            json.dump(cfg, open(path, "w", encoding="utf-8"))

        def bad_mult(root):
            path = os.path.join(root, f"seed_{SEED}", "D", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows[2]["loss_multiplier"] = "1"
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def bad_inside(root):
            path = os.path.join(root, f"seed_{SEED}", "D", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows[2]["beta_inside"] = "0.3"
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def bad_beta(root):
            path = os.path.join(root, f"seed_{SEED}", "C", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows[2]["beta_t"] = "0.2"
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def bad_rng(root):
            path = os.path.join(root, f"seed_{SEED}", "A", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows[0]["rng_sha256"] = "other"
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def bad_margin(root):
            path = os.path.join(root, f"seed_{SEED}", "D", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows[2]["own_reference_adjusted_margin"] = "0.9"
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def missing_step(root):
            path = os.path.join(root, f"seed_{SEED}", "B", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows = [row for row in rows if row["global_step"] != "10"]
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def duplicate_step(root):
            path = os.path.join(root, f"seed_{SEED}", "B", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            rows.append(rows[0])
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def missing_field(root):
            path = os.path.join(root, f"seed_{SEED}", "A", "train_steps.csv")
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            for row in rows:
                row["rng_sha256"] = ""
            writer = csv.DictWriter(open(path, "w", encoding="utf-8", newline=""), fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        def missing_role(root):
            shutil.rmtree(os.path.join(root, f"seed_{SEED}", "C"))

        for mutator in (
            mix_mode, bad_mult, bad_inside, bad_beta, bad_rng, bad_margin,
            missing_step, duplicate_step, missing_field, missing_role,
        ):
            self._mutate_and_reject(mutator)


class LauncherAndDiagTests(unittest.TestCase):
    def test_plan_quartets(self):
        self.assertEqual(plan([43, 44])[:4], [(43, "A"), (43, "B"), (43, "C"), (43, "D")])
        wave1 = slice_plan(plan(wave_seeds("1")), wave_gpus=8, visible=8)
        self.assertEqual(len(wave1), 8)
        one = slice_plan(plan(wave_seeds("1")), wave_gpus=4, visible=8)
        self.assertEqual(one, [(43, "A"), (43, "B"), (43, "C"), (43, "D")])
        two = slice_plan(plan(wave_seeds("1")), offset=4, wave_gpus=4, visible=4)
        self.assertEqual(two, [(44, "A"), (44, "B"), (44, "C"), (44, "D")])
        wave2_b = slice_plan(plan(wave_seeds("2")), offset=4, wave_gpus=4, visible=4)
        self.assertEqual(wave2_b, [(46, "A"), (46, "B"), (46, "C"), (46, "D")])

    def test_dry_run_and_stub_launch(self):
        env = os.environ.copy()
        env["DRY_RUN"] = "1"
        env["LSC_REPO_ROOT"] = os.path.dirname(REPO)
        env["SOFT_DPO"] = REPO
        env["PYTHON"] = PYTHON
        env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
        out = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_wave1.sh")],
            env=env,
            text=True,
        )
        self.assertIn("role=A seed=43", out)
        self.assertIn("role=D seed=44", out)
        env4 = env.copy()
        env4["WAVE_GPUS"] = "4"
        env4["WAVE"] = "1"
        env4["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
        out4 = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_8gpu.sh")],
            env=env4,
            text=True,
        )
        self.assertIn("role=D seed=43", out4)
        self.assertNotIn("seed=44", out4)
        env43 = env.copy()
        env43["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        out43 = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_wave1_seed43.sh")],
            env=env43,
            text=True,
        )
        self.assertIn("gpu=0 role=A seed=43", out43)
        self.assertIn("gpu=3 role=D seed=43", out43)
        self.assertNotIn("seed=44", out43)
        env44 = env.copy()
        env44["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        out44 = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_wave1_seed44.sh")],
            env=env44,
            text=True,
        )
        self.assertIn("gpu=0 role=A seed=44", out44)
        self.assertIn("gpu=3 role=D seed=44", out44)
        self.assertNotIn("seed=43", out44)
        env45 = env.copy()
        env45["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        out45 = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_wave2_seed45.sh")],
            env=env45,
            text=True,
        )
        self.assertIn("gpu=0 role=A seed=45", out45)
        self.assertNotIn("seed=46", out45)
        env46 = env.copy()
        env46["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        out46 = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_wave2_seed46.sh")],
            env=env46,
            text=True,
        )
        self.assertIn("gpu=0 role=A seed=46", out46)
        self.assertNotIn("seed=45", out46)
        resume43 = env43.copy()
        resume_out = subprocess.check_output(
            ["bash", os.path.join(REPO, "universal_batch_lsc_abcd_wave1_seed43_resume.sh")],
            env=resume43,
            text=True,
        )
        self.assertIn("resume=1", resume_out)
        self.assertIn("--resume", resume_out)
        stub = env.copy()
        stub["DRY_RUN"] = "0"
        stub["STUB_TRAIN"] = "1"
        stub["WAVE"] = "smoke"
        stub["WAVE_GPUS"] = "4"
        stub["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        stub["OUT_ROOT_OVERRIDE"] = tempfile.mkdtemp()
        stub_out = subprocess.check_output(
            ["bash", os.path.join(REPO, "smoke_lsc_abcd_strict.sh")],
            env=stub,
            text=True,
        )
        self.assertEqual(stub_out.count("STUB role="), 4)
        launcher = open(os.path.join(REPO, "universal_batch_lsc_abcd_8gpu.sh"), encoding="utf-8").read()
        self.assertIn('MPI_RANK" -eq 0', launcher)
        self.assertIn("compare_abcd_diag.py", launcher)
        self.assertIn("run_smoke_check", launcher)
        bad_root = tempfile.mkdtemp()
        for role in ("A", "B", "C", "D"):
            path = os.path.join(bad_root, "seed_43", role)
            os.makedirs(path)
            with open(os.path.join(path, "train.log"), "w", encoding="utf-8") as handle:
                handle.write("Run status: SUCCESS\n")
            with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "protocol": "lsc_abcd_strict_v1",
                        "determinism_mode": "legacy" if role == "D" else "strict",
                        "role": role,
                        "seed": 43,
                        "experiment_id": "lsc_abcd_strict_smoke",
                        "max_steps": 500,
                        "batch_size": 24,
                        "beta0": 0.1,
                        "tau_start": 0.45,
                        "lr": 1e-6,
                        "sft_weight": 0.0,
                        "model": "Qwen/Qwen3-4B-Instruct-2507",
                    },
                    handle,
                )
        bad = stub.copy()
        bad["OUT_ROOT_OVERRIDE"] = bad_root
        bad["DRY_RUN"] = "0"
        bad["STUB_TRAIN"] = "0"
        with self.assertRaises(subprocess.CalledProcessError):
            subprocess.check_output(
                ["bash", os.path.join(REPO, "smoke_lsc_abcd_strict.sh")],
                env=bad,
                text=True,
                stderr=subprocess.STDOUT,
            )

    def test_aa_truncated_files_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("A0", "A1"):
                path = os.path.join(tmp, name)
                os.makedirs(path)
                with open(os.path.join(path, "train.log"), "w", encoding="utf-8") as handle:
                    handle.write("Run status: SUCCESS\n")
                with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
                    json.dump({"stop_after_steps": 20, "max_steps": 500}, handle)
                with open(os.path.join(path, "diag_hashes.jsonl"), "w", encoding="utf-8") as handle:
                    for stage in ("before_forward", "after_forward", "after_backward", "after_optimizer"):
                        handle.write(json.dumps({"step": 1, "stage": stage, "role": "A"}) + "\n")
            report = compare_aa(os.path.join(tmp, "A0"), os.path.join(tmp, "A1"))
            self.assertFalse(report["ok"])


if __name__ == "__main__":
    unittest.main()
