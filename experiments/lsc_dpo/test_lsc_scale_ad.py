# -*- coding: utf-8 -*-
"""CPU checks for scale-only A/D and A/A diagnostics. No model download."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import unittest
from multiprocessing import Barrier, Process, Queue
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from utils.dpo_sft_splits import train_permutation  # noqa: E402
from utils.losses.dpo_sft import reduce_losses  # noqa: E402
from utils.lsc_dpo_diag import rng_digests, tensor_digest  # noqa: E402
from utils.lsc_dpo_ipc import (  # noqa: E402
    PairIPCError,
    RoleLock,
    batch_index_hash,
    negotiate_pair_attempt,
)
from utils.lsc_dpo_replay import (  # noqa: E402
    COMBAT_REPLAY_SHA256,
    ReplayError,
    expected_batch_hash,
    expected_lr,
    file_sha256,
    load_replay_csv,
    load_replay_root,
    resolve_replay,
    synthetic_scale_schedule,
)
from utils.training_lsc_scale import scale_only_loss  # noqa: E402


N_TRAIN = 80
N_VAL = 16
BATCH = 2
SEED = 43
STEPS = 6
FIRST_ACTIVE = 3


def _pair_tensors(theta, feat_c, feat_r, ref_c, ref_r):
    chosen = feat_c @ theta
    rejected = feat_r @ theta
    length = torch.full((chosen.shape[0],), 4.0)
    return chosen, rejected, ref_c, ref_r, length, length


def _write_adapter(directory: str, tensor: torch.Tensor) -> None:
    path = os.path.join(directory, "adapter_model.safetensors")
    try:
        from safetensors.torch import save_file

        save_file({"weight": tensor.detach().cpu()}, path)
    except Exception:
        torch.save({"weight": tensor.detach().cpu()}, path)
    with open(os.path.join(directory, "adapter_config.json"), "w", encoding="utf-8") as handle:
        handle.write("{}")


def _write_replay_csv(path: str, *, n_train: int = N_TRAIN, steps: int = STEPS, offset: int = 0) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["seed", "global_step", "batch_hash", "beta_t", "learning_rate", "controller_active"]
        )
        for step in range(1, steps + 1):
            stored = step + offset
            active = int(step >= FIRST_ACTIVE)
            beta = 0.3 if active else 0.1
            writer.writerow(
                [
                    SEED,
                    stored,
                    expected_batch_hash(SEED, step, n_train=n_train, batch_size=BATCH),
                    repr(beta),
                    repr(expected_lr(step, max_steps=steps, peak_lr=1e-6)),
                    active,
                ]
            )


class ScaleLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.theta = nn.Parameter(torch.randn(5))
        self.feat_c = torch.randn(8, 5)
        self.feat_r = torch.randn(8, 5)
        self.ref_c = torch.randn(8)
        self.ref_r = torch.randn(8)

    def test_scale_one_matches_static_dpo(self):
        packed = _pair_tensors(self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r)
        loss_a, parts_a, mult_a = scale_only_loss(*packed, role="A", beta_replay=0.1, beta0=0.1)
        loss_d, parts_d, mult_d = scale_only_loss(*packed, role="D", beta_replay=0.1, beta0=0.1)
        static, _ = reduce_losses(*packed, mode="pure_dpo", beta=0.1, beta0=0.1, sft_weight=0.0)
        self.assertEqual(mult_a, 1.0)
        self.assertEqual(mult_d, 1.0)
        self.assertTrue(torch.equal(loss_a, loss_d))
        self.assertTrue(torch.allclose(loss_a, static, atol=0, rtol=0))
        self.assertTrue(torch.equal(parts_a["delta"], parts_d["delta"]))

    def test_grad_proportional_at_half_and_three(self):
        packed = _pair_tensors(self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r)
        loss_a, _, _ = scale_only_loss(*packed, role="A", beta_replay=0.05, beta0=0.1)
        grad_a = torch.autograd.grad(loss_a, self.theta, retain_graph=True)[0]
        for beta, scale in ((0.05, 0.5), (0.3, 3.0)):
            loss_d, _, multiplier = scale_only_loss(
                *packed, role="D", beta_replay=beta, beta0=0.1
            )
            self.assertAlmostEqual(multiplier, scale)
            grad_d = torch.autograd.grad(loss_d, self.theta, retain_graph=True)[0]
            self.assertTrue(torch.allclose(grad_d, scale * grad_a, atol=1e-6, rtol=1e-5))
        inside, parts = reduce_losses(*packed, mode="pure_dpo", beta=0.1, beta0=0.1, sft_weight=0.0)
        self.assertTrue(torch.allclose(loss_a, inside, atol=0, rtol=0))
        self.assertTrue(torch.isfinite(parts["dpo_mean"]))

    def test_beta_inside_softplus_stays_beta0(self):
        packed = _pair_tensors(self.theta, self.feat_c, self.feat_r, self.ref_c, self.ref_r)
        loss_d, parts, multiplier = scale_only_loss(
            *packed, role="D", beta_replay=0.3, beta0=0.1
        )
        inside, _ = reduce_losses(*packed, mode="pure_dpo", beta=0.1, beta0=0.1, sft_weight=0.0)
        wrong, _ = reduce_losses(*packed, mode="pure_dpo", beta=0.3, beta0=0.1, sft_weight=0.0)
        self.assertAlmostEqual(multiplier, 3.0)
        self.assertTrue(torch.allclose(loss_d, inside * 3.0, atol=1e-6))
        self.assertFalse(torch.allclose(loss_d, wrong * 3.0, atol=1e-4))
        self.assertTrue(torch.isfinite(parts["delta"].mean()))


class ReplayTests(unittest.TestCase):
    def test_exact_replay_and_one_step_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "replay.csv")
            _write_replay_csv(good)
            loaded = load_replay_csv(
                good,
                [SEED],
                max_steps=STEPS,
                n_train=N_TRAIN,
                batch_size=BATCH,
                combat_activation=False,
            )
            self.assertEqual(len(loaded[SEED]["rows"]), STEPS)
            self.assertEqual(loaded[SEED]["rows"][0]["global_step"], 1)
            shifted = os.path.join(tmp, "shifted.csv")
            _write_replay_csv(shifted, offset=1)
            with self.assertRaises(ReplayError):
                load_replay_csv(
                    shifted,
                    [SEED],
                    max_steps=STEPS,
                    n_train=N_TRAIN,
                    batch_size=BATCH,
                    combat_activation=False,
                )

    def test_damaged_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.csv")
            _write_replay_csv(path)
            with open(path, encoding="utf-8") as handle:
                text = handle.read().replace(",0.1,", ",nan,", 1)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            with self.assertRaises(ReplayError):
                load_replay_csv(
                    path,
                    [SEED],
                    max_steps=STEPS,
                    n_train=N_TRAIN,
                    batch_size=BATCH,
                    combat_activation=False,
                )

    def test_generic_csv_is_not_tied_to_combat_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixture.csv")
            _write_replay_csv(path)
            digest = file_sha256(path)
            self.assertNotEqual(digest, COMBAT_REPLAY_SHA256)
            loaded = resolve_replay(
                repo_root=tmp,
                seeds=[SEED],
                replay_csv=path,
                max_steps=STEPS,
                n_train=N_TRAIN,
                batch_size=BATCH,
                combat=False,
            )
            self.assertEqual(loaded[SEED]["source_kind"], "csv")

    def test_combat_named_csv_checks_digest_only_when_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "replay_B_43_46.csv")
            _write_replay_csv(path)
            with self.assertRaises(ReplayError):
                resolve_replay(
                    repo_root=tmp,
                    seeds=[SEED],
                    replay_csv=path,
                    max_steps=STEPS,
                    n_train=N_TRAIN,
                    batch_size=BATCH,
                    combat=True,
                )

    def test_local_combat_logs_if_present(self):
        candidates = [
            "/home/jovyan/kruzhilov/soft_dpo/checkpoints/hsteer/4b/lsc_dpo_v1",
            "/Users/bearsubj13/Documents/Articles/data/checkpoints/hsteer/4b/lsc_dpo_v1",
        ]
        root = next((path for path in candidates if os.path.isdir(path)), None)
        csv_candidates = [
            "/Users/bearsubj13/Documents/Articles/ICML2027/output/dpo_sft/lsc_prompt/replay_B_43_46.csv",
        ]
        csv_path = next((path for path in csv_candidates if os.path.isfile(path)), None)
        if root is None and csv_path is None:
            self.skipTest("real replay was not checked: no B logs or combat CSV on this machine")
        seeds = (43, 44, 45, 46)
        if root is not None:
            loaded = load_replay_root(root, seeds, combat_activation=True)
            self.assertEqual(loaded[43]["rows"][181]["controller_active"], 1)
            self.assertEqual(loaded[43]["rows"][180]["beta_t"], 0.1)
        if csv_path is not None:
            digest = file_sha256(csv_path)
            self.assertEqual(digest, COMBAT_REPLAY_SHA256)
            loaded_csv = load_replay_csv(
                csv_path,
                seeds,
                combat_activation=True,
                require_sha256=COMBAT_REPLAY_SHA256,
                require_n_rows=2000,
            )
            self.assertEqual(len(loaded_csv[46]["rows"]), 500)


class DiagnosticHashTests(unittest.TestCase):
    def test_hashing_does_not_change_rng(self):
        torch.manual_seed(7)
        tensor = torch.randn(5, 3)
        before = torch.get_rng_state().clone()
        before_py = rng_digests()
        digest = tensor_digest(tensor)
        hashed = rng_digests()
        after = torch.get_rng_state().clone()
        self.assertTrue(torch.equal(before, after))
        self.assertEqual(before_py["torch_cpu"], hashed["torch_cpu"])
        self.assertEqual(before_py["python"], hashed["python"])
        self.assertEqual(before_py["numpy"], hashed["numpy"])
        self.assertEqual(digest["shape"], [5, 3])
        noise = torch.rand(3)
        self.assertEqual(tuple(noise.shape), (3,))
        self.assertFalse(torch.equal(before, torch.get_rng_state()))


class IPCScaleTests(unittest.TestCase):
    def test_stale_attempt_with_both_locks_is_not_a_mismatch(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            with open(os.path.join(pair_dir, "attempt.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "experiment_id": "old",
                        "attempt_id": "stale",
                        "seed": 43,
                        "roles": {
                            "A": {"ready": True, "owner": "old", "attempt_id": "stale"},
                            "D": {"ready": True, "owner": "old", "attempt_id": "stale"},
                        },
                    },
                    handle,
                )
            barrier = Barrier(2)
            queue = Queue()
            workers = [
                Process(
                    target=_race_worker,
                    args=(pair_dir, worker, "fresh", barrier, queue),
                )
                for worker in ("A", "D")
            ]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=8)
                self.assertFalse(worker.is_alive())
            results = []
            while not queue.empty():
                results.append(queue.get())
            self.assertEqual(sorted(item[1] for item in results), ["ok", "ok"], results)

    def test_real_conflict_and_timeout(self):
        with tempfile.TemporaryDirectory() as pair_dir:
            lock_a = RoleLock(pair_dir, "A", worker_id="A")
            lock_a.acquire()
            queue = Queue()
            holder = Process(target=_hold_attempt, args=(pair_dir, "A", "D", "held", queue))
            holder.start()
            time.sleep(0.2)
            with self.assertRaises(PairIPCError) as ctx:
                negotiate_pair_attempt(
                    pair_dir,
                    role="D",
                    seed=43,
                    experiment_id="expAD",
                    attempt_id="other",
                    timeout_sec=0.4,
                    poll_sec=0.01,
                    worker_id="D",
                    partner_worker_id="A",
                )
            self.assertIn("mismatch", str(ctx.exception).lower())
            holder.join(timeout=3)
            lock_a.release()
        with tempfile.TemporaryDirectory() as pair_dir:
            started = time.monotonic()
            with self.assertRaises(PairIPCError) as ctx:
                negotiate_pair_attempt(
                    pair_dir,
                    role="A",
                    seed=43,
                    experiment_id="expAD",
                    attempt_id="alone",
                    timeout_sec=0.3,
                    poll_sec=0.01,
                    worker_id="A",
                    partner_worker_id="D",
                )
            self.assertIn("timeout", str(ctx.exception).lower())
            self.assertLess(time.monotonic() - started, 3.0)
            self.assertNotEqual(getattr(ctx.exception, "errno", 1), 0)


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
    mock.patch("utils.training_lsc_scale.forward_pair_logps", forward_pair_logps).start()


def _argv(role, worker, root, split, attempt, resume=False, pair_kind="ad", beta=0.3, steps=STEPS):
    output = os.path.join(root, f"seed_{SEED}", worker)
    argv = [
        "--role", role,
        "--worker-id", worker,
        "--pair-kind", pair_kind,
        "--seed", str(SEED),
        "--run-id", "exp_scale_test",
        "--experiment-id", "exp_scale_test",
        "--attempt-id", attempt,
        "--pair-dir", os.path.join(root, f"pair_seed_{SEED}"),
        "--output-dir", output,
        "--output-root", root,
        "--fixed-split", split,
        "--beta0", "0.1",
        "--lr", "1e-6",
        "--batch-size", str(BATCH),
        "--max-steps", str(steps),
        "--base-model", "4b",
        "--save-every", "1",
        "--save-adapter-steps", str(steps),
        "--val-every", str(steps),
        "--val-subset-size", "8",
        "--kl-prompts", "4",
        "--skip-kl",
        "--skip-validation",
        "--max-val-pairs", "8",
        "--allow-cpu",
        "--ipc-timeout-sec", "15",
        "--dataset", "helpsteer3",
        "--synthetic-replay",
        "--synthetic-first-active", str(FIRST_ACTIVE),
        "--synthetic-beta", str(beta),
        "--diag-level", "heavy",
        "--determinism-mode", "legacy",
    ]
    if resume:
        argv.append("--resume")
    return argv


def _scale_worker(payload):
    _install_tiny_mocks()
    from lsc_scale_ad_steer import parse_args
    from utils.training_lsc_scale import train_lsc_scale

    if payload.get("fail_after") is not None:
        os.environ["LSC_FAIL_AFTER_STEP"] = str(payload["fail_after"])
        os.environ["LSC_FAIL_WORKER"] = str(payload.get("fail_worker", "D"))
    else:
        os.environ.pop("LSC_FAIL_AFTER_STEP", None)
    args = parse_args(payload["argv"])
    try:
        train_lsc_scale(args)
        payload["queue"].put((args.worker_id, "ok"))
    except Exception as exc:
        payload["queue"].put((args.worker_id, type(exc).__name__, str(exc)))


def _race_worker(pair_dir, worker, attempt, barrier, queue):
    lock = RoleLock(pair_dir, "A" if worker in ("A", "A0", "A1") else worker, worker_id=worker)
    lock.acquire()
    try:
        barrier.wait(timeout=5)
        negotiate_pair_attempt(
            pair_dir,
            role="A" if worker.startswith("A") else worker,
            seed=43,
            experiment_id="expAD",
            attempt_id=attempt,
            timeout_sec=3.0,
            poll_sec=0.01,
            worker_id=worker,
            partner_worker_id=("D" if worker == "A" else "A"),
        )
        queue.put((worker, "ok"))
    except Exception as exc:
        queue.put((worker, type(exc).__name__, str(exc)))
    finally:
        lock.release()


def _hold_attempt(pair_dir, worker, partner, attempt, queue):
    try:
        negotiate_pair_attempt(
            pair_dir,
            role=worker,
            seed=43,
            experiment_id="expAD",
            attempt_id=attempt,
            timeout_sec=2.0,
            poll_sec=0.01,
            worker_id=worker,
            partner_worker_id=partner,
        )
        queue.put((worker, "ok"))
    except Exception as exc:
        queue.put((worker, type(exc).__name__, str(exc)))


class IntegrationScaleTests(unittest.TestCase):
    def _run_pair(self, root, split, attempt, workers, pair_kind="ad", resume=False, fail_after=None, beta=0.3):
        queue = Queue()
        procs = []
        for role, worker in workers:
            proc = Process(
                target=_scale_worker,
                args=(
                    {
                        "argv": _argv(
                            role, worker, root, split, attempt, resume=resume, pair_kind=pair_kind, beta=beta
                        ),
                        "queue": queue,
                        "fail_after": fail_after,
                        "fail_worker": "D" if pair_kind == "ad" else "A1",
                    },
                ),
            )
            procs.append(proc)
            proc.start()
        results = []
        for proc in procs:
            proc.join(timeout=60)
            self.assertFalse(proc.is_alive(), "scale worker exceeded timeout")
        while not queue.empty():
            results.append(queue.get())
        return results

    def _rows(self, root, worker):
        path = os.path.join(root, f"seed_{SEED}", worker, "train_steps.csv")
        with open(path, encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _weight(self, root, worker):
        path = os.path.join(root, f"seed_{SEED}", worker, "latest", "adapter_model.safetensors")
        try:
            from safetensors.torch import load_file

            return load_file(path)["weight"]
        except Exception:
            return torch.load(path, map_location="cpu", weights_only=False)["weight"]

    def test_scale_one_prefix_and_active_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            root = os.path.join(tmp, "run")
            os.makedirs(root)
            results = self._run_pair(root, split, "attempt_ad", (("A", "A"), ("D", "D")))
            self.assertEqual(sorted(item[1] for item in results), ["ok", "ok"], results)
            rows_a = self._rows(root, "A")
            rows_d = self._rows(root, "D")
            self.assertEqual([row["global_step"] for row in rows_a], [str(i) for i in range(1, STEPS + 1)])
            for left, right in zip(rows_a, rows_d):
                self.assertEqual(left["batch_hash"], right["batch_hash"])
                self.assertEqual(left["learning_rate"], right["learning_rate"])
                self.assertEqual(left["beta_inside"], "0.1")
                if int(left["global_step"]) < FIRST_ACTIVE:
                    self.assertEqual(left["loss_multiplier"], "1.0")
                    self.assertEqual(right["loss_multiplier"], "1.0")
                    self.assertAlmostEqual(
                        float(left["own_reference_adjusted_margin"]),
                        float(right["own_reference_adjusted_margin"]),
                        places=6,
                    )
                    self.assertAlmostEqual(float(left["total_loss"]), float(right["total_loss"]), places=6)
                else:
                    self.assertAlmostEqual(float(right["loss_multiplier"]), 3.0)
                    self.assertAlmostEqual(
                        float(right["total_loss"]), 3.0 * float(right["standard_dpo_loss"]), places=5
                    )
            self.assertFalse(os.path.isfile(os.path.join(root, f"seed_{SEED}", "A", "latest", "shadow_adam.pt")))

    def test_crash_resume_around_first_active_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            continuous = os.path.join(tmp, "continuous")
            crashed = os.path.join(tmp, "crashed")
            os.makedirs(continuous)
            os.makedirs(crashed)
            ok = self._run_pair(continuous, split, "attempt_cont", (("A", "A"), ("D", "D")))
            self.assertEqual(sorted(item[1] for item in ok), ["ok", "ok"], ok)
            crashed_results = self._run_pair(
                crashed, split, "attempt_crash", (("A", "A"), ("D", "D")), fail_after=FIRST_ACTIVE
            )
            self.assertTrue(any(item[1] != "ok" for item in crashed_results), crashed_results)
            resumed = self._run_pair(
                crashed, split, "attempt_resume", (("A", "A"), ("D", "D")), resume=True
            )
            self.assertEqual(sorted(item[1] for item in resumed), ["ok", "ok"], resumed)
            for worker in ("A", "D"):
                self.assertTrue(torch.equal(self._weight(continuous, worker), self._weight(crashed, worker)))
                left = self._rows(continuous, worker)
                right = self._rows(crashed, worker)
                self.assertEqual([row["global_step"] for row in right], [str(i) for i in range(1, STEPS + 1)])
                self.assertEqual([row["batch_hash"] for row in left], [row["batch_hash"] for row in right])
                self.assertEqual([row["total_loss"] for row in left], [row["total_loss"] for row in right])
                blob_l = torch.load(
                    os.path.join(continuous, f"seed_{SEED}", worker, "latest", "trainer_state.pt"),
                    map_location="cpu",
                    weights_only=False,
                )
                blob_r = torch.load(
                    os.path.join(crashed, f"seed_{SEED}", worker, "latest", "trainer_state.pt"),
                    map_location="cpu",
                    weights_only=False,
                )
                self.assertTrue(torch.equal(blob_l["torch_rng"], blob_r["torch_rng"]))
                self.assertEqual(blob_l["scheduler"], blob_r["scheduler"])
                opt_l = torch.load(
                    os.path.join(continuous, f"seed_{SEED}", worker, "latest", "optimizer.pt"),
                    map_location="cpu",
                    weights_only=False,
                )
                opt_r = torch.load(
                    os.path.join(crashed, f"seed_{SEED}", worker, "latest", "optimizer.pt"),
                    map_location="cpu",
                    weights_only=False,
                )
                self.assertEqual(opt_l["state"].keys(), opt_r["state"].keys())

    def test_resume_rejects_schedule_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            root = os.path.join(tmp, "run")
            os.makedirs(root)
            crashed = self._run_pair(
                root, split, "attempt_crash", (("A", "A"), ("D", "D")), fail_after=2
            )
            self.assertTrue(any(item[1] != "ok" for item in crashed), crashed)
            changed = self._run_pair(
                root, split, "attempt_resume", (("A", "A"), ("D", "D")), resume=True, beta=0.4
            )
            self.assertTrue(any(item[1] != "ok" for item in changed), changed)
            self.assertTrue(
                any("replay" in str(item).lower() or "ReplayError" in str(item) for item in changed),
                changed,
            )

    def test_aa_workers_are_independent_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = os.path.join(tmp, "fixed_split.json")
            root = os.path.join(tmp, "aa")
            os.makedirs(root)
            results = self._run_pair(
                root, split, "attempt_aa", (("A", "A0"), ("A", "A1")), pair_kind="aa"
            )
            self.assertEqual(sorted(item[1] for item in results), ["ok", "ok"], results)
            rows0 = self._rows(root, "A0")
            rows1 = self._rows(root, "A1")
            self.assertEqual(rows0[0]["worker_id"], "A0")
            self.assertEqual(rows1[0]["worker_id"], "A1")
            self.assertEqual(rows0[0]["role"], "A")
            confirmed = json.load(open(os.path.join(root, f"pair_seed_{SEED}", "confirmed.json")))
            self.assertEqual(confirmed["writer"], "A0")


class SyntheticScheduleTests(unittest.TestCase):
    def test_synthetic_lr_uses_scheduler_horizon(self):
        schedule = synthetic_scale_schedule(
            SEED,
            max_steps=4,
            n_train=N_TRAIN,
            batch_size=BATCH,
            peak_lr=1e-6,
            first_active=3,
            scheduler_horizon=500,
        )
        self.assertEqual(schedule["rows"][0]["learning_rate"], 0.0)
        self.assertAlmostEqual(
            schedule["rows"][1]["learning_rate"],
            expected_lr(2, max_steps=500, peak_lr=1e-6),
        )
        order = train_permutation(N_TRAIN, SEED)
        digest = batch_index_hash(order[:BATCH])
        self.assertEqual(schedule["rows"][0]["batch_hash"], digest)
        self.assertNotEqual(hashlib.sha256(b"x").hexdigest(), schedule["sha256"])
        self.assertTrue(math.isfinite(schedule["rows"][2]["beta_t"]))


if __name__ == "__main__":
    unittest.main()
