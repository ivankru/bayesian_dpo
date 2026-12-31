# -*- coding: utf-8 -*-
"""Filesystem beta exchange for one Dynamic DPO / Dynamic Normalized pair."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from typing import Iterable, Optional, Sequence


class PairIPCError(RuntimeError):
    """Partner failure, timeout, or a stale / mismatched beta message."""


def batch_index_hash(indices: Sequence[int]) -> str:
    blob = json.dumps([int(i) for i in indices], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _atomic_write_json(path: str, payload: dict) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _pid_is_lsc_worker(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            cmd = handle.read().replace(b"\x00", b" ").decode("utf-8", "replace")
    except OSError:
        return False
    return "lsc_dpo_steer.py" in cmd


def negotiate_pair_run_id(
    pair_dir: str,
    *,
    role: str,
    seed: int,
    proposed_run_id: str,
    resume: bool = False,
) -> str:
    """Give both sides of one pair the same run_id.

    MPI ranks used to stamp their own PID into --run-id, so C ignored B's beta
    and the pair waited until the IPC timeout. The first live partner creates
    the session; the other joins it. A leftover session whose workers are dead
    is replaced on a fresh start and reused on resume.
    """
    role = str(role).upper()
    if role not in ("B", "C"):
        raise ValueError(f"role must be B or C, got {role!r}")
    pair_dir = os.path.abspath(pair_dir)
    os.makedirs(pair_dir, exist_ok=True)
    lock_path = os.path.join(pair_dir, "run_id.lock")
    state_path = os.path.join(pair_dir, "run_id.json")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        state = _read_json(state_path) or {}
        same_seed = int(state.get("seed", -1)) == int(seed)
        partner_alive = _pid_is_lsc_worker(state.get("pid_b")) or _pid_is_lsc_worker(
            state.get("pid_c")
        )
        stored = str(state.get("run_id") or "")
        if resume:
            if not stored or not same_seed:
                raise PairIPCError(
                    f"resume needs pair run_id.json for seed {seed} in {pair_dir}"
                )
            run_id = stored
        elif partner_alive and stored and same_seed:
            run_id = stored
        else:
            run_id = str(proposed_run_id)
            state = {"pid_b": None, "pid_c": None}
        state.update(
            {
                "run_id": run_id,
                "seed": int(seed),
                "pid_b": os.getpid() if role == "B" else state.get("pid_b"),
                "pid_c": os.getpid() if role == "C" else state.get("pid_c"),
                "time": time.time(),
            }
        )
        _atomic_write_json(state_path, state)
        return run_id
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


class PairBetaChannel:
    """One directory shared by roles B and C of the same seed."""

    def __init__(
        self,
        pair_dir: str,
        *,
        role: str,
        seed: int,
        run_id: str,
        timeout_sec: float = 7200.0,
        poll_sec: float = 0.05,
    ):
        role = str(role).upper()
        if role not in ("B", "C"):
            raise ValueError(f"role must be B or C, got {role!r}")
        self.pair_dir = os.path.abspath(pair_dir)
        self.ipc_dir = os.path.join(self.pair_dir, "ipc")
        self.role = role
        self.seed = int(seed)
        self.run_id = str(run_id)
        self.timeout_sec = float(timeout_sec)
        self.poll_sec = float(poll_sec)
        os.makedirs(self.ipc_dir, exist_ok=True)

    def _path(self, name: str) -> str:
        return os.path.join(self.ipc_dir, name)

    def publish_error(self, message: str, step: Optional[int] = None) -> None:
        _atomic_write_json(
            self._path(f"error_{self.role}.json"),
            {
                "role": self.role,
                "seed": self.seed,
                "run_id": self.run_id,
                "step": None if step is None else int(step),
                "error": str(message),
                "time": time.time(),
            },
        )

    def partner_error(self) -> Optional[dict]:
        partner = "C" if self.role == "B" else "B"
        payload = _read_json(self._path(f"error_{partner}.json"))
        if not payload:
            return None
        if payload.get("run_id") != self.run_id:
            return None
        if int(payload.get("seed", -1)) != self.seed:
            return None
        return payload

    def _raise_if_partner_failed(self) -> None:
        payload = self.partner_error()
        if payload is not None:
            raise PairIPCError(
                f"partner {payload.get('role')} failed at step {payload.get('step')}: "
                f"{payload.get('error')}"
            )

    def publish_beta(self, step: int, payload: dict) -> str:
        if self.role != "B":
            raise PairIPCError("only role B publishes beta")
        message = dict(payload)
        message.update(
            {
                "kind": "beta",
                "role": "B",
                "seed": self.seed,
                "run_id": self.run_id,
                "global_step": int(step),
            }
        )
        path = self._path(f"beta_step_{int(step):06d}.json")
        _atomic_write_json(path, message)
        return path

    def wait_beta(self, step: int, batch_hash: str) -> dict:
        if self.role != "C":
            raise PairIPCError("only role C waits for beta")
        path = self._path(f"beta_step_{int(step):06d}.json")
        deadline = time.time() + self.timeout_sec
        while True:
            self._raise_if_partner_failed()
            payload = _read_json(path)
            if payload is not None:
                if payload.get("run_id") != self.run_id:
                    time.sleep(self.poll_sec)
                    continue
                self._validate_beta(payload, step, batch_hash)
                return payload
            if time.time() >= deadline:
                raise PairIPCError(
                    f"timeout waiting for beta at step {step} after {self.timeout_sec}s"
                )
            time.sleep(self.poll_sec)

    def _validate_beta(self, payload: dict, step: int, batch_hash: str) -> None:
        if payload.get("run_id") != self.run_id:
            raise PairIPCError(
                f"stale beta message run_id={payload.get('run_id')!r} "
                f"expected {self.run_id!r}"
            )
        if int(payload.get("seed", -1)) != self.seed:
            raise PairIPCError(
                f"beta seed {payload.get('seed')!r} != {self.seed}"
            )
        if int(payload.get("global_step", -1)) != int(step):
            raise PairIPCError(
                f"beta step {payload.get('global_step')!r} != {step}"
            )
        if payload.get("batch_hash") != batch_hash:
            raise PairIPCError(
                f"batch hash mismatch at step {step}: "
                f"got {payload.get('batch_hash')!r} expected {batch_hash!r}"
            )
        if payload.get("kind") != "beta":
            raise PairIPCError(f"unexpected message kind {payload.get('kind')!r}")

    def publish_ack(self, step: int, batch_hash: str) -> None:
        if self.role != "C":
            raise PairIPCError("only role C publishes an ack")
        _atomic_write_json(
            self._path(f"ack_step_{int(step):06d}.json"),
            {
                "kind": "ack",
                "role": "C",
                "seed": self.seed,
                "run_id": self.run_id,
                "global_step": int(step),
                "batch_hash": batch_hash,
            },
        )

    def wait_ack(self, step: int, batch_hash: str) -> dict:
        if self.role != "B":
            raise PairIPCError("only role B waits for an ack")
        path = self._path(f"ack_step_{int(step):06d}.json")
        deadline = time.time() + self.timeout_sec
        while True:
            self._raise_if_partner_failed()
            payload = _read_json(path)
            if payload is not None:
                if payload.get("run_id") != self.run_id:
                    time.sleep(self.poll_sec)
                    continue
                if int(payload.get("seed", -1)) != self.seed:
                    raise PairIPCError("ack seed mismatch")
                if int(payload.get("global_step", -1)) != int(step):
                    raise PairIPCError("ack step mismatch")
                if payload.get("batch_hash") != batch_hash:
                    raise PairIPCError("ack batch hash mismatch")
                return payload
            if time.time() >= deadline:
                raise PairIPCError(
                    f"timeout waiting for ack at step {step} after {self.timeout_sec}s"
                )
            time.sleep(self.poll_sec)

    def publish_checkpoint(self, step: int) -> None:
        _atomic_write_json(
            self._path(f"ckpt_{self.role}_step_{int(step):06d}.json"),
            {
                "kind": "checkpoint",
                "role": self.role,
                "seed": self.seed,
                "run_id": self.run_id,
                "global_step": int(step),
            },
        )

    def wait_partner_checkpoint(self, step: int) -> dict:
        partner = "C" if self.role == "B" else "B"
        path = self._path(f"ckpt_{partner}_step_{int(step):06d}.json")
        deadline = time.time() + self.timeout_sec
        while True:
            self._raise_if_partner_failed()
            payload = _read_json(path)
            if payload is not None and payload.get("run_id") == self.run_id:
                if int(payload.get("seed", -1)) != self.seed:
                    raise PairIPCError("checkpoint seed mismatch")
                if int(payload.get("global_step", -1)) != int(step):
                    raise PairIPCError("checkpoint step mismatch")
                return payload
            if time.time() >= deadline:
                raise PairIPCError(
                    f"timeout waiting for partner checkpoint at step {step}"
                )
            time.sleep(self.poll_sec)

    def confirmed_step(self, available_b: Iterable[int], available_c: Iterable[int]) -> int:
        common = set(int(s) for s in available_b) & set(int(s) for s in available_c)
        return max(common) if common else 0
