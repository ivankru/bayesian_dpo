# -*- coding: utf-8 -*-
"""Filesystem beta exchange for one Dynamic DPO / Dynamic Normalized pair.

``experiment_id`` stays stable across resume. ``attempt_id`` is unique for
every launch, including resume. Messages live under
``pair_dir/attempts/<attempt_id>/`` and are ignored unless experiment, attempt,
seed, and pair all match.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
import uuid
from typing import Iterable, Optional, Sequence


class PairIPCError(RuntimeError):
    """Partner failure, timeout, or a stale / mismatched pair message."""


def batch_index_hash(indices: Sequence[int]) -> str:
    blob = json.dumps([int(i) for i in indices], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def new_attempt_id() -> str:
    return f"attempt_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:12]}"


def _atomic_write_json(path: str, payload: dict) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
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


def _require_id(name: str, value: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise PairIPCError(f"{name} must be a non-empty identifier")
    if os.path.sep in text or text in (".", ".."):
        raise PairIPCError(f"{name} must not contain a path separator: {text!r}")
    return text


class RoleLock:
    """Exclusive lock for one role of one seed. Held for the whole attempt."""

    def __init__(self, pair_dir: str, role: str):
        self.pair_dir = os.path.abspath(pair_dir)
        self.role = str(role).upper()
        self.path = os.path.join(self.pair_dir, f"role_{self.role}.lock")
        self.fd = None

    def acquire(self) -> None:
        os.makedirs(self.pair_dir, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise PairIPCError(
                f"seed pair already has a live role {self.role} process in {self.pair_dir}"
            ) from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
        self.fd = fd

    def release(self) -> None:
        if self.fd is None:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass
        self.fd = None


def role_lock_held(pair_dir: str, role: str) -> bool:
    path = os.path.join(os.path.abspath(pair_dir), f"role_{str(role).upper()}.lock")
    if not os.path.isfile(path):
        return False
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    os.close(fd)
    return False


def negotiate_pair_attempt(
    pair_dir: str,
    *,
    role: str,
    seed: int,
    experiment_id: str,
    attempt_id: str,
    timeout_sec: float = 60.0,
    poll_sec: float = 0.05,
) -> dict:
    """Agree one attempt_id before either side reads beta, ack, error, or ckpt.

    Both roles must receive the same parent-issued ``attempt_id``. A leftover
    session is never reused by PID or file age.
    """
    role = str(role).upper()
    if role not in ("B", "C"):
        raise ValueError(f"role must be B or C, got {role!r}")
    experiment_id = _require_id("experiment_id", experiment_id)
    attempt_id = _require_id("attempt_id", attempt_id)
    pair_dir = os.path.abspath(pair_dir)
    os.makedirs(pair_dir, exist_ok=True)
    lock_path = os.path.join(pair_dir, "attempt.lock")
    state_path = os.path.join(pair_dir, "attempt.json")
    deadline = time.monotonic() + float(timeout_sec)
    while True:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = _read_json(state_path) or {}
            stored_attempt = str(state.get("attempt_id") or "")
            stored_experiment = str(state.get("experiment_id") or "")
            stored_seed = int(state.get("seed", -1)) if state else -1
            partner = "C" if role == "B" else "B"
            partner_live = role_lock_held(pair_dir, partner)
            if stored_attempt == attempt_id:
                if stored_experiment != experiment_id or stored_seed != int(seed):
                    raise PairIPCError(
                        f"attempt {attempt_id} belongs to experiment "
                        f"{stored_experiment!r} seed {stored_seed}, "
                        f"expected {experiment_id!r} seed {seed}"
                    )
            elif stored_attempt and partner_live:
                raise PairIPCError(
                    f"attempt_id mismatch: live partner is on {stored_attempt!r}, "
                    f"local role {role} got {attempt_id!r}"
                )
            else:
                state = {
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                    "roles": {},
                }
            roles = dict(state.get("roles") or {})
            roles[role] = {"ready": True}
            state.update(
                {
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                    "roles": roles,
                }
            )
            _atomic_write_json(state_path, state)
            partner = "C" if role == "B" else "B"
            if roles.get(partner, {}).get("ready"):
                return {
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                }
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
        if time.monotonic() >= deadline:
            raise PairIPCError(
                f"timeout waiting for partner to join attempt {attempt_id} "
                f"after {timeout_sec}s"
            )
        time.sleep(float(poll_sec))


def _run_status(output_dir: str) -> str:
    log_path = os.path.join(output_dir, "train.log")
    if not os.path.isfile(log_path):
        return "missing"
    with open(log_path, encoding="utf-8") as handle:
        text = handle.read()
    if "Run status: SUCCESS" in text:
        return "success"
    if "Run status: FAIL" in text or "Traceback" in text:
        return "failed"
    return "incomplete"


def agree_pair_start(
    *,
    pair_dir: str,
    role: str,
    seed: int,
    experiment_id: str,
    attempt_id: str,
    output_b: str,
    output_c: str,
    resume: bool,
    timeout_sec: float = 60.0,
    poll_sec: float = 0.05,
) -> dict:
    """Joint B/C start decision. Both SUCCESS skip. One SUCCESS is an error."""
    role = str(role).upper()
    status_b = _run_status(output_b)
    status_c = _run_status(output_c)
    payload = {
        "kind": "start",
        "role": role,
        "seed": int(seed),
        "experiment_id": experiment_id,
        "attempt_id": attempt_id,
        "status_b": status_b,
        "status_c": status_c,
        "resume": bool(resume),
    }
    channel_dir = os.path.join(os.path.abspath(pair_dir), "attempts", attempt_id)
    os.makedirs(channel_dir, exist_ok=True)
    own_path = os.path.join(channel_dir, f"start_{role}.json")
    partner = "C" if role == "B" else "B"
    partner_path = os.path.join(channel_dir, f"start_{partner}.json")
    _atomic_write_json(own_path, payload)
    deadline = time.monotonic() + float(timeout_sec)
    partner_payload = None
    while True:
        partner_payload = _read_json(partner_path)
        if partner_payload is not None:
            break
        if time.monotonic() >= deadline:
            raise PairIPCError(
                f"timeout waiting for partner start agreement after {timeout_sec}s"
            )
        time.sleep(float(poll_sec))
    _validate_identity(partner_payload, experiment_id, attempt_id, seed, partner, "start")
    statuses = {status_b, status_c, partner_payload.get("status_b"), partner_payload.get("status_c")}
    if status_b == "success" and status_c == "success":
        if partner_payload.get("status_b") == "success" and partner_payload.get("status_c") == "success":
            return {"action": "skip", "status_b": status_b, "status_c": status_c}
        raise PairIPCError("pair SUCCESS state changed during start agreement")
    if (status_b == "success") != (status_c == "success"):
        raise PairIPCError(
            f"pair seed {seed} has mixed SUCCESS state: B={status_b} C={status_c}. "
            "Refusing to load a model until both sides agree."
        )
    if bool(partner_payload.get("resume")) != bool(resume):
        raise PairIPCError(
            f"resume flag mismatch: local={bool(resume)} partner={partner_payload.get('resume')}"
        )
    if "success" in statuses and (status_b != "success" or status_c != "success"):
        raise PairIPCError(
            f"pair seed {seed} start reports disagree: local B={status_b} C={status_c}"
        )
    return {"action": "run", "status_b": status_b, "status_c": status_c}


def _validate_identity(
    payload: dict,
    experiment_id: str,
    attempt_id: str,
    seed: int,
    role: str,
    kind: str,
) -> None:
    if not isinstance(payload, dict):
        raise PairIPCError(f"{kind} message is not an object")
    if payload.get("kind") != kind:
        raise PairIPCError(f"unexpected message kind {payload.get('kind')!r}, expected {kind!r}")
    if payload.get("experiment_id") != experiment_id:
        raise PairIPCError(
            f"{kind} experiment_id={payload.get('experiment_id')!r} expected {experiment_id!r}"
        )
    if payload.get("attempt_id") != attempt_id:
        raise PairIPCError(
            f"{kind} attempt_id={payload.get('attempt_id')!r} expected {attempt_id!r}"
        )
    if int(payload.get("seed", -1)) != int(seed):
        raise PairIPCError(f"{kind} seed {payload.get('seed')!r} != {seed}")
    if str(payload.get("role", "")).upper() != str(role).upper():
        raise PairIPCError(f"{kind} role {payload.get('role')!r} != {role}")


class PairBetaChannel:
    """One attempt directory shared by roles B and C of the same seed."""

    def __init__(
        self,
        pair_dir: str,
        *,
        role: str,
        seed: int,
        experiment_id: str,
        attempt_id: str,
        timeout_sec: float = 7200.0,
        poll_sec: float = 0.05,
    ):
        role = str(role).upper()
        if role not in ("B", "C"):
            raise ValueError(f"role must be B or C, got {role!r}")
        self.pair_dir = os.path.abspath(pair_dir)
        self.role = role
        self.seed = int(seed)
        self.experiment_id = _require_id("experiment_id", experiment_id)
        self.attempt_id = _require_id("attempt_id", attempt_id)
        self.run_id = self.experiment_id
        self.timeout_sec = float(timeout_sec)
        self.poll_sec = float(poll_sec)
        self.ipc_dir = os.path.join(self.pair_dir, "attempts", self.attempt_id, "ipc")
        os.makedirs(self.ipc_dir, exist_ok=True)

    def _path(self, name: str) -> str:
        return os.path.join(self.ipc_dir, name)

    def _identity(self, kind: str, **extra) -> dict:
        payload = {
            "kind": kind,
            "role": self.role,
            "seed": self.seed,
            "experiment_id": self.experiment_id,
            "attempt_id": self.attempt_id,
            "run_id": self.experiment_id,
        }
        payload.update(extra)
        return payload

    def publish_error(self, message: str, step: Optional[int] = None) -> None:
        _atomic_write_json(
            self._path(f"error_{self.role}.json"),
            self._identity(
                "error",
                step=None if step is None else int(step),
                error=str(message),
            ),
        )

    def partner_error(self) -> Optional[dict]:
        partner = "C" if self.role == "B" else "B"
        payload = _read_json(self._path(f"error_{partner}.json"))
        if not payload:
            return None
        try:
            _validate_identity(
                payload,
                self.experiment_id,
                self.attempt_id,
                self.seed,
                partner,
                "error",
            )
        except PairIPCError:
            return None
        return payload

    def _raise_if_partner_failed(self) -> None:
        payload = self.partner_error()
        if payload is not None:
            raise PairIPCError(
                f"partner {payload.get('role')} failed at step {payload.get('step')}: "
                f"{payload.get('error')}"
            )

    def _wait_message(self, path: str, kind: str, partner: str, step: int, batch_hash: Optional[str]):
        deadline = time.monotonic() + self.timeout_sec
        while True:
            self._raise_if_partner_failed()
            payload = _read_json(path)
            partner_lock = os.path.join(self.pair_dir, f"role_{partner}.lock")
            if (
                payload is None
                and os.path.isfile(partner_lock)
                and not role_lock_held(self.pair_dir, partner)
            ):
                raise PairIPCError(
                    f"partner {partner} lock is free while waiting for {kind} at step {step}"
                )
            if payload is not None:
                _validate_identity(
                    payload,
                    self.experiment_id,
                    self.attempt_id,
                    self.seed,
                    partner,
                    kind,
                )
                if int(payload.get("global_step", -1)) != int(step):
                    raise PairIPCError(
                        f"{kind} step {payload.get('global_step')!r} != {step}"
                    )
                if batch_hash is not None and payload.get("batch_hash") != batch_hash:
                    raise PairIPCError(
                        f"{kind} batch hash mismatch at step {step}: "
                        f"got {payload.get('batch_hash')!r} expected {batch_hash!r}"
                    )
                return payload
            if time.monotonic() >= deadline:
                raise PairIPCError(
                    f"timeout waiting for {kind} at step {step} after {self.timeout_sec}s"
                )
            time.sleep(self.poll_sec)

    def publish_beta(self, step: int, payload: dict) -> str:
        if self.role != "B":
            raise PairIPCError("only role B publishes beta")
        message = self._identity("beta", global_step=int(step))
        message.update(payload)
        message.update(self._identity("beta", global_step=int(step)))
        path = self._path(f"beta_step_{int(step):06d}.json")
        _atomic_write_json(path, message)
        return path

    def wait_beta(self, step: int, batch_hash: str) -> dict:
        if self.role != "C":
            raise PairIPCError("only role C waits for beta")
        path = self._path(f"beta_step_{int(step):06d}.json")
        payload = self._wait_message(path, "beta", "B", step, batch_hash)
        for key in (
            "beta_prev",
            "beta_t",
            "controller_active",
            "controller_signal",
            "scaled_margin",
            "reference_adjusted_margin",
        ):
            if key not in payload:
                raise PairIPCError(f"beta message missing {key}")
        beta_t = float(payload["beta_t"])
        if not (beta_t > 0.0) or beta_t != beta_t:
            raise PairIPCError(f"beta message has a non-positive beta {payload.get('beta_t')!r}")
        return payload

    def publish_ack(self, step: int, batch_hash: str) -> None:
        if self.role != "C":
            raise PairIPCError("only role C publishes an ack")
        _atomic_write_json(
            self._path(f"ack_step_{int(step):06d}.json"),
            self._identity("ack", global_step=int(step), batch_hash=batch_hash),
        )

    def wait_ack(self, step: int, batch_hash: str) -> dict:
        if self.role != "B":
            raise PairIPCError("only role B waits for an ack")
        path = self._path(f"ack_step_{int(step):06d}.json")
        return self._wait_message(path, "ack", "C", step, batch_hash)

    def publish_checkpoint(self, step: int) -> None:
        _atomic_write_json(
            self._path(f"ckpt_{self.role}_step_{int(step):06d}.json"),
            self._identity("checkpoint", global_step=int(step)),
        )

    def wait_partner_checkpoint(self, step: int) -> dict:
        partner = "C" if self.role == "B" else "B"
        path = self._path(f"ckpt_{partner}_step_{int(step):06d}.json")
        return self._wait_message(path, "checkpoint", partner, step, None)

    def confirmed_step(self, available_b: Iterable[int], available_c: Iterable[int]) -> int:
        common = set(int(s) for s in available_b) & set(int(s) for s in available_c)
        return max(common) if common else 0
