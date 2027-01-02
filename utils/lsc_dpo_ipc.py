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


def handshake_path(directory: str, worker: str) -> str:
    return os.path.join(os.path.abspath(directory), f"handshake_{worker}.json")


def write_handshake(directory: str, worker: str, attempt_id: str, partner_pids: dict) -> None:
    _atomic_write_json(
        handshake_path(directory, worker),
        {
            "attempt_id": str(attempt_id),
            "worker_id": str(worker),
            "pid": int(os.getpid()),
            "partner_pids": {
                str(key): int(value)
                for key, value in partner_pids.items()
                if value is not None
            },
        },
    )


def handshake_observes(directory: str, worker: str, attempt_id: str, worker_pid, observer: str, observer_pid) -> bool:
    record = _read_json(handshake_path(directory, worker))
    if not isinstance(record, dict):
        return False
    if str(record.get("attempt_id") or "") != str(attempt_id):
        return False
    try:
        if int(record.get("pid", -1)) != int(worker_pid):
            return False
        seen = record.get("partner_pids") or {}
        return int(seen.get(str(observer), -1)) == int(observer_pid)
    except (TypeError, ValueError):
        return False


def _require_id(name: str, value: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise PairIPCError(f"{name} must be a non-empty identifier")
    if os.path.sep in text or text in (".", ".."):
        raise PairIPCError(f"{name} must not contain a path separator: {text!r}")
    return text


class RoleLock:
    """Exclusive lock for one worker of one seed. Held for the whole attempt."""

    def __init__(self, pair_dir: str, role: str, worker_id: Optional[str] = None):
        self.pair_dir = os.path.abspath(pair_dir)
        self.role = str(role).upper()
        self.worker_id = str(worker_id or self.role)
        self.path = os.path.join(self.pair_dir, f"role_{self.worker_id}.lock")
        self.fd = None

    def acquire(self) -> None:
        os.makedirs(self.pair_dir, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise PairIPCError(
                f"seed pair already has a live worker {self.worker_id} process in {self.pair_dir}"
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
    path = os.path.join(os.path.abspath(pair_dir), f"role_{str(role)}.lock")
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


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def _registration_belongs(
    record: Optional[dict],
    attempt_id: str,
    *,
    require_live_pid: bool = False,
) -> bool:
    if not isinstance(record, dict):
        return False
    if str(record.get("attempt_id") or "") != str(attempt_id):
        return False
    if not record.get("owner"):
        return False
    if require_live_pid and not _pid_alive(record.get("pid")):
        return False
    return bool(record.get("ready"))


def negotiate_pair_attempt(
    pair_dir: str,
    *,
    role: str,
    seed: int,
    experiment_id: str,
    attempt_id: str,
    timeout_sec: float = 60.0,
    poll_sec: float = 0.05,
    worker_id: Optional[str] = None,
    partner_worker_id: Optional[str] = None,
) -> dict:
    """Agree one attempt_id before either side reads beta, ack, error, or ckpt.

    A held lock does not identify the attempt. Each worker registers its owner
    token and attempt_id under ``attempt.lock``. Stale ready flags from a
    previous attempt are discarded. A live partner registered for a different
    attempt is a real conflict.
    """
    role = str(role).upper()
    worker = str(worker_id or role)
    if partner_worker_id:
        partner = str(partner_worker_id)
    elif role == "B":
        partner = "C"
    elif role == "C":
        partner = "B"
    elif role == "A":
        partner = "D"
    elif role == "D":
        partner = "A"
    else:
        raise ValueError(f"cannot infer partner for role {role!r}")
    experiment_id = _require_id("experiment_id", experiment_id)
    attempt_id = _require_id("attempt_id", attempt_id)
    pair_dir = os.path.abspath(pair_dir)
    os.makedirs(pair_dir, exist_ok=True)
    lock_path = os.path.join(pair_dir, "attempt.lock")
    state_path = os.path.join(pair_dir, "attempt.json")
    owner = f"{os.getpid()}:{uuid.uuid4().hex}"
    deadline = time.monotonic() + float(timeout_sec)
    partner_seen_live = False
    while True:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = _read_json(state_path) or {}
            stored_attempt = str(state.get("attempt_id") or "")
            stored_experiment = str(state.get("experiment_id") or "")
            stored_seed = int(state.get("seed", -1)) if state else -1
            roles = dict(state.get("roles") or {})
            partner_record = roles.get(partner) if isinstance(roles.get(partner), dict) else None
            partner_live = role_lock_held(pair_dir, partner)
            partner_on_stored = bool(
                stored_attempt
                and partner_live
                and _registration_belongs(
                    partner_record, stored_attempt, require_live_pid=True
                )
            )
            if stored_attempt == attempt_id:
                if stored_experiment != experiment_id or stored_seed != int(seed):
                    raise PairIPCError(
                        f"attempt {attempt_id} belongs to experiment "
                        f"{stored_experiment!r} seed {stored_seed}, "
                        f"expected {experiment_id!r} seed {seed}"
                    )
            elif partner_on_stored and stored_attempt != attempt_id:
                raise PairIPCError(
                    f"attempt_id mismatch: live partner {partner} is registered "
                    f"for {stored_attempt!r}, local worker {worker} got {attempt_id!r}"
                )
            else:
                # Stale attempt.json, leftover ready flags, or a lock without
                # a published owner do not identify the partner attempt.
                state = {
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                    "roles": {},
                }
                roles = {}
                partner_seen_live = False
            roles = {
                key: value
                for key, value in dict(state.get("roles") or {}).items()
                if _registration_belongs(value if isinstance(value, dict) else None, attempt_id)
            }
            roles[worker] = {
                "ready": True,
                "owner": owner,
                "attempt_id": attempt_id,
                "role": role,
                "worker_id": worker,
                "pid": os.getpid(),
            }
            state = {
                "experiment_id": experiment_id,
                "attempt_id": attempt_id,
                "seed": int(seed),
                "roles": roles,
            }
            _atomic_write_json(state_path, state)
            partner_record = roles.get(partner) if isinstance(roles.get(partner), dict) else None
            partner_live_now = bool(
                _registration_belongs(partner_record, attempt_id)
                and (
                    _pid_alive((partner_record or {}).get("pid"))
                    or role_lock_held(pair_dir, partner)
                )
            )
            if partner_live_now:
                partner_seen_live = True
                if partner_record.get("pid") is not None:
                    write_handshake(
                        pair_dir,
                        worker,
                        attempt_id,
                        {partner: partner_record.get("pid")},
                    )
            partner_acked = bool(
                partner_record
                and partner_record.get("pid") is not None
                and handshake_observes(
                    pair_dir,
                    partner,
                    attempt_id,
                    partner_record.get("pid"),
                    worker,
                    os.getpid(),
                )
            )
            if (partner_seen_live or partner_acked) and _registration_belongs(
                partner_record, attempt_id
            ):
                return {
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                    "worker_id": worker,
                    "partner_worker_id": partner,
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
    output_b: Optional[str] = None,
    output_c: Optional[str] = None,
    resume: bool,
    timeout_sec: float = 60.0,
    poll_sec: float = 0.05,
    worker_id: Optional[str] = None,
    partner_worker_id: Optional[str] = None,
    output_self: Optional[str] = None,
    output_partner: Optional[str] = None,
) -> dict:
    """Joint pair start decision. Both SUCCESS skip. One SUCCESS is an error."""
    role = str(role).upper()
    worker = str(worker_id or role)
    if partner_worker_id:
        partner = str(partner_worker_id)
    elif role == "B":
        partner = "C"
    elif role == "C":
        partner = "B"
    elif worker == "A":
        partner = "D"
    elif worker == "D":
        partner = "A"
    elif worker == "A0":
        partner = "A1"
    elif worker == "A1":
        partner = "A0"
    else:
        raise PairIPCError(f"cannot infer start partner for worker {worker!r}")
    left_dir = output_self if output_self is not None else output_b
    right_dir = output_partner if output_partner is not None else output_c
    if left_dir is None or right_dir is None:
        raise PairIPCError("pair start needs both output directories")
    # Keep B/C status keys for the historical protocol; also record worker ids.
    if worker in ("C", "D", "A1"):
        status_b = _run_status(right_dir)
        status_c = _run_status(left_dir)
        output_left, output_right = right_dir, left_dir
    else:
        status_b = _run_status(left_dir)
        status_c = _run_status(right_dir)
        output_left, output_right = left_dir, right_dir
    payload = {
        "kind": "start",
        "role": role,
        "worker_id": worker,
        "seed": int(seed),
        "experiment_id": experiment_id,
        "attempt_id": attempt_id,
        "status_b": status_b,
        "status_c": status_c,
        "resume": bool(resume),
    }
    channel_dir = os.path.join(os.path.abspath(pair_dir), "attempts", attempt_id)
    os.makedirs(channel_dir, exist_ok=True)
    own_path = os.path.join(channel_dir, f"start_{worker}.json")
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
    partner_role = str(partner_payload.get("role") or partner)
    _validate_identity(
        partner_payload,
        experiment_id,
        attempt_id,
        seed,
        partner_role,
        "start",
        worker_id=partner,
    )
    statuses = {status_b, status_c, partner_payload.get("status_b"), partner_payload.get("status_c")}
    if status_b == "success" and status_c == "success":
        if partner_payload.get("status_b") == "success" and partner_payload.get("status_c") == "success":
            return {"action": "skip", "status_b": status_b, "status_c": status_c}
        raise PairIPCError("pair SUCCESS state changed during start agreement")
    if (status_b == "success") != (status_c == "success"):
        raise PairIPCError(
            f"pair seed {seed} has mixed SUCCESS state: left={status_b} right={status_c}. "
            "Refusing to load a model until both sides agree."
        )
    if bool(partner_payload.get("resume")) != bool(resume):
        raise PairIPCError(
            f"resume flag mismatch: local={bool(resume)} partner={partner_payload.get('resume')}"
        )
    if "success" in statuses and (status_b != "success" or status_c != "success"):
        raise PairIPCError(
            f"pair seed {seed} start reports disagree: local left={status_b} right={status_c}"
        )
    return {
        "action": "run",
        "status_b": status_b,
        "status_c": status_c,
        "output_left": output_left,
        "output_right": output_right,
    }


def _validate_identity(
    payload: dict,
    experiment_id: str,
    attempt_id: str,
    seed: int,
    role: str,
    kind: str,
    worker_id: Optional[str] = None,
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
    want_worker = str(worker_id or role)
    got_worker = str(payload.get("worker_id") or "")
    if got_worker:
        if got_worker.upper() != want_worker.upper():
            raise PairIPCError(f"{kind} worker_id {got_worker!r} != {want_worker!r}")
        return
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
        worker_id: Optional[str] = None,
        partner_worker_id: Optional[str] = None,
    ):
        role = str(role).upper()
        worker = str(worker_id or role)
        allowed = {"B", "C", "A", "D", "A0", "A1"}
        if worker not in allowed and role not in allowed:
            raise ValueError(f"unsupported pair worker {worker!r}")
        self.pair_dir = os.path.abspath(pair_dir)
        self.role = role
        self.worker_id = worker
        self.partner_worker_id = (
            str(partner_worker_id)
            if partner_worker_id
            else {"B": "C", "C": "B", "A": "D", "D": "A", "A0": "A1", "A1": "A0"}[worker]
        )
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
            "worker_id": self.worker_id,
            "seed": self.seed,
            "experiment_id": self.experiment_id,
            "attempt_id": self.attempt_id,
            "run_id": self.experiment_id,
        }
        payload.update(extra)
        return payload

    def publish_error(self, message: str, step: Optional[int] = None) -> None:
        _atomic_write_json(
            self._path(f"error_{self.worker_id}.json"),
            self._identity(
                "error",
                step=None if step is None else int(step),
                error=str(message),
            ),
        )

    def partner_error(self) -> Optional[dict]:
        partner = self.partner_worker_id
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
                worker_id=partner,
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
                    worker_id=partner,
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
            self._path(f"ckpt_{self.worker_id}_step_{int(step):06d}.json"),
            self._identity("checkpoint", global_step=int(step)),
        )

    def wait_partner_checkpoint(self, step: int) -> dict:
        partner = self.partner_worker_id
        path = self._path(f"ckpt_{partner}_step_{int(step):06d}.json")
        return self._wait_message(path, "checkpoint", partner, step, None)

    def confirmed_step(self, available_b: Iterable[int], available_c: Iterable[int]) -> int:
        common = set(int(s) for s in available_b) & set(int(s) for s in available_c)
        return max(common) if common else 0
