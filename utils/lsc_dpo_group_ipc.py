# -*- coding: utf-8 -*-
"""Filesystem beta exchange for one A/B/C/D group.

Role B publishes beta_t. A, C, and D wait, then acknowledge. Messages live
under ``ipc/attempts/<attempt_id>/`` and are ignored unless protocol,
experiment, attempt, seed, and role all match. A ready flag from a finished
process is not a live registration.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from typing import Dict, Iterable, Optional, Sequence

from utils.lsc_dpo_ipc import (
    PairIPCError,
    RoleLock,
    _atomic_write_json,
    _pid_alive,
    _read_json,
    _registration_belongs,
    _require_id,
    batch_index_hash,
    handshake_observes,
    new_attempt_id,
    role_lock_held,
    write_handshake,
)

PROTOCOL = "lsc_abcd_strict_v1"
GROUP_ROLES = ("A", "B", "C", "D")
FOLLOWER_ROLES = ("A", "C", "D")
PUBLISHER = "B"

REQUIRED_BETA_KEYS = (
    "protocol",
    "experiment_id",
    "attempt_id",
    "seed",
    "role",
    "global_step",
    "batch_hash",
    "beta_prev",
    "beta_t",
    "controller_active",
    "controller_signal",
    "reference_adjusted_margin",
    "beta0",
    "z_target",
    "gain",
    "tau_start",
)


class GroupIPCError(PairIPCError):
    """Group partner failure, timeout, or a stale / mismatched message."""


def group_roles() -> Sequence[str]:
    return GROUP_ROLES


def _finite_positive(name: str, value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise GroupIPCError(f"{name} is not a number: {value!r}") from exc
    if number != number or number in (float("inf"), float("-inf")) or number <= 0:
        raise GroupIPCError(f"{name} must be a finite positive float, got {value!r}")
    return number


def negotiate_group_attempt(
    group_dir: str,
    *,
    role: str,
    seed: int,
    experiment_id: str,
    attempt_id: str,
    protocol: str = PROTOCOL,
    timeout_sec: float = 60.0,
    poll_sec: float = 0.05,
) -> dict:
    """Agree one attempt_id before any role reads beta, ack, error, or ckpt."""
    role = str(role).upper()
    if role not in GROUP_ROLES:
        raise GroupIPCError(f"unknown group role {role!r}")
    experiment_id = _require_id("experiment_id", experiment_id)
    attempt_id = _require_id("attempt_id", attempt_id)
    protocol = _require_id("protocol", protocol)
    group_dir = os.path.abspath(group_dir)
    os.makedirs(group_dir, exist_ok=True)
    lock_path = os.path.join(group_dir, "attempt.lock")
    state_path = os.path.join(group_dir, "attempt.json")
    owner = f"{os.getpid()}:{uuid.uuid4().hex}"
    deadline = time.monotonic() + float(timeout_sec)
    seen_live = set()
    while True:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = _read_json(state_path) or {}
            stored_attempt = str(state.get("attempt_id") or "")
            stored_experiment = str(state.get("experiment_id") or "")
            stored_protocol = str(state.get("protocol") or "")
            stored_seed = int(state.get("seed", -1)) if state else -1
            roles = dict(state.get("roles") or {})
            live_conflict = False
            for other, record in roles.items():
                if other == role:
                    continue
                if (
                    stored_attempt
                    and stored_attempt != attempt_id
                    and role_lock_held(group_dir, other)
                    and _registration_belongs(
                        record if isinstance(record, dict) else None,
                        stored_attempt,
                        require_live_pid=True,
                    )
                ):
                    live_conflict = True
                    break
            if stored_attempt == attempt_id:
                if (
                    stored_experiment != experiment_id
                    or stored_seed != int(seed)
                    or (stored_protocol and stored_protocol != protocol)
                ):
                    raise GroupIPCError(
                        f"attempt {attempt_id} belongs to experiment "
                        f"{stored_experiment!r} seed {stored_seed} protocol "
                        f"{stored_protocol!r}, expected {experiment_id!r} "
                        f"seed {seed} protocol {protocol!r}"
                    )
            elif live_conflict:
                raise GroupIPCError(
                    f"attempt_id mismatch: a live group member is registered "
                    f"for {stored_attempt!r}, local role {role} got {attempt_id!r}"
                )
            else:
                state = {
                    "protocol": protocol,
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                    "roles": {},
                }
                roles = {}
                seen_live.clear()
            existing = roles.get(role) if isinstance(roles.get(role), dict) else None
            if (
                existing
                and _registration_belongs(existing, attempt_id, require_live_pid=True)
                and str(existing.get("owner") or "") != owner
            ):
                raise GroupIPCError(
                    f"role {role} is already registered for attempt {attempt_id}"
                )
            roles = {
                key: value
                for key, value in dict(state.get("roles") or {}).items()
                if _registration_belongs(
                    value if isinstance(value, dict) else None, attempt_id
                )
            }
            roles[role] = {
                "ready": True,
                "owner": owner,
                "attempt_id": attempt_id,
                "role": role,
                "worker_id": role,
                "pid": os.getpid(),
                "protocol": protocol,
            }
            state = {
                "protocol": protocol,
                "experiment_id": experiment_id,
                "attempt_id": attempt_id,
                "seed": int(seed),
                "roles": roles,
            }
            _atomic_write_json(state_path, state)
            partner_pids = {}
            for item in GROUP_ROLES:
                record = roles.get(item) if isinstance(roles.get(item), dict) else None
                if _registration_belongs(record, attempt_id) and (
                    _pid_alive((record or {}).get("pid"))
                    or role_lock_held(group_dir, item)
                ):
                    seen_live.add(item)
                    if record.get("pid") is not None:
                        partner_pids[item] = record.get("pid")
            if all(item in seen_live for item in GROUP_ROLES):
                write_handshake(group_dir, role, attempt_id, partner_pids)
            ready = []
            for item in GROUP_ROLES:
                record = roles.get(item) if isinstance(roles.get(item), dict) else None
                if not _registration_belongs(record, attempt_id):
                    continue
                acked = bool(
                    record.get("pid") is not None
                    and handshake_observes(
                        group_dir,
                        item,
                        attempt_id,
                        record.get("pid"),
                        role,
                        os.getpid(),
                    )
                )
                if item in seen_live or acked or item == role:
                    ready.append(item)
            if len(ready) == len(GROUP_ROLES):
                return {
                    "protocol": protocol,
                    "experiment_id": experiment_id,
                    "attempt_id": attempt_id,
                    "seed": int(seed),
                    "role": role,
                    "roles": list(GROUP_ROLES),
                }
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
        if time.monotonic() >= deadline:
            raise GroupIPCError(
                f"timeout waiting for A/B/C/D to join attempt {attempt_id} "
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


def agree_group_start(
    *,
    group_dir: str,
    role: str,
    seed: int,
    experiment_id: str,
    attempt_id: str,
    resume: bool,
    output_dirs: Dict[str, str],
    protocol: str = PROTOCOL,
    timeout_sec: float = 60.0,
    poll_sec: float = 0.05,
) -> dict:
    """Skip only a fully finished valid quartet. Never skip one unfinished role."""
    role = str(role).upper()
    group_dir = os.path.abspath(group_dir)
    decision_path = os.path.join(
        group_dir, "attempts", str(attempt_id), "start_decision.json"
    )
    statuses = {item: _run_status(output_dirs[item]) for item in GROUP_ROLES}
    if role == PUBLISHER:
        values = list(statuses.values())
        if all(item == "success" for item in values) and not resume:
            action = "skip"
        elif any(item == "success" for item in values) and not all(
            item == "success" for item in values
        ):
            raise GroupIPCError(
                f"seed {seed} has mixed SUCCESS state {statuses}; "
                "do not skip one role of an unfinished quartet"
            )
        else:
            action = "run"
        payload = {
            "protocol": protocol,
            "experiment_id": experiment_id,
            "attempt_id": attempt_id,
            "seed": int(seed),
            "action": action,
            "statuses": statuses,
            "resume": bool(resume),
        }
        _atomic_write_json(decision_path, payload)
        return payload
    deadline = time.monotonic() + float(timeout_sec)
    while True:
        payload = _read_json(decision_path)
        if (
            isinstance(payload, dict)
            and str(payload.get("attempt_id") or "") == str(attempt_id)
            and str(payload.get("experiment_id") or "") == str(experiment_id)
            and int(payload.get("seed", -1)) == int(seed)
        ):
            return payload
        if time.monotonic() >= deadline:
            raise GroupIPCError(
                f"timeout waiting for group start decision of attempt {attempt_id}"
            )
        time.sleep(float(poll_sec))


class GroupBetaChannel:
    """One A/B/C/D attempt. B publishes beta; A/C/D acknowledge the same step."""

    def __init__(
        self,
        group_dir: str,
        *,
        role: str,
        seed: int,
        experiment_id: str,
        attempt_id: str,
        protocol: str = PROTOCOL,
        timeout_sec: float = 7200.0,
        poll_sec: float = 0.05,
        controller_params: Optional[dict] = None,
    ):
        self.group_dir = os.path.abspath(group_dir)
        self.role = str(role).upper()
        if self.role not in GROUP_ROLES:
            raise GroupIPCError(f"unknown group role {self.role!r}")
        self.seed = int(seed)
        self.experiment_id = _require_id("experiment_id", experiment_id)
        self.attempt_id = _require_id("attempt_id", attempt_id)
        self.protocol = _require_id("protocol", protocol)
        self.timeout_sec = float(timeout_sec)
        self.poll_sec = float(poll_sec)
        self.controller_params = dict(controller_params or {})
        self.attempt_dir = os.path.join(self.group_dir, "attempts", self.attempt_id)
        os.makedirs(self.attempt_dir, exist_ok=True)
        self._last_beta_step = 0
        self._last_ack_step = {item: 0 for item in FOLLOWER_ROLES}

    def _path(self, name: str) -> str:
        return os.path.join(self.attempt_dir, name)

    def _identity(self, extra: Optional[dict] = None) -> dict:
        payload = {
            "protocol": self.protocol,
            "experiment_id": self.experiment_id,
            "attempt_id": self.attempt_id,
            "seed": int(self.seed),
            "role": self.role,
        }
        if extra:
            payload.update(extra)
        return payload

    def _matches(self, record: Optional[dict], *, step: Optional[int] = None) -> bool:
        if not isinstance(record, dict):
            return False
        if str(record.get("protocol") or "") != self.protocol:
            return False
        if str(record.get("experiment_id") or "") != self.experiment_id:
            return False
        if str(record.get("attempt_id") or "") != self.attempt_id:
            return False
        if int(record.get("seed", -1)) != int(self.seed):
            return False
        if step is not None and int(record.get("global_step", -1)) != int(step):
            return False
        return True

    def _raise_if_error(self) -> None:
        for role in GROUP_ROLES:
            record = _read_json(self._path(f"error_{role}.json"))
            if self._matches(record):
                raise GroupIPCError(
                    f"group role {role} failed: {record.get('error')}"
                )

    def publish_error(self, message: str) -> None:
        _atomic_write_json(
            self._path(f"error_{self.role}.json"),
            self._identity({"error": str(message), "pid": os.getpid()}),
        )

    def _wait_json(self, path: str, *, step: int, kind: str) -> dict:
        deadline = time.monotonic() + self.timeout_sec
        while True:
            self._raise_if_error()
            record = _read_json(path)
            if self._matches(record, step=step):
                stored_step = int(record.get("global_step", -1))
                if stored_step != int(step):
                    raise GroupIPCError(
                        f"{kind} step {stored_step} != expected {step}"
                    )
                return record
            if isinstance(record, dict) and self._matches(record):
                stored_step = int(record.get("global_step", -1))
                if stored_step > int(step):
                    raise GroupIPCError(
                        f"stale or skipped {kind}: saw step {stored_step} "
                        f"while waiting for {step}"
                    )
            if time.monotonic() >= deadline:
                raise GroupIPCError(
                    f"timeout waiting for {kind} step {step} after {self.timeout_sec}s"
                )
            time.sleep(self.poll_sec)

    def publish_beta(self, step: int, payload: dict) -> dict:
        if self.role != PUBLISHER:
            raise GroupIPCError("only role B publishes beta")
        step = int(step)
        if step != self._last_beta_step + 1:
            raise GroupIPCError(
                f"beta step sequence broken: last={self._last_beta_step} next={step}"
            )
        beta_t = _finite_positive("beta_t", payload.get("beta_t"))
        beta_prev = float(payload.get("beta_prev"))
        message = self._identity(
            {
                "global_step": step,
                "batch_hash": str(payload.get("batch_hash") or ""),
                "beta_prev": beta_prev,
                "beta_t": beta_t,
                "controller_active": bool(payload.get("controller_active")),
                "controller_signal": float(payload.get("controller_signal")),
                "scaled_margin": float(payload.get("scaled_margin", 0.0)),
                "reference_adjusted_margin": float(
                    payload.get("reference_adjusted_margin")
                ),
                "beta0": float(
                    payload.get("beta0", self.controller_params.get("beta0", 0.1))
                ),
                "z_target": float(
                    payload.get("z_target", self.controller_params.get("z_target", 0.4))
                ),
                "gain": float(
                    payload.get("gain", self.controller_params.get("gain", 0.1))
                ),
                "tau_start": float(
                    payload.get(
                        "tau_start", self.controller_params.get("tau_start", 0.45)
                    )
                ),
                "beta_source": str(payload.get("beta_source") or "controller"),
            }
        )
        if not message["batch_hash"]:
            raise GroupIPCError("beta message is missing batch_hash")
        for key in REQUIRED_BETA_KEYS:
            if key not in message:
                raise GroupIPCError(f"beta message is missing {key}")
        _atomic_write_json(self._path(f"beta_step_{step:06d}.json"), message)
        self._last_beta_step = step
        return message

    def wait_beta(self, step: int, batch_hash: str) -> dict:
        if self.role == PUBLISHER:
            raise GroupIPCError("role B does not wait for its own beta")
        step = int(step)
        record = self._wait_json(
            self._path(f"beta_step_{step:06d}.json"), step=step, kind="beta"
        )
        if str(record.get("role") or "") != PUBLISHER:
            raise GroupIPCError(f"beta publisher role {record.get('role')!r} != B")
        if str(record.get("batch_hash") or "") != str(batch_hash):
            raise GroupIPCError(
                f"beta batch_hash {record.get('batch_hash')!r} != {batch_hash!r}"
            )
        _finite_positive("beta_t", record.get("beta_t"))
        for key in REQUIRED_BETA_KEYS:
            if key not in record:
                raise GroupIPCError(f"received beta is missing {key}")
        return record

    def publish_ack(self, step: int, batch_hash: str, role: Optional[str] = None) -> None:
        role = str(role or self.role).upper()
        if role != self.role:
            raise GroupIPCError(f"cannot ack as {role} from role {self.role}")
        if role == PUBLISHER:
            raise GroupIPCError("role B does not acknowledge beta")
        step = int(step)
        _atomic_write_json(
            self._path(f"ack_{role}_step_{step:06d}.json"),
            self._identity(
                {
                    "global_step": step,
                    "batch_hash": str(batch_hash),
                    "acked": True,
                }
            ),
        )

    def wait_all_acks(
        self,
        step: int,
        batch_hash: str,
        roles: Iterable[str] = FOLLOWER_ROLES,
    ) -> None:
        if self.role != PUBLISHER:
            raise GroupIPCError("only role B waits for acknowledgements")
        step = int(step)
        for role in roles:
            role = str(role).upper()
            record = self._wait_json(
                self._path(f"ack_{role}_step_{step:06d}.json"),
                step=step,
                kind=f"ack_{role}",
            )
            if str(record.get("role") or "") != role:
                raise GroupIPCError(f"ack role {record.get('role')!r} != {role}")
            if str(record.get("batch_hash") or "") != str(batch_hash):
                raise GroupIPCError(
                    f"ack {role} batch_hash {record.get('batch_hash')!r} != {batch_hash!r}"
                )
            last = int(self._last_ack_step.get(role, 0))
            if step != last + 1:
                raise GroupIPCError(
                    f"ack {role} step sequence broken: last={last} next={step}"
                )
            self._last_ack_step[role] = step

    def publish_checkpoint(self, step: int) -> None:
        _atomic_write_json(
            self._path(f"ckpt_{self.role}_step_{int(step):06d}.json"),
            self._identity({"global_step": int(step), "checkpoint": True}),
        )

    def wait_all_checkpoints(self, step: int) -> None:
        step = int(step)
        for role in GROUP_ROLES:
            if role == self.role:
                continue
            self._wait_json(
                self._path(f"ckpt_{role}_step_{step:06d}.json"),
                step=step,
                kind=f"ckpt_{role}",
            )

    def restore_step_cursor(self, start_step: int) -> None:
        """Resume must not republish beta for an already finished step."""
        self._last_beta_step = int(start_step)
        self._last_ack_step = {item: int(start_step) for item in FOLLOWER_ROLES}


# Re-export helpers used by the trainer and tests.
__all__ = [
    "PROTOCOL",
    "GROUP_ROLES",
    "FOLLOWER_ROLES",
    "PUBLISHER",
    "GroupIPCError",
    "GroupBetaChannel",
    "RoleLock",
    "agree_group_start",
    "batch_index_hash",
    "negotiate_group_attempt",
    "new_attempt_id",
    "role_lock_held",
    "_pid_alive",
]
