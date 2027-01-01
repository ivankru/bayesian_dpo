# -*- coding: utf-8 -*-
"""Output-directory flock without importing the MLflow-backed training module."""
from __future__ import annotations

import atexit
import fcntl
import os
from typing import Dict, Optional


def _read_train_lock_pid(lock_path: str) -> Optional[int]:
    try:
        with open(lock_path, "r", encoding="utf-8") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None


def acquire_output_dir_lock(output_dir: str) -> int:
    """Exclusive flock on ``{output_dir}/.train.lock``."""
    lock_path = os.path.join(output_dir, ".train.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        other = _read_train_lock_pid(lock_path)
        extra = f" pid={other}" if other is not None else ""
        raise RuntimeError(
            f"Refusing to start: another training process{extra} already uses "
            f"{output_dir} (lock {lock_path}). Do not launch two jobs into the "
            "same RUN_NAME / --output-dir."
        ) from None
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    os.fsync(fd)
    return fd


def release_output_dir_lock(fd: Optional[int], output_dir: str) -> None:
    if fd is None:
        return
    lock_path = os.path.join(output_dir, ".train.lock")
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    except OSError:
        pass
    try:
        os.unlink(lock_path)
    except OSError:
        pass


_held_output_dir_locks: Dict[str, int] = {}


def ensure_output_dir_lock(output_dir: str) -> None:
    """Take ``.train.lock`` once per process, before loading the model."""
    if os.environ.get("SOFT_DPO_TRAIN_LOCK_HELD") == "1":
        return
    key = os.path.abspath(output_dir)
    if key in _held_output_dir_locks:
        return
    os.makedirs(output_dir, exist_ok=True)
    fd = acquire_output_dir_lock(output_dir)
    _held_output_dir_locks[key] = fd
    atexit.register(release_output_dir_lock, fd, output_dir)
