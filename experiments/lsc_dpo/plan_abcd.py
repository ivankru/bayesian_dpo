# -*- coding: utf-8 -*-
"""One launch plan for dry-run and real A/B/C/D waves."""
from __future__ import annotations

import argparse
import json
from typing import List, Sequence, Tuple

ROLES = ("A", "B", "C", "D")


def plan(seeds: Sequence[int]) -> List[Tuple[int, str]]:
    return [(int(seed), role) for seed in seeds for role in ROLES]


def wave_seeds(wave: str) -> Tuple[int, ...]:
    name = str(wave).lower()
    if name in ("1", "wave1", "a"):
        return (43, 44)
    if name in ("2", "wave2", "b"):
        return (45, 46)
    if name in ("smoke", "quartet43"):
        return (43,)
    if name in ("all", "8gpu"):
        return (43, 44, 45, 46)
    raise ValueError(f"unknown wave {wave!r}")


def slice_plan(
    items: Sequence[Tuple[int, str]],
    *,
    offset: int = 0,
    wave_gpus: int = 0,
    visible: int = 0,
) -> List[Tuple[int, str]]:
    start = int(offset)
    if start < 0 or start % 4 != 0:
        raise ValueError(f"POINT_OFFSET must be a multiple of 4, got {offset}")
    end = len(items)
    if int(wave_gpus) > 0:
        end = min(end, start + int(wave_gpus))
    elif int(visible) > 0:
        end = min(end, start + int(visible))
    chosen = list(items[start:end])
    if len(chosen) % 4 != 0:
        raise ValueError(
            f"launch slice must contain complete quartets, got {len(chosen)} points"
        )
    seeds = {}
    for seed, role in chosen:
        seeds.setdefault(seed, []).append(role)
    for seed, roles in seeds.items():
        if tuple(roles) != ROLES:
            raise ValueError(f"seed {seed} is not a complete A/B/C/D quartet: {roles}")
    return chosen


def assign_gpus(
    items: Sequence[Tuple[int, str]], gpus: Sequence[str]
) -> List[dict]:
    if len(gpus) < len(items):
        raise ValueError(f"need {len(items)} GPUs, visible {len(gpus)}")
    rows = []
    for index, ((seed, role), gpu) in enumerate(zip(items, gpus)):
        rows.append({"index": index, "gpu": str(gpu), "seed": int(seed), "role": role})
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", default="1")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--wave-gpus", type=int, default=0)
    parser.add_argument("--visible", type=int, default=0)
    parser.add_argument("--gpus", default="")
    args = parser.parse_args(argv)
    items = slice_plan(
        plan(wave_seeds(args.wave)),
        offset=args.offset,
        wave_gpus=args.wave_gpus,
        visible=args.visible,
    )
    gpus = [item for item in str(args.gpus).split(",") if item != ""]
    payload = {
        "wave": args.wave,
        "points": [{"seed": seed, "role": role} for seed, role in items],
    }
    if gpus:
        payload["assignment"] = assign_gpus(items, gpus)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
