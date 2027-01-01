# -*- coding: utf-8 -*-
"""Compare A/A diagnostic hashes. Does not raise the match tolerance."""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple


STAGES = (
    "before_forward",
    "after_forward",
    "after_backward",
    "after_optimizer",
)


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _index(rows: List[dict]) -> Dict[Tuple[int, str], dict]:
    out = {}
    for row in rows:
        out[(int(row["step"]), str(row["stage"]))] = row
    return out


def _first_mismatch(left, right, prefix: str = "") -> Optional[str]:
    if type(left) != type(right):
        return prefix or "type"
    if isinstance(left, dict):
        keys = sorted(set(left) | set(right))
        for key in keys:
            path = f"{prefix}.{key}" if prefix else str(key)
            found = _first_mismatch(left.get(key), right.get(key), path)
            if found:
                return found
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return prefix or "list_len"
        for index, (a, b) in enumerate(zip(left, right)):
            found = _first_mismatch(a, b, f"{prefix}[{index}]")
            if found:
                return found
        return None
    if left != right:
        return prefix or "value"
    return None


def _scalar_delta(left, right) -> Optional[dict]:
    try:
        a = float(left)
        b = float(right)
    except (TypeError, ValueError):
        return None
    abs_dev = abs(a - b)
    scale = max(abs(a), abs(b), 1e-30)
    return {"left": a, "right": b, "abs": abs_dev, "rel": abs_dev / scale}


def compare(dir_a0: str, dir_a1: str) -> dict:
    left = _index(_read_jsonl(os.path.join(dir_a0, "diag_hashes.jsonl")))
    right = _index(_read_jsonl(os.path.join(dir_a1, "diag_hashes.jsonl")))
    if not left or not right:
        return {
            "ok": False,
            "error": "missing diag_hashes.jsonl; rerun A/A with --diag-level heavy",
        }
    steps = sorted({step for step, _stage in set(left) | set(right)})
    for step in steps:
        for stage in STAGES:
            row_l = left.get((step, stage))
            row_r = right.get((step, stage))
            if row_l is None or row_r is None:
                return {
                    "ok": False,
                    "first_step": step,
                    "first_stage": stage,
                    "reason": "missing diagnostic row",
                }
            payload_l = {k: v for k, v in row_l.items() if k not in ("worker_id", "role")}
            payload_r = {k: v for k, v in row_r.items() if k not in ("worker_id", "role")}
            mismatch = _first_mismatch(payload_l, payload_r)
            if mismatch:
                report = {
                    "ok": False,
                    "first_step": step,
                    "first_stage": stage,
                    "first_field": mismatch,
                    "note": "Do not raise the match tolerance. Find the divergence source.",
                }
                if mismatch == "margin" or mismatch.endswith(".margin"):
                    report["scalar"] = _scalar_delta(row_l.get("margin"), row_r.get("margin"))
                if mismatch == "lr" or mismatch.endswith(".lr"):
                    report["scalar"] = _scalar_delta(row_l.get("lr"), row_r.get("lr"))
                return report
    return {"ok": True, "steps": steps, "stages": list(STAGES)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a0", required=True)
    parser.add_argument("--dir-a1", required=True)
    args = parser.parse_args(argv)
    report = compare(args.dir_a0, args.dir_a1)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
