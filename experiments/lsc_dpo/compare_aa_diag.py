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


def _status(run_dir: str) -> str:
    path = os.path.join(run_dir, "train.log")
    if not os.path.isfile(path):
        return "missing"
    text = open(path, encoding="utf-8").read()
    if "Run status: SUCCESS" in text:
        return "success"
    if "Run status: FAIL" in text or "Traceback" in text:
        return "failed"
    return "incomplete"


def _expected_steps(run_dir: str, fallback: int = 20) -> int:
    cfg_path = os.path.join(run_dir, "config.json")
    if os.path.isfile(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        stop = int(cfg.get("stop_after_steps") or 0)
        if stop > 0:
            return stop
        if int(cfg.get("max_steps") or 0) > 0:
            return int(cfg["max_steps"])
    return int(fallback)


def compare(dir_a0: str, dir_a1: str, expected_steps: Optional[int] = None) -> dict:
    for label, path in (("A0", dir_a0), ("A1", dir_a1)):
        status = _status(path)
        if status != "success":
            left_rows = _read_jsonl(os.path.join(dir_a0, "diag_hashes.jsonl"))
            right_rows = _read_jsonl(os.path.join(dir_a1, "diag_hashes.jsonl"))
            return {
                "ok": False,
                "error": f"{label} status={status}",
                "partial_steps_a0": sorted({int(row["step"]) for row in left_rows}),
                "partial_steps_a1": sorted({int(row["step"]) for row in right_rows}),
            }
    left_rows = _read_jsonl(os.path.join(dir_a0, "diag_hashes.jsonl"))
    right_rows = _read_jsonl(os.path.join(dir_a1, "diag_hashes.jsonl"))
    left = _index(left_rows)
    right = _index(right_rows)
    if len(left) != len(left_rows) or len(right) != len(right_rows):
        return {"ok": False, "error": "duplicate diagnostic rows"}
    if not left or not right:
        return {
            "ok": False,
            "error": "missing diag_hashes.jsonl; rerun A/A with --diag-level heavy",
        }
    want = int(expected_steps or _expected_steps(dir_a0))
    steps = sorted({step for step, _stage in set(left) | set(right)})
    if steps != list(range(1, want + 1)):
        return {
            "ok": False,
            "error": f"expected steps 1..{want}, got {steps}",
            "first_step": steps[0] if steps else None,
        }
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
    parser.add_argument("--expected-steps", type=int, default=None)
    args = parser.parse_args(argv)
    report = compare(args.dir_a0, args.dir_a1, expected_steps=args.expected_steps)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
