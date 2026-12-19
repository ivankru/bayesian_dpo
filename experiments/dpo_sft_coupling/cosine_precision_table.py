# -*- coding: utf-8 -*-
"""Compare old FP32 cosine with FP64 diagnostic cosine. CPU only."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch

from utils.dpo_sft_grads import cosine, old_fp32_cosine


def reference_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.detach().reshape(-1).double()
    bb = b.detach().reshape(-1).double()
    dot = float(torch.dot(aa, bb))
    na = float(torch.dot(aa, aa).sqrt())
    nb = float(torch.dot(bb, bb).sqrt())
    return dot / (na * nb)


def main() -> None:
    print("vector_size\tscale\told_fp32\tnew_fp64\treference\tabs_error")
    torch.manual_seed(0)
    cases = [
        (4096, 1.0),
        (1_000_000, 1e-4),
        (1_000_000, 1e-10),
        (33_000_000, 1e-4),
    ]
    reproduced = False
    for n, scale in cases:
        a = torch.randn(n, dtype=torch.float32) * scale
        old = old_fp32_cosine(a, a)
        new = cosine(a, a)
        ref = reference_cosine(a, a)
        err = abs(new - ref)
        print(f"{n}\t{scale:g}\t{old:.16g}\t{new:.16g}\t{ref:.16g}\t{err:.3e}")
        if old > 1.0:
            reproduced = True
        b = a + torch.randn_like(a) * (scale * 1e-3)
        old_b = old_fp32_cosine(a, b)
        new_b = cosine(a, b)
        ref_b = reference_cosine(a, b)
        print(f"{n}\t{scale:g}\t{old_b:.16g}\t{new_b:.16g}\t{ref_b:.16g}\t{abs(new_b - ref_b):.3e}")
    print(f"reproduced_fp32_cosine_above_one={int(reproduced)}")


if __name__ == "__main__":
    main()
