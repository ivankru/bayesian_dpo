# -*- coding: utf-8 -*-
"""Recover chosen/rejected lengths for old validation NPZ files.

Uses deterministic tokenization only. Does not load a model and does not
overwrite the original val_examples_*.npz files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--tokenizer-from", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args(argv)


def response_lengths(tokenizer, prompts, responses, *, max_prompt_len=768, max_full_len=1536, use_chat_template=True):
    from utils.metrics.dpo_logps import _apply_chat_template_ids

    lengths = []
    effective_max_prompt_len = min(int(max_prompt_len), int(max_full_len) - 1)
    for prompt, response in zip(prompts, responses):
        if use_chat_template:
            p_ids = _apply_chat_template_ids(tokenizer, prompt)
            if len(p_ids) > effective_max_prompt_len:
                p_ids = p_ids[-effective_max_prompt_len:]
            r_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
            max_resp_len = int(max_full_len) - len(p_ids)
            if len(r_ids) > max_resp_len:
                r_ids = r_ids[:max_resp_len]
            lengths.append(len(r_ids))
        else:
            prompt_ids = tokenizer(prompt, truncation=True, max_length=max_prompt_len)["input_ids"]
            full = tokenizer(prompt + "\n" + response, truncation=True, max_length=max_full_len)["input_ids"]
            start = len(prompt_ids)
            lengths.append(max(0, len(full) - start) if start >= 1 else 0)
    return lengths


def main(argv=None) -> None:
    args = parse_args(argv)
    import numpy as np
    from transformers import AutoTokenizer

    from config.base_config import MAX_FULL_LEN, MAX_PROMPT_LEN, USE_CHAT_TEMPLATE
    from utils.datasets import build_dpo_datasets
    from utils.dpo_sft_splits import load_fixed_splits

    here = os.path.dirname(os.path.abspath(__file__))
    split_path = args.split_file or os.path.join(here, "fixed_split.json")
    splits = load_fixed_splits(split_path)
    run_dir = os.path.abspath(args.run_dir)
    out_dir = os.path.abspath(args.output_dir or os.path.join(run_dir, "recovered_lengths"))
    os.makedirs(out_dir, exist_ok=True)
    tokenizer_from = args.tokenizer_from or run_dir
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_from, trust_remote_code=True)
    _train, val_ds = build_dpo_datasets()
    if len(val_ds) != int(splits["n_val"]):
        raise SystemExit(f"val size {len(val_ds)} != split n_val {splits['n_val']}")

    tok_hash = hashlib.sha256()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = os.path.join(tokenizer_from, name)
        if os.path.isfile(path):
            tok_hash.update(open(path, "rb").read())

    written = []
    for name in sorted(os.listdir(run_dir)):
        if not (name.startswith("val_examples_step") and name.endswith(".npz")):
            continue
        src = os.path.join(run_dir, name)
        payload = np.load(src)
        indices = [int(x) for x in payload["index"].tolist()]
        if name.endswith("_subset512.npz") and indices != list(splits["val_subset"])[: len(indices)]:
            raise SystemExit(f"{name} indices do not match fixed val_subset")
        if name.endswith("_full.npz") and indices != list(range(len(indices))):
            raise SystemExit(f"{name} full indices are not 0..n-1")
        prompts = [val_ds[i]["prompt"] for i in indices]
        chosen = [val_ds[i]["chosen"] for i in indices]
        rejected = [val_ds[i]["rejected"] for i in indices]
        chosen_len = response_lengths(
            tokenizer, prompts, chosen,
            max_prompt_len=MAX_PROMPT_LEN, max_full_len=MAX_FULL_LEN,
            use_chat_template=USE_CHAT_TEMPLATE,
        )
        rejected_len = response_lengths(
            tokenizer, prompts, rejected,
            max_prompt_len=MAX_PROMPT_LEN, max_full_len=MAX_FULL_LEN,
            use_chat_template=USE_CHAT_TEMPLATE,
        )
        dest = os.path.join(out_dir, name.replace("val_examples_", "val_lengths_"))
        if os.path.exists(dest):
            raise SystemExit(f"refusing to overwrite {dest}")
        np.savez_compressed(
            dest,
            index=np.asarray(indices),
            chosen_length=np.asarray(chosen_len),
            rejected_length=np.asarray(rejected_len),
            chosen_length_valid=np.asarray([int(x > 0) for x in chosen_len]),
            rejected_length_valid=np.asarray([int(x > 0) for x in rejected_len]),
        )
        written.append(dest)
        # Original NPZ stays untouched.
        if not os.path.isfile(src):
            raise SystemExit(f"original file disappeared: {src}")
    meta = {
        "run_dir": run_dir,
        "split_file": os.path.abspath(split_path),
        "tokenizer_from": os.path.abspath(tokenizer_from),
        "tokenizer_sha256": tok_hash.hexdigest(),
        "use_chat_template": bool(USE_CHAT_TEMPLATE),
        "max_prompt_len": int(MAX_PROMPT_LEN),
        "max_full_len": int(MAX_FULL_LEN),
        "written": written,
    }
    meta_path = os.path.join(out_dir, "recover_val_lengths.json")
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
        handle.write("\n")
    print(f"wrote {len(written)} length files under {out_dir}")


if __name__ == "__main__":
    main()
