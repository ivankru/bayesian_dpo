# -*- coding: utf-8 -*-
"""
DPO metrics and helpers: get_logps, eval_pairwise_accuracy, eval_pairwise_nll.
"""
from typing import List, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

LOGPROB_PRECISIONS = ("fp32", "legacy")


def _apply_chat_template_ids(tokenizer, user_content: str) -> List[int]:
    """Qwen-Instruct chat prefix up to assistant generation start (includes assistant header)."""
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if isinstance(out, dict):
        out = out["input_ids"]
    return list(out)


def _check_precision(precision: str) -> str:
    if precision not in LOGPROB_PRECISIONS:
        raise ValueError(f"precision must be one of {LOGPROB_PRECISIONS}, got {precision!r}")
    return precision


def response_token_logprobs(
    logits_row: torch.Tensor,
    token_id: torch.Tensor,
    *,
    precision: str = "fp32",
) -> torch.Tensor:
    """Log-probability of one token. fp32 does log_softmax in float32."""
    precision = _check_precision(precision)
    row = logits_row.float() if precision == "fp32" else logits_row
    return torch.log_softmax(row, dim=-1).gather(-1, token_id.view(1)).squeeze(-1)


def sum_response_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    start: int,
    eff: int,
    *,
    precision: str = "fp32",
    chunk_size: int = 64,
) -> torch.Tensor:
    """Sum response-token log-probs.

    ``fp32`` runs log_softmax on float32 chunks of the response, not on a full
    batch-by-vocab copy of the sequence. The returned scalar is float32.
    ``legacy`` keeps the previous dtype through log_softmax and ``sum()``.
    """
    precision = _check_precision(precision)
    if start < 1 or start >= eff:
        zero = logits.new_zeros((), dtype=torch.float32 if precision == "fp32" else logits.dtype)
        return zero
    pieces = []
    for left in range(start, eff, int(chunk_size)):
        right = min(eff, left + int(chunk_size))
        rows = logits[left - 1 : right - 1]
        ids = input_ids[left:right]
        if precision == "fp32":
            rows = rows.float()
        logprobs = torch.log_softmax(rows, dim=-1)
        token_lp = logprobs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        pieces.append(token_lp)
    token_lp = torch.cat(pieces, dim=0)
    if precision == "fp32":
        return token_lp.sum(dtype=torch.float32)
    return token_lp.sum()


def get_logps(
    model,
    tokenizer,
    prompts: List[str],
    responses: List[str],
    device: str,
    max_prompt_len: int = 768,
    max_full_len: int = 1024,
    use_chat_template: bool = False,
    return_lengths: bool = False,
    precision: str = "legacy",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    log p(response | prompt) = sum of token log-probs on the response.

    If return_lengths=True, also return the number of response tokens over
    exactly the same suffix used in the log-probability sum.

    use_chat_template=False: legacy plain ``prompt + "\\n" + response`` and prefix length
    from a separate prompt tokenization (no chat template).

    use_chat_template=True (Qwen2.5-Instruct, etc.): prefix via ``apply_chat_template`` for one
    user turn (serialized prompt string), then assistant response tokens
    with add_special_tokens=False to preserve BPE boundaries. Log-probs sum
    only over the response suffix, not the chat prefix.

    precision="fp32" accumulates the sum in float32. precision="legacy" keeps
    the previous dtype, including bfloat16 summation. The default stays
    ``legacy`` so callers that omit the argument keep the previous numbers.
    The DPO+SFT pilot passes ``fp32`` explicitly.
    """
    precision = _check_precision(precision)
    out_dtype = torch.float32 if precision == "fp32" else None

    if not use_chat_template:
        prompt_batch = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
            return_tensors="pt",
        ).to(device)

        prompt_input_ids = prompt_batch["input_ids"]
        prompt_lengths = (prompt_input_ids != tokenizer.pad_token_id).sum(dim=1)

        full_texts = [p + "\n" + r for p, r in zip(prompts, responses)]
        full_batch = tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=max_full_len,
            return_tensors="pt",
        ).to(device)

        outputs = model(**full_batch)
        logits = outputs.logits

        input_ids = full_batch["input_ids"]
        attention_mask = full_batch["attention_mask"]
        B, T = input_ids.shape

        logp_list = []
        length_list = []
        for i in range(B):
            pl = prompt_lengths[i].item()
            start = pl
            eff = int(attention_mask[i].sum().item())
            logp_list.append(
                sum_response_logprobs(
                    logits[i], input_ids[i], start, eff, precision=precision
                )
            )
            if start < 1 or start >= eff:
                length_list.append(0)
            else:
                length_list.append(int(input_ids[i, start:eff].numel()))

        logps = torch.stack(logp_list, dim=0)
        if out_dtype is not None:
            logps = logps.to(dtype=out_dtype)
        if return_lengths:
            return logps, torch.as_tensor(length_list, dtype=torch.long, device=device)
        return logps

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    # max_prompt_len must leave room for at least one response token; else long prompts
    # yield an empty response suffix and log p = 0 (gradients and metrics silently vanish).
    effective_max_prompt_len = min(int(max_prompt_len), int(max_full_len) - 1)
    if effective_max_prompt_len < 1:
        raise ValueError(
            f"max_full_len={max_full_len} too small for max_prompt_len={max_prompt_len}: "
            "no room left for a response."
        )

    batch_input_ids: List[List[int]] = []
    batch_prefix_lens: List[int] = []

    for p, r in zip(prompts, responses):
        p_ids = _apply_chat_template_ids(tokenizer, p)
        # Truncate prompt from the *left*, keep chat-template tail (…<|im_start|>assistant\n):
        # the prefix tail defines the response-conditioning context; do not drop it.
        if len(p_ids) > effective_max_prompt_len:
            p_ids = p_ids[-effective_max_prompt_len:]

        r_ids = tokenizer(r, add_special_tokens=False)["input_ids"]
        max_resp_len = int(max_full_len) - len(p_ids)
        # effective_max_prompt_len <= max_full_len - 1, so max_resp_len >= 1 always.
        if len(r_ids) > max_resp_len:
            r_ids = r_ids[:max_resp_len]

        full = p_ids + r_ids
        pl = len(p_ids)
        batch_input_ids.append(full)
        batch_prefix_lens.append(pl)

    max_t = max(len(x) for x in batch_input_ids)
    B = len(batch_input_ids)
    input_ids = torch.full((B, max_t), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_t), dtype=torch.long, device=device)
    for i, ids in enumerate(batch_input_ids):
        Lloc = len(ids)
        input_ids[i, :Lloc] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[i, :Lloc] = 1

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits

    logp_list = []
    length_list = []
    for i in range(B):
        eff = int(attention_mask[i].sum().item())
        start = batch_prefix_lens[i]
        start = min(start, eff)
        logp_list.append(
            sum_response_logprobs(
                logits[i], input_ids[i], start, eff, precision=precision
            )
        )
        if start < 1 or start >= eff:
            length_list.append(0)
        else:
            length_list.append(int(input_ids[i, start:eff].numel()))

    logps = torch.stack(logp_list, dim=0)
    if out_dtype is not None:
        logps = logps.to(dtype=out_dtype)
    if return_lengths:
        return logps, torch.as_tensor(length_list, dtype=torch.long, device=device)
    return logps


def eval_pairwise_accuracy(
    val_loader,
    tokenizer,
    policy_model,
    device: str,
    max_prompt_len: int = 768,
    max_full_len: int = 1024,
    use_chat_template: bool = False,
    desc: Optional[str] = None,
    precision: str = "legacy",
):
    """Fraction of pairs where the model prefers chosen over rejected."""
    policy_model.eval()
    correct = 0
    total = 0
    loader = tqdm(val_loader, desc=desc or "pairwise acc", leave=False) if desc else val_loader
    with torch.no_grad():
        for batch in loader:
            prompts = batch["prompt"]
            chosen = batch["chosen"]
            rejected = batch["rejected"]

            s_c = get_logps(
                policy_model,
                tokenizer,
                prompts,
                chosen,
                device,
                max_prompt_len,
                max_full_len,
                use_chat_template=use_chat_template,
                precision=precision,
            )
            s_r = get_logps(
                policy_model,
                tokenizer,
                prompts,
                rejected,
                device,
                max_prompt_len,
                max_full_len,
                use_chat_template=use_chat_template,
                precision=precision,
            )

            preds = s_c > s_r
            correct += preds.sum().item()
            total += preds.numel()
    return correct / max(1, total)


def eval_pairwise_nll(
    val_loader,
    tokenizer,
    policy_model,
    device: str,
    beta: float = 1.0,
    max_prompt_len: int = 768,
    max_full_len: int = 1024,
    use_chat_template: bool = False,
    desc: Optional[str] = None,
    precision: str = "legacy",
    nll_impl: str = "legacy",
):
    """Pairwise NLL over all samples (chosen vs rejected). Aggregate as sum(NLL) / num samples, not per-batch mean.

    ``nll_impl="legacy"`` keeps ``-log(sigmoid(diff)+1e-12)``.
    ``nll_impl="exact"`` uses ``softplus(-diff)``.
    The default stays legacy so older callers keep the previous number.
    """
    if nll_impl not in ("legacy", "exact"):
        raise ValueError(f"nll_impl must be legacy or exact, got {nll_impl!r}")
    policy_model.eval()
    total_nll = 0.0
    total_count = 0
    loader = tqdm(val_loader, desc=desc or "pairwise NLL", leave=False) if desc else val_loader
    with torch.no_grad():
        for batch in loader:
            prompts = batch["prompt"]
            chosen = batch["chosen"]
            rejected = batch["rejected"]

            s_c = get_logps(
                policy_model,
                tokenizer,
                prompts,
                chosen,
                device,
                max_prompt_len,
                max_full_len,
                use_chat_template=use_chat_template,
                precision=precision,
            )
            s_r = get_logps(
                policy_model,
                tokenizer,
                prompts,
                rejected,
                device,
                max_prompt_len,
                max_full_len,
                use_chat_template=use_chat_template,
                precision=precision,
            )

            diff = beta * (s_c - s_r)
            if nll_impl == "exact":
                nll = F.softplus(-diff.float())
            else:
                q = torch.sigmoid(diff)
                nll = -torch.log(q + 1e-12)
            total_nll += nll.sum().item()
            total_count += nll.numel()
    return total_nll / max(1, total_count)
