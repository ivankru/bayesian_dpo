# -*- coding: utf-8 -*-
"""
Monte Carlo estimate of forward KL(π_θ || π_ref) from samples y ~ π_θ(·|x).

Mean log-ratio E_{x~D, y~π_θ(·|x)}[ log π_θ(y|x) - log π_ref(y|x) ] where D is a prompt draw
from val (distinct from the preference dataset distribution). With enough samples this is an
unbiased-in-y estimate of ∫ π_θ(y|x) log(π_θ(y|x)/π_ref(y|x)) dy per x, averaged over prompts —
i.e. policy-based sample MC, not fixed chosen/rejected strings from data.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm

from .dpo_logps import get_logps, sum_response_logprobs

KL_ESTIMATOR_VERSION = "mc_full_policy_v2"


def _effective_tokenizer_cap(tokenizer) -> int:
    """Upper bound on length for tokenizer truncation; not tied to MAX_PROMPT_LEN in config."""
    cap = getattr(tokenizer, "model_max_length", None)
    if cap is None or cap <= 0 or cap > 1_000_000:
        cap = 8192
    return int(min(cap, 8192))


def get_logps_generated(
    model,
    tokenizer,
    prompts: List[str],
    responses: List[str],
    device: str,
    use_chat_template: bool = False,
    precision: str = "fp32",
) -> torch.Tensor:
    """Backward-compatible helper for callers importing this symbol from utils.metrics."""
    cap = _effective_tokenizer_cap(tokenizer)
    return get_logps(
        model,
        tokenizer,
        prompts,
        responses,
        device,
        max_prompt_len=cap,
        max_full_len=cap,
        use_chat_template=use_chat_template,
        precision=precision,
    )


def generated_response_mask(
    suffix_ids: torch.Tensor,
    *,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
) -> torch.Tensor:
    """True on response tokens through the first EOS, inclusive.

    Padding after that EOS is excluded. This stays correct when
    ``pad_token_id == eos_token_id``: only the first EOS is a real token.
    If the row never emits EOS, every non-pad suffix token is kept.
    """
    batch, length = suffix_ids.shape
    mask = torch.zeros((batch, length), dtype=torch.bool, device=suffix_ids.device)
    for i in range(batch):
        ended = False
        for t in range(length):
            if ended:
                break
            token = int(suffix_ids[i, t].item())
            is_eos = eos_token_id is not None and token == int(eos_token_id)
            is_pad = pad_token_id is not None and token == int(pad_token_id)
            if is_eos:
                mask[i, t] = True
                ended = True
                continue
            if is_pad:
                break
            mask[i, t] = True
    return mask


def full_distribution_generate_kwargs(
    tokenizer,
    *,
    max_new_tokens: int,
    num_return_sequences: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Dict:
    """Generation kwargs that sample from the policy, not from a truncated config.

    ``top_p=1.0`` is passed explicitly. Qwen generation_config otherwise keeps
    top_p=0.8 when the caller omits the argument.
    """
    if temperature is None or float(temperature) <= 0:
        raise ValueError("full-distribution KL generation requires temperature > 0")
    return {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "num_return_sequences": int(num_return_sequences),
        "do_sample": True,
        "temperature": float(temperature),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "repetition_penalty": 1.0,
        "min_p": None,
        "typical_p": 1.0,
        "epsilon_cutoff": 0.0,
        "eta_cutoff": 0.0,
        "no_repeat_ngram_size": 0,
        "encoder_no_repeat_ngram_size": 0,
        "bad_words_ids": None,
        "suppress_tokens": None,
        "begin_suppress_tokens": None,
        "forced_bos_token_id": None,
        "forced_eos_token_id": None,
        "renormalize_logits": False,
        "remove_invalid_values": False,
    }


def _sum_logprobs_on_generated_suffix(
    model,
    seq_ids: torch.Tensor,
    seq_attn: torch.Tensor,
    *,
    suffix_start: int,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
    precision: str = "fp32",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sum log p(y_t | x, y_<t) over the generated suffix through the first EOS.
    Returns:
      - seq_logp: [B] total log-prob on the counted suffix
      - tok_count: [B] counted tokens in the suffix
    """
    out = model(input_ids=seq_ids, attention_mask=seq_attn)
    logits = out.logits
    suffix = seq_ids[:, suffix_start:]
    if suffix.numel() == 0:
        bsz = seq_ids.size(0)
        z = torch.zeros(bsz, device=seq_ids.device, dtype=torch.float32)
        return z, z.to(torch.long)

    valid = generated_response_mask(
        suffix, eos_token_id=eos_token_id, pad_token_id=pad_token_id
    )
    seq_logp = []
    tok_count = []
    for i in range(seq_ids.size(0)):
        count = int(valid[i].sum().item())
        if count <= 0:
            seq_logp.append(logits.new_zeros((), dtype=torch.float32))
            tok_count.append(0)
            continue
        # Counted tokens are a prefix of the suffix, including the first EOS.
        eff = suffix_start + count
        seq_logp.append(
            sum_response_logprobs(
                logits[i],
                seq_ids[i],
                suffix_start,
                eff,
                precision=precision,
            ).float()
        )
        tok_count.append(count)
    return torch.stack(seq_logp, dim=0), torch.tensor(tok_count, device=seq_ids.device, dtype=torch.long)


def _build_full_attention_mask(
    base_attention_mask: torch.Tensor,
    generated: torch.Tensor,
    suffix_start: int,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
) -> torch.Tensor:
    """Attention is on for the prompt and for response tokens through the first EOS."""
    b = base_attention_mask.size(0)
    bk = generated.size(0)
    k = bk // b
    tin = base_attention_mask.size(1)
    tout = generated.size(1)
    rep = base_attention_mask.repeat_interleave(k, dim=0)
    tail = torch.zeros((bk, max(0, tout - tin)), dtype=rep.dtype, device=rep.device)
    if tout > suffix_start:
        valid = generated_response_mask(
            generated[:, suffix_start:],
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        tail[:, : valid.size(1)] = valid.to(dtype=rep.dtype)
    return torch.cat([rep, tail], dim=1)


def estimate_val_kl_mc(
    policy_model,
    ref_model,
    tokenizer,
    val_prompts: Sequence[str],
    device: str,
    num_samples_per_prompt: int = 4,
    max_new_tokens: int = 128,
    top_k: int = 0,
    top_p: float = 1.0,
    temperature: float = 1.0,
    use_chat_template: bool = False,
    prompt_batch_size: int = 6,
    logp_score_batch_size: int = 16,
    show_progress: bool = True,
    precision: str = "fp32",
    log_fn=None,
) -> Dict[str, float]:
    """
    MC estimate of forward KL(π_θ || π_ref). Returns dict:

    - ``per_seq``: mean log-ratio per sequence.
    - ``per_token``: length-normalized KL.
    - ``total_seqs`` / ``total_tokens``: scored counts.
    - generation parameters and ``kl_estimator_version``.
    """
    if num_samples_per_prompt < 1:
        raise ValueError(f"num_samples_per_prompt must be >= 1, got {num_samples_per_prompt}")
    if prompt_batch_size < 1 or logp_score_batch_size < 1:
        raise ValueError("prompt_batch_size and logp_score_batch_size must be >= 1")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts_list: List[str] = (
        list(val_prompts) if not isinstance(val_prompts, list) else val_prompts
    )
    cap_enc = _effective_tokenizer_cap(tokenizer)

    gen_kwargs = full_distribution_generate_kwargs(
        tokenizer,
        max_new_tokens=max_new_tokens,
        num_return_sequences=num_samples_per_prompt,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    message = "KL_MC generation " + " ".join(
        f"{key}={gen_kwargs[key]}"
        for key in (
            "do_sample",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "min_p",
            "typical_p",
            "no_repeat_ngram_size",
            "max_new_tokens",
        )
    )
    if log_fn is not None:
        log_fn(message)
    else:
        print(message, flush=True)

    total_log_ratio = 0.0
    total_count = 0
    total_resp_tokens = 0

    saved_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    policy_model.eval()
    ref_model.eval()

    try:
        outer = range(0, len(prompts_list), prompt_batch_size)
        if show_progress:
            outer = tqdm(
                outer,
                desc="val KL_MC (generate+logp)",
                leave=False,
                total=(len(prompts_list) + prompt_batch_size - 1) // prompt_batch_size,
            )

        with torch.no_grad():
            for start in outer:
                batch_prompts = prompts_list[start : start + prompt_batch_size]

                if use_chat_template:
                    texts = []
                    for p in batch_prompts:
                        t = tokenizer.apply_chat_template(
                            [{"role": "user", "content": p}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        texts.append(t)
                    inputs = tokenizer(
                        texts,
                        padding=True,
                        return_tensors="pt",
                        truncation=True,
                        max_length=cap_enc,
                    )
                else:
                    inputs = tokenizer(
                        batch_prompts,
                        padding=True,
                        return_tensors="pt",
                        truncation=True,
                        max_length=cap_enc,
                    )

                inputs = {k: v.to(device) for k, v in inputs.items()}

                generated = policy_model.generate(**inputs, **gen_kwargs)
                in_len = inputs["input_ids"].shape[1]
                b_times_k = generated.shape[0]
                full_attn = _build_full_attention_mask(
                    inputs["attention_mask"],
                    generated,
                    in_len,
                    tokenizer.eos_token_id,
                    tokenizer.pad_token_id,
                )

                for sub in range(0, b_times_k, logp_score_batch_size):
                    sub_end = min(sub + logp_score_batch_size, b_times_k)
                    gen_sub = generated[sub:sub_end]
                    attn_sub = full_attn[sub:sub_end]

                    log_pi, tok_pi = _sum_logprobs_on_generated_suffix(
                        policy_model,
                        gen_sub,
                        attn_sub,
                        suffix_start=in_len,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        precision=precision,
                    )
                    log_ref, tok_ref = _sum_logprobs_on_generated_suffix(
                        ref_model,
                        gen_sub,
                        attn_sub,
                        suffix_start=in_len,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        precision=precision,
                    )

                    if not torch.equal(tok_pi, tok_ref):
                        raise RuntimeError(
                            "KL_MC token-count mismatch between policy/ref scoring"
                        )

                    ratio = (log_pi.float() - log_ref.float())
                    total_log_ratio += float(ratio.sum().item())
                    total_count += int(gen_sub.size(0))
                    total_resp_tokens += int(tok_pi.sum().item())

    finally:
        tokenizer.padding_side = saved_padding_side

    n_seqs = max(1, total_count)
    n_tok = max(1, total_resp_tokens)
    per_seq = total_log_ratio / n_seqs
    per_token = total_log_ratio / n_tok
    return {
        "per_seq": float(per_seq),
        "per_token": float(per_token),
        "total_seqs": float(total_count),
        "total_tokens": float(total_resp_tokens),
        "kl_per_token": float(per_token),
        "kl_per_sequence": float(per_seq),
        "kl_total_tokens": float(total_resp_tokens),
        "kl_total_sequences": float(total_count),
        "kl_generation_temperature": float(temperature),
        "kl_generation_top_k": int(top_k),
        "kl_generation_top_p": float(top_p),
        "kl_estimator_version": KL_ESTIMATOR_VERSION,
    }
