"""Shared decoding, chunked prefill, and masked-trajectory helpers for MLX rollout/learner."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from metalrl.types import Trajectory


def sample_with_logprob(
    logits: mx.array,
    temperature: float,
    top_p: float,
) -> tuple[mx.array, mx.array]:
    """Sample token IDs from [B, V] logits and return `(token_ids [B], logprobs [B])`."""
    logits_f32 = logits.astype(mx.float32)
    log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)

    if temperature <= 0.0:
        tokens = mx.argmax(logits_f32, axis=-1).astype(mx.int32)
    else:
        scaled = logits_f32 / temperature
        if top_p < 1.0:
            sorted_idx = mx.argsort(-scaled, axis=-1)
            sorted_logits = mx.take_along_axis(scaled, sorted_idx, axis=-1)
            sorted_probs = mx.softmax(sorted_logits, axis=-1)
            cum_probs = mx.cumsum(sorted_probs, axis=-1)
            mask = (cum_probs - sorted_probs) > top_p
            sorted_logits = mx.where(mask, mx.array(-1e9, dtype=mx.float32), sorted_logits)
            sampled_pos = mx.random.categorical(sorted_logits)
            tokens = (
                mx.take_along_axis(sorted_idx, sampled_pos[:, None], axis=-1)
                .squeeze(-1)
                .astype(mx.int32)
            )
        else:
            tokens = mx.random.categorical(scaled).astype(mx.int32)

    picked_lp = mx.take_along_axis(log_probs, tokens[:, None], axis=-1).squeeze(-1)
    return tokens, picked_lp


def prefill_tokens(
    lm: Any,
    token_ids: mx.array,
    cache: Any,
    *,
    prefill_chunk_size: int | None = None,
) -> mx.array:
    """Prefill `[B, L]` tokens into `cache` (optionally in chunks) and return last-token logits."""
    seq_len = int(token_ids.shape[1])
    if seq_len == 0:
        raise ValueError("Cannot prefill an empty token sequence")

    if prefill_chunk_size is None or seq_len <= prefill_chunk_size:
        out = lm(token_ids, cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        return logits[:, -1, :]

    next_logits: mx.array | None = None
    for start in range(0, seq_len, prefill_chunk_size):
        end = min(start + prefill_chunk_size, seq_len)
        out = lm(token_ids[:, start:end], cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        next_logits = logits[:, -1, :]
        # Evaluate cache progression per chunk to bound intermediate activation memory.
        mx.eval(next_logits)
    assert next_logits is not None
    return next_logits


def async_decode_batch(
    lm: Any,
    next_logits: mx.array,
    cache: Any,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    tokenizer: Any,
    eos_token_ids: set[int],
    stop_strings: tuple[str, ...],
) -> tuple[list[list[int]], list[list[float]], list[bool]]:
    """1-step async-pipelined batched decode overlapping GPU forward with CPU stop checks.

    Samples token `t` and immediately enqueues `lm(tokens_t[:, None], cache)` via
    `mx.async_eval` before reading `tokens_t` onto CPU, eliminating per-token sync bubbles.
    """
    bsz = int(next_logits.shape[0])
    comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
    comp_lps: list[list[float]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    recent_text = [""] * bsz

    if max_new_tokens <= 0:
        return comp_tokens, comp_lps, finished

    cur_tokens, cur_lps = sample_with_logprob(next_logits, temperature=temperature, top_p=top_p)
    mx.async_eval(cur_tokens, cur_lps)

    for step_idx in range(max_new_tokens):
        has_next = step_idx + 1 < max_new_tokens
        nxt_tokens: mx.array | None = None
        nxt_lps: mx.array | None = None
        if has_next:
            out = lm(cur_tokens[:, None], cache=cache)
            logits = out.logits if hasattr(out, "logits") else out
            nxt_tokens, nxt_lps = sample_with_logprob(
                logits[:, -1, :], temperature=temperature, top_p=top_p
            )
            mx.async_eval(nxt_tokens, nxt_lps)

        tok_list = cur_tokens.tolist()
        lp_list = cur_lps.tolist()

        all_done = True
        for i in range(bsz):
            if finished[i]:
                continue
            tid = int(tok_list[i])
            comp_tokens[i].append(tid)
            comp_lps[i].append(float(lp_list[i]))
            if tid in eos_token_ids:
                finished[i] = True
                continue
            if stop_strings:
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                recent_text[i] = (recent_text[i] + piece)[-64:].lower()
                if any(s in recent_text[i] for s in stop_strings):
                    finished[i] = True
                    continue
            all_done = False

        if all_done or not has_next:
            break
        assert nxt_tokens is not None and nxt_lps is not None
        cur_tokens, cur_lps = nxt_tokens, nxt_lps

    return comp_tokens, comp_lps, finished


def slice_trajectory_for_training(
    traj: Trajectory,
    max_train_seq_len: int | None = None,
) -> tuple[list[int], list[float], list[float] | None, int]:
    """Return `(comp_tokens, old_lps, loss_mask_or_None, trainable_count)` respecting seq cap.

    When `max_train_seq_len` is set and `len(prompt) + len(completion) > max_train_seq_len`,
    trims the tail of `completion_tokens`, `old_logprobs`, and `loss_mask` so the full
    teacher-forcing input fits within `max_train_seq_len` while preserving exact token alignment.
    """
    comp_tokens = traj.completion_tokens
    old_lps = traj.old_logprobs
    loss_mask = traj.loss_mask

    if max_train_seq_len is not None:
        max_comp = max_train_seq_len - len(traj.prompt_tokens)
        if max_comp <= 0:
            return [], [], [] if loss_mask is not None else None, 0
        if len(comp_tokens) > max_comp:
            comp_tokens = comp_tokens[:max_comp]
            old_lps = old_lps[:max_comp]
            if loss_mask is not None:
                loss_mask = loss_mask[:max_comp]

    if loss_mask is None:
        trainable = len(comp_tokens)
    else:
        trainable = sum(1 for m in loss_mask if m > 0.0)
    return comp_tokens, old_lps, loss_mask, trainable
