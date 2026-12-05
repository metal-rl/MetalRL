"""Shared decoding, chunked prefill, and masked-trajectory helpers for MLX rollout/learner."""

from __future__ import annotations

from collections.abc import Sequence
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


def can_merge_caches(caches: Sequence[Any]) -> bool:
    """Return True if a list of per-sequence caches supports `merge`, `extract`, and `filter`."""
    if not caches or any(not isinstance(c, list) or not c for c in caches):
        return False
    n_layers = len(caches[0])
    if any(len(c) != n_layers for c in caches):
        return False
    return all(
        hasattr(layer_c, "merge") and hasattr(layer_c, "extract") and hasattr(layer_c, "filter")
        for layer_c in caches[0]
    )


def merge_layer_caches(caches: Sequence[list[Any]]) -> list[Any]:
    """Merge `B` per-sequence layer cache lists into a single batched cache list."""
    n_layers = len(caches[0])
    return [
        caches[0][layer].merge([c[layer] for c in caches])
        for layer in range(n_layers)
    ]


def filter_layer_caches(batch_cache: list[Any], keep_indices: mx.array) -> None:
    """In-place drop finished batch rows from a batched cache list."""
    for layer_c in batch_cache:
        layer_c.filter(keep_indices)


def async_decode_batch_shrinking(
    lm: Any,
    next_logits: mx.array,
    batch_cache: list[Any],
    *,
    max_new_tokens_per_item: Sequence[int],
    temperature: float,
    top_p: float,
    tokenizer: Any,
    eos_token_ids: set[int],
    stop_strings: tuple[str, ...],
) -> tuple[list[list[int]], list[list[float]], list[bool]]:
    """1-step async-pipelined batched decode with dynamic shrinking via `cache.filter`.

    Finished sequences are immediately removed from `batch_cache` so remaining stragglers
    run without wasting compute on completed rows.
    """
    bsz = int(next_logits.shape[0])
    out_tokens: list[list[int]] = [[] for _ in range(bsz)]
    out_lps: list[list[float]] = [[] for _ in range(bsz)]
    out_finished = [False] * bsz

    live_indices = [i for i in range(bsz) if max_new_tokens_per_item[i] > 0]
    if not live_indices:
        return out_tokens, out_lps, out_finished

    if len(live_indices) < bsz:
        keep_arr = mx.array(live_indices, dtype=mx.int32)
        filter_layer_caches(batch_cache, keep_arr)
        next_logits = next_logits[keep_arr]

    live_recent = [""] * len(live_indices)
    max_steps = max(max_new_tokens_per_item[i] for i in live_indices)

    cur_tokens, cur_lps = sample_with_logprob(next_logits, temperature=temperature, top_p=top_p)
    mx.async_eval(cur_tokens, cur_lps)

    for _ in range(max_steps):
        if not live_indices:
            break
        any_more = any(
            len(out_tokens[orig_i]) + 1 < max_new_tokens_per_item[orig_i]
            for orig_i in live_indices
        )
        nxt_tokens: mx.array | None = None
        nxt_lps: mx.array | None = None
        if any_more:
            out = lm(cur_tokens[:, None], cache=batch_cache)
            logits = out.logits if hasattr(out, "logits") else out
            nxt_tokens, nxt_lps = sample_with_logprob(
                logits[:, -1, :], temperature=temperature, top_p=top_p
            )
            mx.async_eval(nxt_tokens, nxt_lps)

        tok_list = cur_tokens.tolist()
        lp_list = cur_lps.tolist()

        keep_pos: list[int] = []
        for pos, orig_i in enumerate(live_indices):
            tid = int(tok_list[pos])
            out_tokens[orig_i].append(tid)
            out_lps[orig_i].append(float(lp_list[pos]))

            done_now = False
            if tid in eos_token_ids:
                out_finished[orig_i] = True
                done_now = True
            elif stop_strings:
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                live_recent[pos] = (live_recent[pos] + piece)[-64:].lower()
                if any(s in live_recent[pos] for s in stop_strings):
                    out_finished[orig_i] = True
                    done_now = True
            if not done_now and len(out_tokens[orig_i]) >= max_new_tokens_per_item[orig_i]:
                done_now = True

            if not done_now:
                keep_pos.append(pos)

        if not keep_pos or not any_more:
            break

        assert nxt_tokens is not None and nxt_lps is not None
        if len(keep_pos) < len(live_indices):
            keep_arr = mx.array(keep_pos, dtype=mx.int32)
            filter_layer_caches(batch_cache, keep_arr)
            nxt_tokens = nxt_tokens[keep_arr]
            nxt_lps = nxt_lps[keep_arr]
            live_indices = [live_indices[p] for p in keep_pos]
            live_recent = [live_recent[p] for p in keep_pos]

        cur_tokens, cur_lps = nxt_tokens, nxt_lps

    return out_tokens, out_lps, out_finished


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
