"""GRPO / Dr.GRPO / DAPO policy loss with optional TIS and chunked logprobs."""

from __future__ import annotations

import mlx.core as mx


def chunked_logprobs(
    hidden_states: mx.array,
    lm_head_weight: mx.array,
    target_ids: mx.array,
    chunk_size: int = 512,
) -> mx.array:
    """Compute per-token log-probabilities in chunks to avoid [L, V] memory spikes.

    Args:
        hidden_states: Shape [L, D] hidden representations before the LM head.
        lm_head_weight: Shape [V, D] output projection matrix.
        target_ids: Shape [L] target token indices.
        chunk_size: Sequence chunk length per projection.
    """
    seq_len = hidden_states.shape[0]
    parts: list[mx.array] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        logits = hidden_states[start:end] @ lm_head_weight.T
        # Keep log-softmax reduction in fp32 for RLVR numerical stability.
        logits_f32 = logits.astype(mx.float32)
        log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        targets = target_ids[start:end]
        picked = mx.take_along_axis(log_probs, targets[:, None], axis=-1).squeeze(-1)
        parts.append(picked)
    return mx.concatenate(parts, axis=0)


def rlvr_policy_loss(
    new_logprobs: mx.array,
    old_logprobs: mx.array,
    advantages: mx.array,
    mask: mx.array,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_max_ratio: float | None = 2.0,
    kl_beta: float = 0.0,
    ref_logprobs: mx.array | None = None,
) -> mx.array:
    """Clipped surrogate RLVR loss supporting DAPO asymmetric clipping and TIS."""
    log_ratio = new_logprobs.astype(mx.float32) - old_logprobs.astype(mx.float32)
    ratio = mx.exp(mx.clip(log_ratio, -20.0, 20.0))

    if tis_max_ratio is not None:
        ratio = mx.minimum(ratio, tis_max_ratio)

    adv = advantages.astype(mx.float32)
    clipped_ratio = mx.clip(ratio, 1.0 - clip_low, 1.0 + clip_high)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -mx.minimum(surr1, surr2)

    if kl_beta > 0.0 and ref_logprobs is not None:
        kl_diff = ref_logprobs.astype(mx.float32) - new_logprobs.astype(mx.float32)
        approx_kl = mx.exp(mx.clip(kl_diff, -20.0, 20.0)) - kl_diff - 1.0
        pg_loss = pg_loss + kl_beta * approx_kl

    mask_f32 = mask.astype(mx.float32)
    denom = mx.maximum(mx.sum(mask_f32), 1.0)
    return mx.sum(pg_loss * mask_f32) / denom
