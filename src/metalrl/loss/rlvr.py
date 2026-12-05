"""GRPO / Dr.GRPO / DAPO policy loss with optional TIS and checkpointed chunked logprobs."""

from __future__ import annotations

import mlx.core as mx


def _chunk_logprob_step(
    h_chunk: mx.array,
    lm_head_weight: mx.array,
    targets: mx.array,
    softcap: float | None,
    unpadded_vocab_size: int | None,
    promote_head_f32: bool,
) -> mx.array:
    if promote_head_f32:
        logits_f32 = h_chunk.astype(mx.float32) @ lm_head_weight.astype(mx.float32).T
    else:
        logits_f32 = (h_chunk @ lm_head_weight.T).astype(mx.float32)

    if softcap is not None and softcap > 0.0:
        logits_f32 = mx.tanh(logits_f32 / softcap) * softcap

    if unpadded_vocab_size is not None and logits_f32.shape[-1] > unpadded_vocab_size:
        logits_f32 = logits_f32[..., :unpadded_vocab_size]

    log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
    idx = mx.stop_gradient(targets[:, None])
    return mx.take_along_axis(log_probs, idx, axis=-1).squeeze(-1)


def chunked_logprobs(
    hidden_states: mx.array,
    lm_head_weight: mx.array,
    target_ids: mx.array,
    chunk_size: int = 512,
    *,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    promote_head_f32: bool = False,
    checkpoint: bool = True,
) -> mx.array:
    """Compute per-token log-probabilities in chunks with O(chunk * V) backward peak memory.

    When `checkpoint=True` (default), each chunk projection is wrapped in `mx.checkpoint`
    so the backward pass recomputes `[chunk, V]` logits one chunk at a time instead of
    retaining the full `[L, V]` FP32 logits graph in memory.

    Args:
        hidden_states: Shape [L, D] hidden representations before the LM head.
        lm_head_weight: Shape [V, D] output projection matrix.
        target_ids: Shape [L] target token indices.
        chunk_size: Sequence chunk length per projection.
        softcap: Optional logit softcapping (`tanh(x / cap) * cap`, e.g. 30.0 for Inkling-2).
        unpadded_vocab_size: Optional unpadded vocabulary slice before log-softmax.
        promote_head_f32: Promote hidden states and LM head to FP32 before matmul.
        checkpoint: Wrap each chunk in `mx.checkpoint` to bound backward VRAM to O(chunk * V).
    """
    seq_len = hidden_states.shape[0]
    if seq_len == 0:
        return mx.zeros((0,), dtype=mx.float32)

    def _fn(h: mx.array, w: mx.array, t: mx.array) -> mx.array:
        return _chunk_logprob_step(h, w, t, softcap, unpadded_vocab_size, promote_head_f32)

    step_fn = mx.checkpoint(_fn) if checkpoint else _fn

    parts: list[mx.array] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        picked = step_fn(hidden_states[start:end], lm_head_weight, target_ids[start:end])
        parts.append(picked)
    return mx.concatenate(parts, axis=0)


def rlvr_policy_loss_with_metrics(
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
) -> tuple[mx.array, dict[str, mx.array]]:
    """Clipped surrogate RLVR loss returning `(scalar_loss, diagnostics_dict)`."""
    log_ratio = new_logprobs.astype(mx.float32) - old_logprobs.astype(mx.float32)
    raw_ratio = mx.exp(mx.clip(log_ratio, -20.0, 20.0))

    if tis_max_ratio is not None:
        tis_clipped = raw_ratio > tis_max_ratio
        ratio = mx.minimum(raw_ratio, tis_max_ratio)
    else:
        tis_clipped = mx.zeros_like(raw_ratio, dtype=mx.bool_)
        ratio = raw_ratio

    adv = advantages.astype(mx.float32)
    low_bound = 1.0 - clip_low
    high_bound = 1.0 + clip_high
    clipped_ratio = mx.clip(ratio, low_bound, high_bound)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -mx.minimum(surr1, surr2)

    # Active clipping occurs when the clipped surrogate actually binds the minimum.
    is_clipped = ((adv > 0.0) & (ratio > high_bound)) | ((adv < 0.0) & (ratio < low_bound))

    # Diagnostic KL between current policy and rollout policy (Schulman k3 estimator).
    neg_log_ratio = mx.clip(-log_ratio, -20.0, 20.0)
    policy_kl = mx.exp(neg_log_ratio) - neg_log_ratio - 1.0

    if kl_beta > 0.0 and ref_logprobs is not None:
        kl_diff = ref_logprobs.astype(mx.float32) - new_logprobs.astype(mx.float32)
        approx_kl = mx.exp(mx.clip(kl_diff, -20.0, 20.0)) - kl_diff - 1.0
        pg_loss = pg_loss + kl_beta * approx_kl
    else:
        approx_kl = policy_kl

    mask_f32 = mask.astype(mx.float32)
    denom = mx.maximum(mx.sum(mask_f32), 1.0)
    loss = mx.sum(pg_loss * mask_f32) / denom

    metrics = {
        "clip_frac": mx.sum(is_clipped.astype(mx.float32) * mask_f32) / denom,
        "tis_clip_frac": mx.sum(tis_clipped.astype(mx.float32) * mask_f32) / denom,
        "ratio_mean": mx.sum(ratio * mask_f32) / denom,
        "ratio_max": mx.max(mx.where(mask_f32 > 0, ratio, 0.0)),
        "approx_kl": mx.sum(approx_kl * mask_f32) / denom,
    }
    return loss, metrics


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
    loss, _ = rlvr_policy_loss_with_metrics(
        new_logprobs,
        old_logprobs,
        advantages,
        mask,
        clip_low=clip_low,
        clip_high=clip_high,
        tis_max_ratio=tis_max_ratio,
        kl_beta=kl_beta,
        ref_logprobs=ref_logprobs,
    )
    return loss


def chunked_rlvr_head_backward(
    comp_hidden: mx.array,
    lm_head_weight: mx.array,
    comp_ids: mx.array,
    old_lps: mx.array,
    advantage: float,
    *,
    loss_mask: mx.array | None = None,
    chunk_size: int = 128,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    promote_head_f32: bool = False,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_max_ratio: float | None = 2.0,
    loss_scale: float = 1.0,
    compute_weight_grad: bool = True,
) -> tuple[float, mx.array, mx.array | None, dict[str, float]]:
    """True O(chunk * V) constant-memory forward+backward for LM head + RLVR policy loss.

    Evaluates one sequence chunk at a time outside the backbone autograd graph so MLX
    frees each `[chunk, V]` logits buffer immediately before the next chunk starts.
    Supports an optional per-token `loss_mask` (e.g. multi-turn rollouts where environment
    observation tokens have mask 0.0 and assistant tokens have mask 1.0), skipping all-zero
    chunks completely for zero wasted LM-head compute.
    Returns `(scalar_loss, grad_hidden, grad_lm_head_weight_or_None, metrics_dict)`.
    """
    seq_len = comp_hidden.shape[0]
    empty_metrics = {
        "clip_frac": 0.0,
        "tis_clip_frac": 0.0,
        "ratio_mean": 1.0,
        "ratio_max": 1.0,
        "approx_kl": 0.0,
    }
    if seq_len == 0:
        return (
            0.0,
            mx.zeros_like(comp_hidden),
            mx.zeros_like(lm_head_weight) if compute_weight_grad else None,
            empty_metrics,
        )

    if loss_mask is not None:
        mask_f32 = loss_mask.astype(mx.float32)
        total_active = float(mx.sum(mask_f32).item())
        if total_active <= 0.0:
            return (
                0.0,
                mx.zeros_like(comp_hidden),
                mx.zeros_like(lm_head_weight) if compute_weight_grad else None,
                empty_metrics,
            )
    else:
        mask_f32 = None
        total_active = float(seq_len)

    v_full, d_dim = lm_head_weight.shape
    v_eff = min(v_full, unpadded_vocab_size) if unpadded_vocab_size is not None else v_full
    w_eff = lm_head_weight[:v_eff] if v_eff < v_full else lm_head_weight

    def _chunk_loss_and_metrics(
        hc: mx.array,
        ww: mx.array,
        tc: mx.array,
        old_c: mx.array,
        mc: mx.array,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        if promote_head_f32:
            logits_f32 = hc.astype(mx.float32) @ ww.astype(mx.float32).T
        else:
            logits_f32 = (hc @ ww.T).astype(mx.float32)
        if softcap is not None and softcap > 0.0:
            logits_f32 = mx.tanh(logits_f32 / softcap) * softcap
        lps = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        picked = mx.take_along_axis(lps, mx.stop_gradient(tc[:, None]), axis=-1).squeeze(-1)
        adv = mx.full((hc.shape[0],), advantage, dtype=mx.float32)
        c_loss, c_metrics = rlvr_policy_loss_with_metrics(
            picked,
            old_c,
            adv,
            mc,
            clip_low=clip_low,
            clip_high=clip_high,
            tis_max_ratio=tis_max_ratio,
        )
        weight = (mx.sum(mc) / total_active) * loss_scale
        return c_loss * weight, c_metrics

    last_metrics: list[dict[str, mx.array]] = []

    def _chunk_loss_only(
        hc: mx.array,
        ww: mx.array,
        tc: mx.array,
        old_c: mx.array,
        mc: mx.array,
    ) -> mx.array:
        loss, c_metrics = _chunk_loss_and_metrics(hc, ww, tc, old_c, mc)
        last_metrics.clear()
        last_metrics.append({k: mx.stop_gradient(v) for k, v in c_metrics.items()})
        return loss

    argnums = (0, 1) if compute_weight_grad else (0,)
    chunk_vg = mx.value_and_grad(_chunk_loss_only, argnums=argnums)

    grad_h_parts: list[mx.array] = []
    grad_w_acc = (
        mx.zeros((v_eff, d_dim), dtype=lm_head_weight.dtype) if compute_weight_grad else None
    )
    total_loss = 0.0
    sum_clip = 0.0
    sum_tis = 0.0
    sum_ratio = 0.0
    sum_kl = 0.0
    max_ratio = 0.0

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c_len = end - start
        hc = mx.stop_gradient(comp_hidden[start:end])

        if mask_f32 is not None:
            mc = mx.stop_gradient(mask_f32[start:end])
            c_active = float(mx.sum(mc).item())
            if c_active <= 0.0:
                grad_h_parts.append(mx.zeros_like(hc))
                continue
        else:
            mc = mx.ones((c_len,), dtype=mx.float32)
            c_active = float(c_len)

        tc = comp_ids[start:end]
        old_c = old_lps[start:end]

        l_c, grads_c = chunk_vg(hc, w_eff, tc, old_c, mc)
        m_c = last_metrics[0]

        if compute_weight_grad:
            gh_c, gw_c = grads_c
            assert grad_w_acc is not None
            grad_w_acc = grad_w_acc + gw_c
            mx.eval(l_c, gh_c, grad_w_acc, *m_c.values())
            del gw_c
        else:
            (gh_c,) = grads_c
            mx.eval(l_c, gh_c, *m_c.values())

        grad_h_parts.append(gh_c)
        total_loss += float(l_c.item())
        sum_clip += float(m_c["clip_frac"].item()) * c_active
        sum_tis += float(m_c["tis_clip_frac"].item()) * c_active
        sum_ratio += float(m_c["ratio_mean"].item()) * c_active
        sum_kl += float(m_c["approx_kl"].item()) * c_active
        max_ratio = max(max_ratio, float(m_c["ratio_max"].item()))

    grad_h = mx.concatenate(grad_h_parts, axis=0)
    if compute_weight_grad and grad_w_acc is not None:
        grad_w: mx.array | None = (
            mx.pad(grad_w_acc, [(0, v_full - v_eff), (0, 0)]) if v_eff < v_full else grad_w_acc
        )
        mx.eval(grad_h, grad_w)
    else:
        grad_w = None
        mx.eval(grad_h)

    metrics = {
        "clip_frac": sum_clip / total_active,
        "tis_clip_frac": sum_tis / total_active,
        "ratio_mean": sum_ratio / total_active,
        "ratio_max": max_ratio,
        "approx_kl": sum_kl / total_active,
    }
    return total_loss, grad_h, grad_w, metrics
