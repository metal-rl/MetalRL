"""Unlimited-SVG (DeepSeek-OCR + MoE Decoder) adapter for colocated MLX RLVR."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
from PIL import Image

from metalrl.config import RolloutConfig, TrainConfig
from metalrl.distributed import DistContext
from metalrl.loss import chunked_logprobs, rlvr_policy_loss
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import RolloutEngine
from metalrl.trainer import Learner
from metalrl.types import PromptItem, RolloutBatch, Trajectory

DEFAULT_SVG_PROMPT = "<image> SVG:"


def load_unlimited_svg(model_path: str = "baidu/Unlimited-SVG") -> tuple[Any, Any, dict[str, Any]]:
    """Load Unlimited-SVG via mlx-vlm and freeze the vision encoder for Decoder RLVR."""
    import json
    from pathlib import Path

    from mlx_vlm.models.deepseekocr.processing_deepseekocr import DeepseekOCRProcessor
    from mlx_vlm.utils import get_model_path, load_config, load_model
    from transformers import PreTrainedTokenizerFast

    resolved = Path(get_model_path(model_path))
    model = load_model(resolved)
    config = load_config(resolved)

    # Load tokenizer directly from tokenizer.json to avoid importing PyTorch remote modeling files.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(resolved))
    proc_cfg_path = resolved / "processor_config.json"
    proc_cfg = (
        json.loads(proc_cfg_path.read_text(encoding="utf-8"))
        if proc_cfg_path.exists()
        else {}
    )
    resolutions = tuple(tuple(r) for r in proc_cfg.get("candidate_resolutions", [[1024, 1024]]))
    processor = DeepseekOCRProcessor(
        tokenizer=tokenizer,
        candidate_resolutions=resolutions,
        patch_size=int(proc_cfg.get("patch_size", 16)),
        downsample_ratio=int(proc_cfg.get("downsample_ratio", 4)),
        image_mean=tuple(proc_cfg.get("image_mean", (0.5, 0.5, 0.5))),
        image_std=tuple(proc_cfg.get("image_std", (0.5, 0.5, 0.5))),
        normalize=bool(proc_cfg.get("normalize", True)),
        image_token=str(proc_cfg.get("image_token", "<image>")),
        pad_token=str(proc_cfg.get("pad_token", "<｜▁pad▁｜>")),
        add_special_token=bool(proc_cfg.get("add_special_token", False)),
        sft_format=str(proc_cfg.get("sft_format", "deepseek")),
        mask_prompt=bool(proc_cfg.get("mask_prompt", False)),
        ignore_id=int(proc_cfg.get("ignore_id", -100)),
    )

    # Freeze DeepEncoder (SAM + CLIP + Projector); train full MoE LanguageModel.
    model.freeze()
    model.language_model.unfreeze()
    return model, processor, config


def prepare_svg_prompt(
    model: Any,
    processor: Any,
    config: dict[str, Any],
    prompt_id: str,
    image: Image.Image,
    prompt_text: str = DEFAULT_SVG_PROMPT,
    ground_truth: Any = None,
) -> PromptItem:
    """Run the frozen vision encoder once and cache `prompt_embeds` inside PromptItem."""
    from mlx_vlm.utils import prepare_inputs

    image_token_index = config.get("image_token_index", 128815)
    inputs = prepare_inputs(
        processor,
        images=[image],
        prompts=prompt_text,
        image_token_index=image_token_index,
    )
    input_ids = inputs["input_ids"]
    features = model.get_input_embeddings(
        input_ids=input_ids,
        pixel_values=inputs.get("pixel_values"),
        images_spatial_crop=inputs.get("images_spatial_crop"),
        images_seq_mask=inputs.get("images_seq_mask"),
    )
    prompt_embeds = mx.stop_gradient(features.inputs_embeds)
    mx.eval(prompt_embeds)

    return PromptItem(
        prompt_id=prompt_id,
        prompt_text=prompt_text,
        prompt_tokens=input_ids[0].tolist(),
        ground_truth=image if ground_truth is None else ground_truth,
        metadata={"prompt_embeds": prompt_embeds},
    )


def _sample_with_logprob(
    logits: mx.array,
    temperature: float,
    top_p: float,
) -> tuple[mx.array, mx.array]:
    """Sample token IDs from [B, V] logits and return (token_ids [B], logprobs [B])."""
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
            tokens = mx.take_along_axis(
                sorted_idx, sampled_pos[:, None], axis=-1
            ).squeeze(-1).astype(mx.int32)
        else:
            tokens = mx.random.categorical(scaled).astype(mx.int32)

    picked_lp = mx.take_along_axis(log_probs, tokens[:, None], axis=-1).squeeze(-1)
    return tokens, picked_lp


class UnlimitedSVGRolloutEngine(RolloutEngine):
    """Colocated UMA batched rollout engine sharing the live LanguageModel weights."""

    def __init__(self, model: Any, tokenizer: Any, eos_token_ids: set[int] | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        if eos_token_ids is not None:
            self.eos_token_ids = eos_token_ids
        else:
            eos = getattr(tokenizer, "eos_token_id", 1)
            self.eos_token_ids = {eos} if isinstance(eos, int) else set(eos or [1])

    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        from mlx_vlm.models.cache import make_prompt_cache

        lm = self.model.language_model
        trajectories: list[Trajectory] = []
        g = config.group_size

        for prompt in prompts:
            prompt_embeds: mx.array = prompt.metadata["prompt_embeds"]
            batched_embeds = mx.repeat(prompt_embeds, g, axis=0)
            cache = make_prompt_cache(lm)

            # Prefill once for all G trajectories in parallel.
            out = lm(inputs=None, inputs_embeds=batched_embeds, cache=cache)
            next_logits = out.logits[:, -1, :]

            comp_tokens: list[list[int]] = [[] for _ in range(g)]
            comp_lps: list[list[float]] = [[] for _ in range(g)]
            finished = [False] * g
            recent_text = [""] * g

            for _ in range(config.max_new_tokens):
                tokens, lps = _sample_with_logprob(
                    next_logits,
                    temperature=config.temperature,
                    top_p=config.top_p,
                )
                mx.eval(tokens, lps)
                tok_list = tokens.tolist()
                lp_list = lps.tolist()

                all_done = True
                for i in range(g):
                    if finished[i]:
                        continue
                    tid = int(tok_list[i])
                    comp_tokens[i].append(tid)
                    comp_lps[i].append(float(lp_list[i]))
                    if tid in self.eos_token_ids:
                        finished[i] = True
                        continue
                    piece = self.tokenizer.decode([tid], skip_special_tokens=False)
                    recent_text[i] = (recent_text[i] + piece)[-16:]
                    if "</svg>" in recent_text[i].lower():
                        finished[i] = True
                        continue
                    all_done = False

                if all_done:
                    break

                out = lm(inputs=tokens[:, None], cache=cache)
                next_logits = out.logits[:, -1, :]

            del cache
            for i in range(g):
                text = self.tokenizer.decode(comp_tokens[i], skip_special_tokens=True)
                trajectories.append(
                    Trajectory(
                        prompt_id=prompt.prompt_id,
                        prompt_tokens=prompt.prompt_tokens,
                        completion_tokens=comp_tokens[i],
                        completion_text=text,
                        old_logprobs=comp_lps[i],
                        finished=finished[i],
                        metadata={"prompt_embeds": prompt_embeds},
                    )
                )

        return trajectories

    def release_cache(self) -> None:
        mx.clear_cache()


class UnlimitedSVGLearner(Learner):
    """Full-parameter MoE Decoder learner using Chunked Logprobs and HybridMuonAdamW."""

    def __init__(self, model: Any, optimizer: HybridMuonAdamW) -> None:
        self.model = model
        self.optimizer = optimizer

    def update(self, batch: RolloutBatch, config: TrainConfig, dist: DistContext) -> float:
        lm = self.model.language_model

        def _micro_loss(
            lang_model: nn.Module,
            prompt_embeds: mx.array,
            comp_ids: mx.array,
            old_lps: mx.array,
            advantage: float,
        ) -> mx.array:
            prompt_len = prompt_embeds.shape[1]
            comp_len = comp_ids.shape[0]
            if comp_len > 1:
                comp_embeds = lang_model.model.embed_tokens(comp_ids[:-1][None, :])
                full_embeds = mx.concatenate([prompt_embeds, comp_embeds], axis=1)
            else:
                full_embeds = prompt_embeds

            hidden = lang_model.model(None, inputs_embeds=full_embeds)
            comp_hidden = hidden[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
            new_lps = chunked_logprobs(
                comp_hidden,
                lang_model.lm_head.weight,
                comp_ids,
                chunk_size=config.logprob_chunk_size,
            )
            adv = mx.full((comp_len,), advantage, dtype=mx.float32)
            mask = mx.ones((comp_len,), dtype=mx.float32)
            return rlvr_policy_loss(
                new_lps,
                old_lps,
                adv,
                mask,
                clip_low=config.clip_low,
                clip_high=config.clip_high,
                tis_max_ratio=config.tis_max_ratio,
                kl_beta=config.kl_beta,
            )

        loss_and_grad = nn.value_and_grad(lm, _micro_loss)
        acc_grads: Any = None
        total_loss = 0.0
        active_count = 0

        for traj in batch.trajectories:
            if not traj.completion_tokens or abs(traj.advantage) < 1e-8:
                continue

            prompt_embeds: mx.array = traj.metadata["prompt_embeds"]
            comp_ids = mx.array(traj.completion_tokens, dtype=mx.int32)
            old_lps = mx.array(traj.old_logprobs, dtype=mx.float32)

            loss, grads = loss_and_grad(lm, prompt_embeds, comp_ids, old_lps, traj.advantage)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)

            mx.eval(loss, acc_grads)
            total_loss += float(loss.item())
            active_count += 1

        if active_count == 0 or acc_grads is None:
            return 0.0

        inv_n = 1.0 / active_count
        mean_grads = tree_map(lambda g: dist.all_mean(g * inv_n), acc_grads)
        self.optimizer.update(lm, mean_grads)
        mx.eval(lm.parameters())
        mx.clear_cache()
        return total_loss / active_count

    def get_weights(self) -> object:
        # Colocated UMA: rollout engine holds a direct reference to `self.model`.
        return None
