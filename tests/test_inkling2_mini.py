import mlx.core as mx
import mlx.nn as nn
import pytest

from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.models.inkling2_mini import (
    Inkling2MiniLearner,
    Inkling2MiniRolloutEngine,
    dequantize_inkling2_experts,
)
from metalrl.optim import HybridMuonAdamW
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem, Trajectory
from metalrl.verifier import Verifier


class _DummyTokenizer:
    eos_token_id = 119

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


class _ParityVerifier(Verifier):
    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        return 1.0 if (sum(trajectory.completion_tokens) % 2 == 0) else 0.0


def _make_tiny_inkling2_loop():
    mlx_vlm = pytest.importorskip("mlx_vlm")
    del mlx_vlm
    from mlx_vlm.models.inkling2 import Model, ModelConfig
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    cfg_dict = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "vocab_size": 128,
            "unpadded_vocab_size": 120,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 16,
            "sliding_window_size": 16,
            "local_layer_ids": [0, 1, 2, 3, 4],
            "d_rel": 8,
            "rel_extent": 16,
            "sconv_kernel_size": 4,
            "intermediate_size": 64,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_layers_per_attn_res_block": 2,
            "final_logit_softcapping": 30.0,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 3,
                "gate_rank": 8,
                "is_varloop": False,
            },
        },
        "vision_config": {
            "native_patch_size": 2,
            "adapter_merge_size": 2,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "projection_hidden_dim": 32,
            "posemb_grid_size": 2,
        },
    }
    mx.random.seed(17)
    model = Model(ModelConfig.from_dict(cfg_dict))
    lm = model.language_model

    # Mimic Inkling-2-Mini native mixed quantization: NVFP4 (scaled) + MXFP8
    nn.quantize(lm.model.layers[0].mlp.switch_mlp, group_size=16, bits=4, mode="nvfp4")
    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        q = getattr(lm.model.layers[0].mlp.switch_mlp, proj_name)
        setattr(
            lm.model.layers[0].mlp.switch_mlp,
            proj_name,
            ScaledQuantizedSwitchLinear(q, mx.full((8,), 1.25, dtype=mx.float32), "weight_scale_2"),
        )
    nn.quantize(lm.model.layers[5].mlp.switch_mlp, group_size=32, bits=8, mode="mxfp8")

    model.freeze()
    lm.unfreeze()
    for _, mod in lm.named_modules():
        if hasattr(mod, "bits") and hasattr(mod, "group_size"):
            mod.freeze()
    mx.eval(model.parameters())
    return model


def test_inkling2_dequantize_experts_matches_quantized_forward() -> None:
    model = _make_tiny_inkling2_loop()
    lm = model.language_model
    lm.eval()
    ids = mx.array([[1, 5, 9, 12]], dtype=mx.int32)
    ref_logits = lm(ids).logits
    mx.eval(ref_logits)

    converted = dequantize_inkling2_experts(lm, target_dtype=mx.bfloat16)
    assert converted == 6
    new_logits = lm(ids).logits
    mx.eval(new_logits)

    max_diff = mx.max(mx.abs(ref_logits - new_logits)).item()
    assert max_diff < 0.25


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_inkling2_mini_end_to_end_step_and_logprob_consistency(grad_ckpt: bool) -> None:
    model = _make_tiny_inkling2_loop()
    cfg = TrainConfig(
        num_steps=1,
        logprob_chunk_size=4,
        gradient_checkpointing=grad_ckpt,
        verifier_workers=1,
        rollout=RolloutConfig(group_size=4, max_new_tokens=6, temperature=1.0, top_p=1.0),
        optimizer=OptimizerConfig(muon_lr=1e-3, adamw_lr=5e-4, grad_clip_norm=1.0, state_bits=8),
    )

    rollout = Inkling2MiniRolloutEngine(model, _DummyTokenizer())
    opt = HybridMuonAdamW(cfg.optimizer)
    learner = Inkling2MiniLearner(model, opt)
    trainer = RLVRTrainer(cfg, rollout, _ParityVerifier(), learner)

    prompt = PromptItem(
        prompt_id="p0",
        prompt_text="test",
        prompt_tokens=[1, 2, 3, 4],
    )
    history = trainer.train(lambda _s: [prompt])
    assert len(history) == 1
    m = history[0]
    assert m.mean_completion_tokens > 0
    if m.extra.get("active_trajs", 0.0) > 0:
        # On-policy step 1: new_logprobs from decoupled head must match rollout old_logprobs!
        assert abs(m.extra["ratio_mean"] - 1.0) < 0.05
        assert m.extra["approx_kl"] < 0.02
        assert m.extra["grad_norm"] > 0.0
