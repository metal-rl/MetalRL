"""Model adapters for MetalRL (Inkling-2-Mini, Qwen4-35B-A3B, Unlimited-SVG, and mlx-lm)."""

from metalrl.models.inkling2_mini import (
    Inkling2MiniLearner,
    Inkling2MiniRolloutEngine,
    dequantize_inkling2_experts,
    format_inkling2_prompt,
    load_inkling2_mini,
)
from metalrl.models.mlx_lm_model import (
    MLXLMLearner,
    MLXLMRolloutEngine,
    format_mlx_lm_prompt,
    load_mlx_lm_model,
)
from metalrl.models.qwen4_loop import (
    AdaptiveDepthRouter,
    LoopAdapterConfig,
    LoopedQwen4LanguageModel,
    LoopedQwen4Learner,
    PassLoRALinear,
    Qwen4LoopSidecar,
    attach_pass_lora_to_core,
    load_loop_checkpoint,
    load_looped_qwen4_35b,
    save_loop_checkpoint,
    sidecar_gate_stats,
    unlock_sidecar_gates,
)
from metalrl.models.qwen4_moe import (
    Qwen4FullParamLearner,
    Qwen4TextRolloutEngine,
    format_qwen4_prompt,
    load_qwen4_35b,
)
from metalrl.models.unlimited_svg import (
    UnlimitedSVGLearner,
    UnlimitedSVGRolloutEngine,
    load_unlimited_svg,
    prepare_svg_prompt,
)

__all__ = [
    "AdaptiveDepthRouter",
    "Inkling2MiniLearner",
    "Inkling2MiniRolloutEngine",
    "LoopAdapterConfig",
    "LoopedQwen4LanguageModel",
    "LoopedQwen4Learner",
    "PassLoRALinear",
    "MLXLMLearner",
    "MLXLMRolloutEngine",
    "Qwen4FullParamLearner",
    "Qwen4LoopSidecar",
    "Qwen4TextRolloutEngine",
    "attach_pass_lora_to_core",
    "load_loop_checkpoint",
    "load_looped_qwen4_35b",
    "save_loop_checkpoint",
    "sidecar_gate_stats",
    "unlock_sidecar_gates",
    "UnlimitedSVGLearner",
    "UnlimitedSVGRolloutEngine",
    "dequantize_inkling2_experts",
    "format_inkling2_prompt",
    "format_mlx_lm_prompt",
    "format_qwen4_prompt",
    "load_inkling2_mini",
    "load_mlx_lm_model",
    "load_qwen4_35b",
    "load_unlimited_svg",
    "prepare_svg_prompt",
]
