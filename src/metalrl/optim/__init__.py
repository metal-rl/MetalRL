"""Hybrid Muon (2D/3D hidden & MoE layers) + AdamW (1D/embeddings/routers) optimizer."""

from metalrl.optim.hybrid import (
    HybridMuonAdamW,
    ParameterGroups,
    QuantizedTensor8Bit,
    classify_parameters,
    dequantize_int8_block,
    newton_schulz_orthogonalize,
    quantize_int8_block,
    stochastic_round,
)

__all__ = [
    "HybridMuonAdamW",
    "ParameterGroups",
    "QuantizedTensor8Bit",
    "classify_parameters",
    "dequantize_int8_block",
    "newton_schulz_orthogonalize",
    "quantize_int8_block",
    "stochastic_round",
]
