"""Hybrid Muon + AdamW optimizers with 8-bit state compression and stochastic rounding."""

from metalrl.optim.hybrid import (
    HybridMuonAdamW,
    ParameterGroups,
    QuantizedTensor8Bit,
    classify_parameters,
    clip_grad_norm,
    compute_grad_norm,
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
    "clip_grad_norm",
    "compute_grad_norm",
    "dequantize_int8_block",
    "newton_schulz_orthogonalize",
    "quantize_int8_block",
    "stochastic_round",
]
