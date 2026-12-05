"""Verifiable reward interfaces and built-in CPU verifier pools."""

from metalrl.verifier.base import EnvRewardVerifier, Verifier, VerifierPool
from metalrl.verifier.countdown import (
    CountdownProblem,
    CountdownVerifier,
    extract_countdown_expr,
    generate_countdown_problems,
    load_hf_countdown_problems,
    safe_eval_arithmetic,
)
from metalrl.verifier.math import (
    MathVerifier,
    extract_boxed,
    extract_math_answer,
    load_hf_math_problems,
    math_answers_equal,
)

__all__ = [
    "CountdownProblem",
    "CountdownVerifier",
    "EnvRewardVerifier",
    "MathVerifier",
    "Verifier",
    "VerifierPool",
    "extract_boxed",
    "extract_countdown_expr",
    "extract_math_answer",
    "generate_countdown_problems",
    "load_hf_countdown_problems",
    "load_hf_math_problems",
    "math_answers_equal",
    "safe_eval_arithmetic",
]

try:
    from metalrl.verifier.svg import (
        SVGRewardWeights as SVGRewardWeights,
    )
    from metalrl.verifier.svg import (
        SVGVerifier as SVGVerifier,
    )
    from metalrl.verifier.svg import (
        extract_svg as extract_svg,
    )
    from metalrl.verifier.svg import (
        render_svg_to_rgb as render_svg_to_rgb,
    )

    __all__.extend(["SVGRewardWeights", "SVGVerifier", "extract_svg", "render_svg_to_rgb"])
except ImportError:
    pass
