"""Logit Lens and Tuned Lens for interpreting intermediate representations.

These tools project intermediate residual stream activations through the
unembedding to produce token-level predictions at each layer, revealing
how the model's "beliefs" about the next token evolve across layers.

- LogitLens: Direct projection through final LayerNorm + Unembed
- TunedLens: Learnable per-layer affine transform before projection

References:
    - "Interpreting GPT: The Logit Lens" (nostalgebraist, 2020)
    - "Eliciting Latent Predictions from Transformers with the Tuned Lens"
      (Belrose et al., 2023) - https://arxiv.org/abs/2303.08112
"""

from mech_interp.lens.logit_lens import LogitLens
from mech_interp.lens.tuned_lens import TunedLens

__all__ = [
    "LogitLens",
    "TunedLens",
]
