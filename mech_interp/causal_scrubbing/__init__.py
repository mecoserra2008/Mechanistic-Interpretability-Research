"""Causal scrubbing framework for rigorous circuit hypothesis testing.

Causal scrubbing is a principled methodology for testing whether a
proposed computational graph (circuit hypothesis) accurately describes
how a model computes a behavior. Unlike standard activation patching,
causal scrubbing tests whether the *structure* of the computation
matches the hypothesis by resampling activations in a way that preserves
the hypothesized computational relationships.

Key open question:
    Most circuits discovered by ACDC and related methods have NOT been
    validated by causal scrubbing. When they are, many fail - suggesting
    that the circuits are incomplete or the computational structure is
    more complex than assumed.

References:
    - Chan et al., "Causal Scrubbing: A Method for Rigorously Testing
      Interpretability Hypotheses" (Redwood Research, 2023)
    - Conmy et al., "Towards Automated Circuit Discovery" (2023)
"""

from mech_interp.causal_scrubbing.hypothesis import (
    ComputationNode,
    ComputationGraph,
)
from mech_interp.causal_scrubbing.scrubber import (
    CausalScrubber,
    ScrubResult,
)

__all__ = [
    "ComputationNode",
    "ComputationGraph",
    "CausalScrubber",
    "ScrubResult",
]
