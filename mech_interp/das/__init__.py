"""Distributed Alignment Search (DAS) and causal abstraction verification.

DAS is a family of methods for learning *rotations* of model activations
that align with a hypothesized high-level causal graph. Instead of
manually identifying which neurons/components implement an abstract
variable, DAS learns an orthogonal transformation so that a small
subspace of the rotated activations carries the variable.

Modules:
    distributed_alignment - DAS training and interchange intervention
    boundless_das         - Scalable variant for large models
    causal_abstraction    - Verification of learned abstractions

References:
    Geiger et al., "Finding Alignments Between Interpretable Causal
    Variables and Distributed Neural Representations" (CLeaR 2023)
    Wu et al., "Interpretability at Scale: Identifying Causal
    Mechanisms in Alpaca" (NeurIPS 2023) - Boundless DAS
"""

from mech_interp.das.distributed_alignment import (
    DASTrainer,
    DASConfig,
    DASResult,
)
from mech_interp.das.boundless_das import (
    BoundlessDAS,
    BoundlessDASResult,
)
from mech_interp.das.causal_abstraction import (
    CausalAbstractionVerifier,
    AbstractionReport,
)

__all__ = [
    "DASTrainer",
    "DASConfig",
    "DASResult",
    "BoundlessDAS",
    "BoundlessDASResult",
    "CausalAbstractionVerifier",
    "AbstractionReport",
]
