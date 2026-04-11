"""Developmental interpretability: how features form during training.

Studies how model capabilities and features develop over the course
of training. Key phenomena:

- **Grokking**: sudden generalization long after training loss
  saturates, explained by a phase transition in internal structure
  (Nanda et al. modular arithmetic paper).
- **Local Learning Coefficient (LLC)**: the rate of loss change along
  the "singularity" of the loss landscape, related to Watanabe's
  Singular Learning Theory. Timaeus Research has shown LLC tracks
  phase transitions during training.
- **Feature Formation**: tracking when specific SAE features become
  stable, reveals the order in which concepts are learned.

References:
    Nanda et al., "Progress measures for grokking via mechanistic
    interpretability" (ICLR 2023)
    Lau et al., "The Local Learning Coefficient: A Singularity-Aware
    Complexity Measure" (2023) - Timaeus
    Chen et al., "Sudden Drops in the Loss: Syntax Acquisition,
    Phase Transitions, and Simplicity Bias in MLMs" (2023)
"""

from mech_interp.development.grokking import (
    GrokkingAnalyzer,
    GrokkingReport,
)
from mech_interp.development.llc import (
    LocalLearningCoefficient,
    LLCResult,
)
from mech_interp.development.feature_formation import (
    FeatureFormationTracker,
    FormationEvent,
)

__all__ = [
    "GrokkingAnalyzer",
    "GrokkingReport",
    "LocalLearningCoefficient",
    "LLCResult",
    "FeatureFormationTracker",
    "FormationEvent",
]
