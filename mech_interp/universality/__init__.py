"""Feature universality testing across models.

Tests the hypothesis that different neural networks learn similar
internal representations and features. Implements cross-model feature
comparison using Centered Kernel Alignment (CKA), mutual nearest
neighbor matching, and representational similarity analysis.

Key open question:
    Do independently trained models converge on the same features?
    If so, this suggests features are properties of the data distribution
    rather than artifacts of training. The "Platonic Representation
    Hypothesis" (Huh et al., 2024) proposes convergence increases with
    scale.

References:
    - Huh et al., "The Platonic Representation Hypothesis" (2024)
    - Kornblith et al., "Similarity of Neural Network Representations
      Revisited" (ICML 2019) - CKA
    - Li et al., "Convergent Representations in Independently Trained
      Neural Networks" (NeurIPS 2016)
"""

from mech_interp.universality.cka import CKA, linear_cka, kernel_cka
from mech_interp.universality.feature_matching import (
    FeatureMatcher,
    FeatureCorrespondence,
)
from mech_interp.universality.mutual_nn import (
    MutualNearestNeighbors,
    MNNResult,
)

__all__ = [
    "CKA",
    "linear_cka",
    "kernel_cka",
    "FeatureMatcher",
    "FeatureCorrespondence",
    "MutualNearestNeighbors",
    "MNNResult",
]
