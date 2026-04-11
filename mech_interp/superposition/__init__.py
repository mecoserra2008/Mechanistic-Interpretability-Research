"""Superposition analysis: toy models and feature geometry.

Superposition is the phenomenon where neural networks represent more features
than they have dimensions by encoding them as non-orthogonal directions. This
works when features are sparse (rarely active simultaneously).

This module provides tools for:
- Building and training toy models of superposition
- Analyzing feature geometry (dimensionality, interference)
- Measuring superposition in trained networks

References:
    - "Toy Models of Superposition" (Elhage et al., 2022)
      https://transformer-circuits.pub/2022/toy_model/index.html
    - "Softmax Linear Units" (Elhage et al., 2022)
"""

from mech_interp.superposition.toy_model import ToyModelSuperposition
from mech_interp.superposition.geometry import FeatureGeometry
from mech_interp.superposition.interference import InterferenceMeasurer
from mech_interp.superposition.phase_transitions import (
    PhaseTransitionMapper,
    PhaseDiagram,
    PhasePoint,
    TransitionPoint,
)

__all__ = [
    "ToyModelSuperposition",
    "FeatureGeometry",
    "InterferenceMeasurer",
    "PhaseTransitionMapper",
    "PhaseDiagram",
    "PhasePoint",
    "TransitionPoint",
]
