"""Superposition phase transition mapping and analysis.

Maps the phase diagram of superposition as a function of feature sparsity,
model capacity, and feature importance. The toy model of superposition
exhibits discrete phase transitions where the representation strategy
shifts from dedicated dimensions to superposition.

Understanding these phase transitions is critical because they determine:
- When interpretability tools (like SAEs) will succeed or fail
- How many features a model can represent at a given capacity
- The relationship between sparsity and polysemanticity

Open hypotheses tested:
    1. Phase transitions are sharp (first-order) for high-importance features
       and smooth (second-order) for low-importance features.
    2. The critical sparsity for the transition follows a power law in the
       ratio n_features / d_hidden.
    3. Interference geometry at transition points follows specific patterns
       (antipodal, digon, triangle arrangements from Elhage et al. 2022).
    4. Adding more features doesn't linearly increase interference - there
       are discrete capacity thresholds.

Reference:
    Elhage et al., "Toy Models of Superposition" (2022)
    https://transformer-circuits.pub/2022/toy_model/index.html
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import logging

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.superposition.toy_model import ToyModelSuperposition, SuperpositionMetrics
from mech_interp.utils.data import generate_synthetic_features

logger = logging.getLogger(__name__)


@dataclass
class PhasePoint:
    """A single point in the phase diagram.

    Attributes:
        sparsity: Feature probability (1 - sparsity in the usual sense).
        capacity_ratio: n_features / d_hidden ratio.
        n_features: Number of features.
        d_hidden: Hidden dimension.
        n_represented: Number of features actively represented.
        mean_dimensionality: Average effective dimensionality per feature.
        mean_interference: Average pairwise interference.
        max_interference: Maximum pairwise interference.
        loss: Final training loss.
        phase: Detected phase ("dedicated", "superposition", "transition").
    """

    sparsity: float
    capacity_ratio: float
    n_features: int
    d_hidden: int
    n_represented: int
    mean_dimensionality: float
    mean_interference: float
    max_interference: float
    loss: float
    phase: str


@dataclass
class TransitionPoint:
    """A detected phase transition point.

    Attributes:
        sparsity: Feature probability at the transition.
        capacity_ratio: n_features / d_hidden at the transition.
        order_parameter_jump: Magnitude of the jump in the order parameter.
        sharpness: How sharp the transition is (higher = sharper).
        transition_type: "first_order" or "second_order".
        from_phase: Phase before the transition.
        to_phase: Phase after the transition.
    """

    sparsity: float
    capacity_ratio: float
    order_parameter_jump: float
    sharpness: float
    transition_type: str
    from_phase: str
    to_phase: str


@dataclass
class PhaseDiagram:
    """Complete phase diagram from a parameter sweep.

    Attributes:
        points: All measured phase points.
        transitions: Detected transition points.
        sparsity_values: Sparsity values swept.
        capacity_values: Capacity ratios swept.
        phase_matrix: 2D array of detected phases.
        critical_sparsity: Estimated critical sparsity for each capacity ratio.
    """

    points: List[PhasePoint]
    transitions: List[TransitionPoint]
    sparsity_values: List[float]
    capacity_values: List[float]
    phase_matrix: Optional[List[List[str]]] = None
    critical_sparsity: Optional[Dict[float, float]] = None


class PhaseTransitionMapper:
    """Map the phase diagram of superposition in toy models.

    Systematically trains toy models across a grid of sparsity and capacity
    parameters, identifies phase boundaries, and characterizes transition
    types (first-order vs. second-order).

    This is the key tool for understanding *when* superposition emerges
    and therefore *when* interpretability methods are likely to struggle.

    Args:
        n_training_steps: Number of training steps per model.
        batch_size: Training batch size.
        lr: Learning rate for training.
        representation_threshold: Norm threshold for considering a feature
            as "represented".
        device: Torch device.
    """

    def __init__(
        self,
        n_training_steps: int = 5000,
        batch_size: int = 256,
        lr: float = 1e-3,
        representation_threshold: float = 0.1,
        device: str = "cpu",
    ) -> None:
        self.n_training_steps = n_training_steps
        self.batch_size = batch_size
        self.lr = lr
        self.representation_threshold = representation_threshold
        self.device = device

    def sweep_sparsity(
        self,
        n_features: int,
        d_hidden: int,
        sparsity_values: Optional[List[float]] = None,
    ) -> List[PhasePoint]:
        """Sweep feature sparsity while holding capacity fixed.

        Args:
            n_features: Number of features.
            d_hidden: Hidden dimension.
            sparsity_values: List of feature probabilities to test.
                Defaults to logarithmic spacing from 0.001 to 0.5.

        Returns:
            List of PhasePoints for each sparsity value.
        """
        if sparsity_values is None:
            sparsity_values = torch.logspace(-3, -0.3, 15).tolist()

        points = []
        for sp in sparsity_values:
            point = self._train_and_measure(n_features, d_hidden, sp)
            points.append(point)
            logger.info(
                "Sparsity=%.4f: n_repr=%d, dim=%.2f, interference=%.4f, phase=%s",
                sp, point.n_represented, point.mean_dimensionality,
                point.mean_interference, point.phase,
            )

        return points

    def sweep_capacity(
        self,
        d_hidden: int,
        feature_probability: float,
        capacity_ratios: Optional[List[float]] = None,
    ) -> List[PhasePoint]:
        """Sweep capacity ratio (n_features / d_hidden) at fixed sparsity.

        Args:
            d_hidden: Hidden dimension.
            feature_probability: Feature sparsity to hold fixed.
            capacity_ratios: List of n_features / d_hidden ratios.
                Defaults to [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0].

        Returns:
            List of PhasePoints for each capacity ratio.
        """
        if capacity_ratios is None:
            capacity_ratios = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0]

        points = []
        for ratio in capacity_ratios:
            n_features = max(int(d_hidden * ratio), 1)
            point = self._train_and_measure(n_features, d_hidden, feature_probability)
            points.append(point)

        return points

    def map_phase_diagram(
        self,
        d_hidden: int = 5,
        sparsity_values: Optional[List[float]] = None,
        capacity_ratios: Optional[List[float]] = None,
    ) -> PhaseDiagram:
        """Map the full 2D phase diagram (sparsity x capacity).

        Trains models at each point in the sparsity x capacity grid
        and identifies phase boundaries and transition points.

        Args:
            d_hidden: Hidden dimension for all models.
            sparsity_values: Sparsity axis values.
            capacity_ratios: Capacity ratio axis values.

        Returns:
            PhaseDiagram with all points, transitions, and boundaries.
        """
        if sparsity_values is None:
            sparsity_values = torch.logspace(-3, -0.3, 10).tolist()
        if capacity_ratios is None:
            capacity_ratios = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]

        logger.info(
            "Mapping phase diagram: %d sparsity x %d capacity = %d points",
            len(sparsity_values), len(capacity_ratios),
            len(sparsity_values) * len(capacity_ratios),
        )

        all_points = []
        phase_matrix = []
        critical_sparsity: Dict[float, float] = {}

        for ratio in capacity_ratios:
            row = []
            n_features = max(int(d_hidden * ratio), 1)

            prev_phase = None
            for sp in sparsity_values:
                point = self._train_and_measure(n_features, d_hidden, sp)
                all_points.append(point)
                row.append(point.phase)

                # Track transition for critical sparsity
                if prev_phase is not None and prev_phase != point.phase:
                    critical_sparsity[ratio] = sp

                prev_phase = point.phase

            phase_matrix.append(row)

        # Detect transition points
        transitions = self._detect_transitions(all_points, sparsity_values)

        return PhaseDiagram(
            points=all_points,
            transitions=transitions,
            sparsity_values=sparsity_values,
            capacity_values=capacity_ratios,
            phase_matrix=phase_matrix,
            critical_sparsity=critical_sparsity,
        )

    def _train_and_measure(
        self,
        n_features: int,
        d_hidden: int,
        feature_probability: float,
    ) -> PhasePoint:
        """Train a toy model and measure its superposition properties.

        Args:
            n_features: Number of features.
            d_hidden: Hidden dimension.
            feature_probability: Feature probability.

        Returns:
            PhasePoint with measured properties.
        """
        model = ToyModelSuperposition(
            n_features=n_features,
            d_hidden=d_hidden,
            feature_probability=feature_probability,
        ).to(self.device)

        model.train_model(
            n_steps=self.n_training_steps,
            batch_size=self.batch_size,
            lr=self.lr,
            verbose=False,
        )

        metrics = model.analyze()

        # Classify phase
        capacity_ratio = n_features / d_hidden
        mean_dim = metrics.dimensionality.mean().item()
        mean_interf = metrics.interference_matrix.mean().item()
        n_repr = metrics.n_represented

        phase = self._classify_phase(
            n_features, d_hidden, n_repr, mean_dim, mean_interf
        )

        return PhasePoint(
            sparsity=feature_probability,
            capacity_ratio=capacity_ratio,
            n_features=n_features,
            d_hidden=d_hidden,
            n_represented=n_repr,
            mean_dimensionality=mean_dim,
            mean_interference=mean_interf,
            max_interference=metrics.interference_matrix.max().item(),
            loss=metrics.final_loss,
            phase=phase,
        )

    def _classify_phase(
        self,
        n_features: int,
        d_hidden: int,
        n_represented: int,
        mean_dimensionality: float,
        mean_interference: float,
    ) -> str:
        """Classify the phase based on measured properties.

        Args:
            n_features: Number of features.
            d_hidden: Hidden dimension.
            n_represented: Number of features represented.
            mean_dimensionality: Average feature dimensionality.
            mean_interference: Average interference.

        Returns:
            Phase label: "dedicated", "superposition", or "transition".
        """
        # Dedicated: each feature gets its own dimension, low interference
        if n_represented <= d_hidden and mean_dimensionality > 0.8:
            return "dedicated"

        # Superposition: more features than dimensions, high interference
        if n_represented > d_hidden and mean_interference > 0.05:
            return "superposition"

        # Transition: intermediate regime
        return "transition"

    def _detect_transitions(
        self,
        points: List[PhasePoint],
        sparsity_values: List[float],
    ) -> List[TransitionPoint]:
        """Detect phase transition points from a series of measurements.

        Looks for abrupt changes in the order parameter (number of
        represented features, dimensionality) across the sparsity axis.

        Args:
            points: All measured phase points.
            sparsity_values: Sparsity values used.

        Returns:
            List of detected TransitionPoints.
        """
        transitions = []

        # Group points by capacity ratio
        by_capacity: Dict[float, List[PhasePoint]] = {}
        for p in points:
            by_capacity.setdefault(p.capacity_ratio, []).append(p)

        for ratio, cap_points in by_capacity.items():
            cap_points.sort(key=lambda p: p.sparsity)

            for i in range(1, len(cap_points)):
                prev = cap_points[i - 1]
                curr = cap_points[i]

                if prev.phase != curr.phase:
                    # Measure jump magnitude
                    dim_jump = abs(curr.mean_dimensionality - prev.mean_dimensionality)
                    repr_jump = abs(curr.n_represented - prev.n_represented)

                    # Sharpness: how much changes relative to parameter change
                    sp_diff = abs(curr.sparsity - prev.sparsity)
                    sharpness = (dim_jump + repr_jump / max(curr.n_features, 1)) / (sp_diff + 1e-10)

                    # Classify transition type
                    t_type = "first_order" if dim_jump > 0.3 else "second_order"

                    transitions.append(TransitionPoint(
                        sparsity=(prev.sparsity + curr.sparsity) / 2,
                        capacity_ratio=ratio,
                        order_parameter_jump=dim_jump,
                        sharpness=sharpness,
                        transition_type=t_type,
                        from_phase=prev.phase,
                        to_phase=curr.phase,
                    ))

        return transitions
