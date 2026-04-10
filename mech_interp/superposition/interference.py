"""Interference measurement in neural networks.

Measures interference between features in trained neural networks, which
indicates the degree of superposition. High interference between features
means they are difficult to independently read out, suggesting polysemanticity.

Reference:
    "Toy Models of Superposition" (Elhage et al., 2022)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


class InterferenceMeasurer:
    """Measure interference between features in neural networks.

    Provides tools to quantify how much features overlap in representation
    space, indicating the degree of superposition.
    """

    @staticmethod
    def measure_pairwise(
        W: Tensor,
        feature_indices: Optional[List[int]] = None,
    ) -> Tensor:
        """Measure pairwise interference between feature directions.

        Interference is measured as the squared dot product between
        unit-normalized feature directions.

        Args:
            W: (d_hidden, n_features) weight matrix.
            feature_indices: Optional subset of features to analyze.

        Returns:
            (n, n) interference matrix where n is the number of features.
        """
        if feature_indices is not None:
            W = W[:, feature_indices]

        W_normed = W / (W.norm(dim=0, keepdim=True) + 1e-8)
        interference = (W_normed.T @ W_normed).pow(2)
        interference.fill_diagonal_(0)
        return interference

    @staticmethod
    def compute_superposition_score(W: Tensor) -> float:
        """Compute overall superposition score for a weight matrix.

        The superposition score measures how much the representation relies
        on non-orthogonal directions. Score of 0 = no superposition (all
        features orthogonal); higher = more superposition.

        superposition_score = mean(off_diagonal interference) * n_features / d_hidden

        Args:
            W: (d_hidden, n_features) weight matrix.

        Returns:
            Scalar superposition score.
        """
        n_features = W.size(1)
        d_hidden = W.size(0)

        interference = InterferenceMeasurer.measure_pairwise(W)
        mask = ~torch.eye(n_features, dtype=torch.bool, device=W.device)
        mean_interference = interference[mask].mean().item()

        # Scale by the ratio of features to dimensions
        return mean_interference * n_features / d_hidden

    @staticmethod
    def find_interfering_pairs(
        W: Tensor,
        threshold: float = 0.1,
    ) -> List[Tuple[int, int, float]]:
        """Find pairs of features with high mutual interference.

        Args:
            W: (d_hidden, n_features) weight matrix.
            threshold: Minimum interference to report.

        Returns:
            List of (feature_i, feature_j, interference_value) tuples.
        """
        interference = InterferenceMeasurer.measure_pairwise(W)
        n = interference.size(0)

        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                val = interference[i, j].item()
                if val > threshold:
                    pairs.append((i, j, val))

        pairs.sort(key=lambda x: -x[2])
        return pairs

    @staticmethod
    def measure_neuron_polysemanticity(
        W: Tensor,
        threshold: float = 0.1,
    ) -> Tensor:
        """Measure how polysemantic each hidden neuron is.

        A neuron is polysemantic if it responds to multiple features.
        This is quantified by the number of features with above-threshold
        contribution to each neuron.

        Args:
            W: (d_hidden, n_features) weight matrix.
            threshold: Minimum absolute weight to count as a contribution.

        Returns:
            (d_hidden,) polysemanticity scores (number of contributing features per neuron).
        """
        return (W.abs() > threshold).float().sum(dim=1)
