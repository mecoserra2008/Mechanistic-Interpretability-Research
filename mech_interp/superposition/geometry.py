"""Feature geometry analysis for understanding superposition.

Analyzes the geometric properties of learned feature representations,
including effective dimensionality, angular structure, and interference
patterns. These properties reveal how models organize features in
superposition.

Reference:
    "Toy Models of Superposition" (Elhage et al., 2022) - Section on
    feature geometry and the phase transition between monosemantic and
    polysemantic regimes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor


@dataclass
class GeometryAnalysis:
    """Results of feature geometry analysis."""
    effective_dimensions: Tensor  # Per-feature effective dimensionality
    pairwise_cosines: Tensor  # Cosine similarity between feature pairs
    mean_interference: float  # Average pairwise interference
    max_interference: float  # Maximum pairwise interference
    feature_benefit: Tensor  # Net benefit of representing each feature


class FeatureGeometry:
    """Analyze the geometry of feature representations.

    Given the weight matrix W where columns represent feature directions,
    computes geometric properties that characterize how features are
    organized in the representational space.
    """

    @staticmethod
    def compute_dimensionality(W: Tensor) -> Tensor:
        """Compute effective dimensionality per feature.

        The effective dimensionality measures how many dimensions each feature
        "uses" in the representation. A monosemantic feature has dimensionality ~1;
        a feature in superposition has fractional dimensionality.

        d_i = ||w_i||^4 / (sum_j (w_i . w_j)^2)

        Args:
            W: (d_hidden, n_features) weight matrix.

        Returns:
            (n_features,) effective dimensionality values.
        """
        norms = W.norm(dim=0)  # (n_features,)
        dot_products = W.T @ W  # (n_features, n_features)
        denominator = dot_products.pow(2).sum(dim=1)  # (n_features,)
        return norms.pow(4) / (denominator + 1e-8)

    @staticmethod
    def compute_interference(W: Tensor) -> Tensor:
        """Compute pairwise interference between features.

        Interference is the squared cosine similarity between feature directions.
        High interference means features are hard to distinguish.

        Args:
            W: (d_hidden, n_features) weight matrix.

        Returns:
            (n_features, n_features) interference matrix (diagonal is zero).
        """
        W_normed = W / (W.norm(dim=0, keepdim=True) + 1e-8)
        cosines = W_normed.T @ W_normed  # (n_features, n_features)
        interference = cosines.pow(2)
        interference.fill_diagonal_(0)
        return interference

    @staticmethod
    def compute_feature_benefit(
        W: Tensor,
        importance: Tensor,
        sparsity: float,
    ) -> Tensor:
        """Compute the net benefit of representing each feature.

        benefit_i = importance_i * ||w_i||^2 - sparsity * sum_{j!=i} importance_j * (w_i . w_j)^2

        Features with positive benefit are worth representing; those with
        negative benefit cause more harm through interference than they provide
        through reconstruction.

        Args:
            W: (d_hidden, n_features) weight matrix.
            importance: (n_features,) importance weights.
            sparsity: Feature probability (controls interference cost).

        Returns:
            (n_features,) net benefit values.
        """
        norms_sq = W.norm(dim=0).pow(2)  # (n_features,)
        dot_products = W.T @ W  # (n_features, n_features)
        interference = dot_products.pow(2)
        interference.fill_diagonal_(0)

        reconstruction_benefit = importance * norms_sq
        interference_cost = sparsity * (importance.unsqueeze(0) * interference).sum(dim=1)

        return reconstruction_benefit - interference_cost

    @staticmethod
    def analyze(
        W: Tensor,
        importance: Optional[Tensor] = None,
        sparsity: float = 0.05,
    ) -> GeometryAnalysis:
        """Full geometric analysis of feature representations.

        Args:
            W: (d_hidden, n_features) weight matrix.
            importance: (n_features,) importance weights.
            sparsity: Feature probability.

        Returns:
            GeometryAnalysis with all computed metrics.
        """
        n_features = W.size(1)
        if importance is None:
            importance = torch.ones(n_features, device=W.device)

        dimensionality = FeatureGeometry.compute_dimensionality(W)
        interference = FeatureGeometry.compute_interference(W)

        W_normed = W / (W.norm(dim=0, keepdim=True) + 1e-8)
        pairwise_cosines = W_normed.T @ W_normed
        pairwise_cosines.fill_diagonal_(0)

        benefit = FeatureGeometry.compute_feature_benefit(W, importance, sparsity)

        # Mask out diagonal for mean/max interference
        mask = ~torch.eye(n_features, dtype=torch.bool, device=W.device)

        return GeometryAnalysis(
            effective_dimensions=dimensionality,
            pairwise_cosines=pairwise_cosines,
            mean_interference=interference[mask].mean().item(),
            max_interference=interference[mask].max().item(),
            feature_benefit=benefit,
        )
