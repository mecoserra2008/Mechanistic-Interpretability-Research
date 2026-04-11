"""Mutual nearest neighbor matching for cross-model feature comparison.

Mutual Nearest Neighbors (MNN) identifies features that are each other's
closest match across two different models or SAEs. A pair (i, j) is a
mutual nearest neighbor if feature i in model A is most similar to feature j
in model B, AND feature j in model B is most similar to feature i in model A.

MNN pairs represent strong candidates for *universal features* - features
that emerge consistently regardless of random initialization.

Open hypotheses tested:
    1. The fraction of MNN pairs increases with model scale
    2. MNN features tend to be more interpretable than non-MNN features
    3. MNN features have higher firing rates and lower polysemanticity

Reference:
    Li et al., "Convergent Representations in Independently Trained
    Neural Networks" (NeurIPS 2016)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor


@dataclass
class MNNResult:
    """Result of mutual nearest neighbor analysis.

    Attributes:
        pairs: List of (idx_a, idx_b) mutual nearest neighbor pairs.
        similarities: Cosine similarity for each MNN pair.
        fraction_matched: Fraction of features that found an MNN partner.
        mean_similarity: Mean similarity across all MNN pairs.
        unmatched_a: Feature indices in A with no MNN partner.
        unmatched_b: Feature indices in B with no MNN partner.
    """

    pairs: List[Tuple[int, int]]
    similarities: List[float]
    fraction_matched: float
    mean_similarity: float
    unmatched_a: List[int]
    unmatched_b: List[int]


class MutualNearestNeighbors:
    """Mutual nearest neighbor analysis for comparing feature dictionaries.

    Given two sets of feature directions (e.g., SAE decoder weights from
    two independently trained SAEs), identifies mutual nearest neighbor
    pairs - features that are each other's closest match.

    This tests whether the same features emerge across different training
    runs, providing evidence for or against feature universality.

    Args:
        similarity_metric: Metric for comparing features ("cosine" or "dot").
        threshold: Minimum similarity for a pair to be considered valid.
    """

    def __init__(
        self,
        similarity_metric: str = "cosine",
        threshold: float = 0.0,
    ) -> None:
        self.similarity_metric = similarity_metric
        self.threshold = threshold

    @torch.no_grad()
    def find_pairs(
        self,
        features_a: Tensor,
        features_b: Tensor,
    ) -> MNNResult:
        """Find mutual nearest neighbor pairs between two feature sets.

        Args:
            features_a: (n_features_a, d_model) feature directions from model A.
                Typically SAE decoder weights (W_dec rows).
            features_b: (n_features_b, d_model) feature directions from model B.

        Returns:
            MNNResult with matched pairs and statistics.
        """
        # Compute pairwise similarity matrix
        sim_matrix = self._compute_similarity(features_a, features_b)

        # Find nearest neighbors in both directions
        nn_a_to_b = sim_matrix.argmax(dim=1)  # For each feature in A, best match in B
        nn_b_to_a = sim_matrix.argmax(dim=0)  # For each feature in B, best match in A

        # Find mutual nearest neighbors
        pairs = []
        similarities = []
        matched_a: Set[int] = set()
        matched_b: Set[int] = set()

        for i in range(features_a.size(0)):
            j = nn_a_to_b[i].item()
            if nn_b_to_a[j].item() == i:
                sim = sim_matrix[i, j].item()
                if sim >= self.threshold:
                    pairs.append((i, j))
                    similarities.append(sim)
                    matched_a.add(i)
                    matched_b.add(j)

        n_total = min(features_a.size(0), features_b.size(0))
        fraction = len(pairs) / max(n_total, 1)

        unmatched_a = [i for i in range(features_a.size(0)) if i not in matched_a]
        unmatched_b = [j for j in range(features_b.size(0)) if j not in matched_b]

        return MNNResult(
            pairs=pairs,
            similarities=similarities,
            fraction_matched=fraction,
            mean_similarity=sum(similarities) / max(len(similarities), 1),
            unmatched_a=unmatched_a,
            unmatched_b=unmatched_b,
        )

    @torch.no_grad()
    def stability_across_seeds(
        self,
        feature_sets: List[Tensor],
    ) -> Dict[str, float]:
        """Measure feature stability across multiple training seeds.

        Computes pairwise MNN analysis across all pairs of feature sets
        to measure how stable features are across random initializations.

        Args:
            feature_sets: List of (n_features, d_model) tensors, one per seed.

        Returns:
            Dict with:
                - mean_fraction_matched: Average MNN fraction across all pairs.
                - mean_similarity: Average MNN similarity across all pairs.
                - std_fraction: Standard deviation of MNN fraction.
                - n_universal: Number of features matched in ALL pairs.
        """
        n_sets = len(feature_sets)
        fractions = []
        sims = []

        # Track which features in set 0 are matched in every comparison
        universal_mask = torch.ones(feature_sets[0].size(0), dtype=torch.bool)

        for i in range(n_sets):
            for j in range(i + 1, n_sets):
                result = self.find_pairs(feature_sets[i], feature_sets[j])
                fractions.append(result.fraction_matched)
                sims.append(result.mean_similarity)

                if i == 0:
                    matched_in_pair = set()
                    for a_idx, _ in result.pairs:
                        matched_in_pair.add(a_idx)
                    for k in range(feature_sets[0].size(0)):
                        if k not in matched_in_pair:
                            universal_mask[k] = False

        mean_frac = sum(fractions) / max(len(fractions), 1)
        std_frac = (
            torch.tensor(fractions).std().item() if len(fractions) > 1 else 0.0
        )

        return {
            "mean_fraction_matched": mean_frac,
            "mean_similarity": sum(sims) / max(len(sims), 1),
            "std_fraction": std_frac,
            "n_universal": universal_mask.sum().item(),
        }

    def _compute_similarity(self, a: Tensor, b: Tensor) -> Tensor:
        """Compute pairwise similarity between feature sets.

        Args:
            a: (n_a, d) features from set A.
            b: (n_b, d) features from set B.

        Returns:
            (n_a, n_b) similarity matrix.
        """
        if self.similarity_metric == "cosine":
            a_norm = a / (a.norm(dim=1, keepdim=True) + 1e-8)
            b_norm = b / (b.norm(dim=1, keepdim=True) + 1e-8)
            return a_norm @ b_norm.T
        else:
            return a @ b.T
