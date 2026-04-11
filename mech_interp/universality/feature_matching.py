"""Feature matching and correspondence analysis across models.

Combines multiple strategies (CKA, MNN, activation correlation) to build
a comprehensive picture of feature correspondence between models. This
module provides the high-level interface for testing the universality
hypothesis.

Open hypotheses tested:
    1. Feature correspondence is stronger at earlier layers (basic features)
       and weakens at later layers (task-specific features).
    2. Universal features have distinctive properties: higher interpretability
       scores, lower polysemanticity, and more consistent firing patterns.
    3. Correspondence strength predicts transfer learning performance.

Reference:
    Huh et al., "The Platonic Representation Hypothesis" (2024)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import logging

import torch
from torch import Tensor

from mech_interp.universality.cka import CKA, linear_cka
from mech_interp.universality.mutual_nn import MutualNearestNeighbors, MNNResult

logger = logging.getLogger(__name__)


@dataclass
class FeatureCorrespondence:
    """Comprehensive feature correspondence analysis between two models.

    Attributes:
        cka_scores: Per-layer-pair CKA similarity scores.
        mnn_result: Mutual nearest neighbor matching result.
        activation_correlations: Per-feature-pair activation correlation.
        mean_cka: Average CKA across all layer pairs.
        universality_score: Composite score summarizing overall universality.
        layer_correspondence: Which layers in model B best correspond
            to each layer in model A.
    """

    cka_scores: Dict[Tuple[str, str], float]
    mnn_result: MNNResult
    activation_correlations: Optional[Tensor] = None
    mean_cka: float = 0.0
    universality_score: float = 0.0
    layer_correspondence: Optional[Dict[str, str]] = None


class FeatureMatcher:
    """Match and compare features across models or SAEs.

    Provides a unified interface for testing the universality hypothesis
    using multiple complementary metrics:
    - CKA for overall representational similarity
    - MNN for individual feature matching
    - Activation correlation for functional equivalence

    Args:
        cka_kernel: Kernel for CKA comparison ("linear" or "rbf").
        mnn_threshold: Minimum similarity for MNN pairs.
    """

    def __init__(
        self,
        cka_kernel: str = "linear",
        mnn_threshold: float = 0.3,
    ) -> None:
        self.cka = CKA(kernel=cka_kernel)
        self.mnn = MutualNearestNeighbors(threshold=mnn_threshold)

    @torch.no_grad()
    def compare_sae_features(
        self,
        decoder_a: Tensor,
        decoder_b: Tensor,
        activations_a: Optional[Tensor] = None,
        activations_b: Optional[Tensor] = None,
    ) -> FeatureCorrespondence:
        """Compare features from two SAE decoder weight matrices.

        This is the primary method for testing whether two independently
        trained SAEs learn the same features. Combines geometric (weight
        direction) and functional (activation pattern) comparison.

        Args:
            decoder_a: (d_sae_a, d_model) decoder weights from SAE A.
            decoder_b: (d_sae_b, d_model) decoder weights from SAE B.
            activations_a: Optional (n_samples, d_sae_a) feature activations
                from SAE A on shared data.
            activations_b: Optional (n_samples, d_sae_b) feature activations
                from SAE B on shared data.

        Returns:
            FeatureCorrespondence with all comparison metrics.
        """
        logger.info(
            "Comparing SAE features: %d vs %d features",
            decoder_a.size(0),
            decoder_b.size(0),
        )

        # MNN on decoder weight directions
        mnn_result = self.mnn.find_pairs(decoder_a, decoder_b)
        logger.info(
            "MNN found %d pairs (%.1f%% matched, mean sim=%.4f)",
            len(mnn_result.pairs),
            mnn_result.fraction_matched * 100,
            mnn_result.mean_similarity,
        )

        # CKA on decoder weight matrices (treating features as "samples")
        cka_result = linear_cka(decoder_a, decoder_b)
        cka_scores = {("decoder_a", "decoder_b"): cka_result.score}

        # Activation correlation if available
        act_corr = None
        if activations_a is not None and activations_b is not None:
            act_corr = self._activation_correlation(activations_a, activations_b)

        # Compute composite universality score
        universality = self._compute_universality_score(
            cka_result.score,
            mnn_result,
            act_corr,
        )

        return FeatureCorrespondence(
            cka_scores=cka_scores,
            mnn_result=mnn_result,
            activation_correlations=act_corr,
            mean_cka=cka_result.score,
            universality_score=universality,
        )

    @torch.no_grad()
    def compare_layer_representations(
        self,
        activations_a: Dict[str, Tensor],
        activations_b: Dict[str, Tensor],
    ) -> FeatureCorrespondence:
        """Compare layer-level representations between two models.

        Tests the hypothesis that corresponding layers in different models
        learn similar representations. A strong diagonal in the CKA matrix
        supports the universality hypothesis.

        Args:
            activations_a: Dict mapping layer name to (n_samples, d) activations
                from model A, collected on the same inputs.
            activations_b: Dict mapping layer name to (n_samples, d) activations
                from model B, collected on the same inputs.

        Returns:
            FeatureCorrespondence with layer-level comparison metrics.
        """
        cka_scores = self.cka.compare_layers(activations_a, activations_b)
        mean_cka = sum(cka_scores.values()) / max(len(cka_scores), 1)

        # Find best layer correspondence (for each layer in A, best match in B)
        names_a = list(activations_a.keys())
        names_b = list(activations_b.keys())
        layer_correspondence = {}
        for na in names_a:
            best_nb = max(
                names_b,
                key=lambda nb: cka_scores.get((na, nb), -1.0),
            )
            layer_correspondence[na] = best_nb

        # Use first-layer activations for MNN (dummy since MNN needs feature dirs)
        first_a = list(activations_a.values())[0]
        first_b = list(activations_b.values())[0]
        if first_a.dim() == 3:
            first_a = first_a.reshape(-1, first_a.size(-1))
        if first_b.dim() == 3:
            first_b = first_b.reshape(-1, first_b.size(-1))

        # Transpose to treat neurons as "features" for MNN
        mnn_result = self.mnn.find_pairs(first_a.T, first_b.T)

        return FeatureCorrespondence(
            cka_scores=cka_scores,
            mnn_result=mnn_result,
            mean_cka=mean_cka,
            universality_score=mean_cka,
            layer_correspondence=layer_correspondence,
        )

    def _activation_correlation(
        self,
        acts_a: Tensor,
        acts_b: Tensor,
    ) -> Tensor:
        """Compute pairwise correlation between feature activations.

        Args:
            acts_a: (n_samples, d_a) feature activations from model A.
            acts_b: (n_samples, d_b) feature activations from model B.

        Returns:
            (d_a, d_b) correlation matrix.
        """
        # Center
        acts_a = acts_a - acts_a.mean(dim=0, keepdim=True)
        acts_b = acts_b - acts_b.mean(dim=0, keepdim=True)

        # Normalize
        std_a = acts_a.std(dim=0, keepdim=True).clamp(min=1e-8)
        std_b = acts_b.std(dim=0, keepdim=True).clamp(min=1e-8)

        acts_a = acts_a / std_a
        acts_b = acts_b / std_b

        return (acts_a.T @ acts_b) / acts_a.size(0)

    def _compute_universality_score(
        self,
        cka_score: float,
        mnn_result: MNNResult,
        act_corr: Optional[Tensor],
    ) -> float:
        """Compute a composite universality score.

        Combines CKA, MNN fraction, and MNN similarity into a single score.
        Weights are chosen to balance geometric and functional similarity.

        Args:
            cka_score: CKA similarity between the representations.
            mnn_result: Mutual nearest neighbor analysis result.
            act_corr: Optional activation correlation matrix.

        Returns:
            Composite universality score in [0, 1].
        """
        # Weighted combination
        score = 0.4 * cka_score + 0.3 * mnn_result.fraction_matched + 0.3 * mnn_result.mean_similarity

        # Boost if activation correlations are high
        if act_corr is not None:
            max_corr_per_feature = act_corr.abs().max(dim=1).values
            mean_max_corr = max_corr_per_feature.mean().item()
            score = 0.5 * score + 0.5 * mean_max_corr

        return min(max(score, 0.0), 1.0)
