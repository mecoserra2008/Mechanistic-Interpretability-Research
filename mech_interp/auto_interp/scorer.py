"""Automated interpretability scoring for SAE features.

Scores the interpretability of learned features using several
programmatic metrics that don't require human judgment:

1. **Activation Sharpness**: Monosemantic features have sharp, bimodal
   activation distributions (either strongly on or completely off).
2. **Decoder Weight Specificity**: Interpretable features have decoder
   weights concentrated in a few dimensions, not spread diffusely.
3. **Activation Consistency**: Features that fire consistently on similar
   inputs are more likely to be interpretable.
4. **Reconstruction Fidelity**: Features that contribute meaningfully to
   reconstruction are more likely to represent real concepts.
5. **Polysemanticity Score**: Features that co-activate with many
   different patterns are likely polysemantic.

Open hypothesis:
    These automated scores correlate with human interpretability ratings
    at r > 0.7, suggesting automated evaluation can partially replace
    expensive human annotation for large-scale SAE analysis.

Reference:
    "Scaling Monosemanticity" (Anthropic, 2024)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import logging

import torch
import torch.nn.functional as F
from torch import Tensor

from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

logger = logging.getLogger(__name__)

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class FeatureInterpretabilityReport:
    """Interpretability report for a single SAE feature.

    Attributes:
        feature_idx: Index of the feature.
        sharpness_score: How bimodal the activation distribution is [0,1].
        specificity_score: How concentrated decoder weights are [0,1].
        consistency_score: Activation consistency across similar inputs [0,1].
        reconstruction_score: Contribution to reconstruction quality [0,1].
        polysemanticity_score: Degree of polysemantic behavior [0,1].
            Lower is better (more monosemantic).
        composite_score: Weighted combination of all scores [0,1].
        firing_rate: Fraction of inputs where the feature fires.
        mean_activation: Mean activation when active.
    """

    feature_idx: int
    sharpness_score: float
    specificity_score: float
    consistency_score: float
    reconstruction_score: float
    polysemanticity_score: float
    composite_score: float
    firing_rate: float
    mean_activation: float


class InterpretabilityScorer:
    """Score the interpretability of SAE features automatically.

    Provides a battery of automated tests that together predict whether
    a feature is interpretable by humans. Features scoring high on these
    metrics are strong candidates for representing real, monosemantic
    concepts.

    Args:
        sae: Trained sparse autoencoder.
        sharpness_weight: Weight for sharpness in composite score.
        specificity_weight: Weight for specificity in composite score.
        consistency_weight: Weight for consistency in composite score.
        reconstruction_weight: Weight for reconstruction in composite score.
        polysemanticity_weight: Weight for polysemanticity (negative) in composite.
    """

    def __init__(
        self,
        sae: SAEModel,
        sharpness_weight: float = 0.2,
        specificity_weight: float = 0.2,
        consistency_weight: float = 0.2,
        reconstruction_weight: float = 0.2,
        polysemanticity_weight: float = 0.2,
    ) -> None:
        self.sae = sae
        self.sae.eval()
        self.weights = {
            "sharpness": sharpness_weight,
            "specificity": specificity_weight,
            "consistency": consistency_weight,
            "reconstruction": reconstruction_weight,
            "polysemanticity": polysemanticity_weight,
        }

    @torch.no_grad()
    def score_all_features(
        self,
        activations: Tensor,
        top_k: Optional[int] = None,
    ) -> List[FeatureInterpretabilityReport]:
        """Score all features in the SAE.

        Args:
            activations: (n_samples, d_model) model activations.
            top_k: If set, only score the top-k most active features.

        Returns:
            List of FeatureInterpretabilityReport, sorted by composite score.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        features = self.sae.encode(activations)
        d_sae = features.size(-1)

        # Pre-compute decoder weights
        decoder_weights = self.sae.W_dec.data

        # Pre-compute firing rates
        firing_rates = (features > 0).float().mean(dim=0)

        # Select features to score
        if top_k is not None:
            _, top_indices = torch.topk(firing_rates, min(top_k, d_sae))
            feature_indices = top_indices.tolist()
        else:
            feature_indices = list(range(d_sae))

        reports = []
        for idx in feature_indices:
            report = self._score_feature(
                idx, features, decoder_weights, activations, firing_rates
            )
            reports.append(report)

        reports.sort(key=lambda r: r.composite_score, reverse=True)
        return reports

    @torch.no_grad()
    def score_feature(
        self,
        feature_idx: int,
        activations: Tensor,
    ) -> FeatureInterpretabilityReport:
        """Score a single feature.

        Args:
            feature_idx: Index of the feature to score.
            activations: (n_samples, d_model) model activations.

        Returns:
            FeatureInterpretabilityReport for this feature.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        features = self.sae.encode(activations)
        decoder_weights = self.sae.W_dec.data
        firing_rates = (features > 0).float().mean(dim=0)

        return self._score_feature(
            feature_idx, features, decoder_weights, activations, firing_rates
        )

    def _score_feature(
        self,
        idx: int,
        features: Tensor,
        decoder_weights: Tensor,
        activations: Tensor,
        firing_rates: Tensor,
    ) -> FeatureInterpretabilityReport:
        """Compute all scores for a single feature.

        Args:
            idx: Feature index.
            features: (n_samples, d_sae) encoded features.
            decoder_weights: (d_sae, d_model) decoder weights.
            activations: (n_samples, d_model) original activations.
            firing_rates: (d_sae,) per-feature firing rates.

        Returns:
            FeatureInterpretabilityReport.
        """
        feat = features[:, idx]
        active_mask = feat > 0
        fr = firing_rates[idx].item()

        # 1. Sharpness: bimodality of activation distribution
        sharpness = self._sharpness_score(feat)

        # 2. Specificity: concentration of decoder weights
        specificity = self._specificity_score(decoder_weights[idx])

        # 3. Consistency: similarity of inputs that activate the feature
        consistency = self._consistency_score(activations, active_mask)

        # 4. Reconstruction contribution
        reconstruction = self._reconstruction_score(
            feat, decoder_weights[idx], activations
        )

        # 5. Polysemanticity
        polysemanticity = self._polysemanticity_score(
            features, idx, activations
        )

        # Composite score
        composite = (
            self.weights["sharpness"] * sharpness
            + self.weights["specificity"] * specificity
            + self.weights["consistency"] * consistency
            + self.weights["reconstruction"] * reconstruction
            + self.weights["polysemanticity"] * (1 - polysemanticity)
        )

        mean_act = feat[active_mask].mean().item() if active_mask.any() else 0.0

        return FeatureInterpretabilityReport(
            feature_idx=idx,
            sharpness_score=sharpness,
            specificity_score=specificity,
            consistency_score=consistency,
            reconstruction_score=reconstruction,
            polysemanticity_score=polysemanticity,
            composite_score=composite,
            firing_rate=fr,
            mean_activation=mean_act,
        )

    def _sharpness_score(self, feat: Tensor) -> float:
        """Score the bimodality of a feature's activation distribution.

        A monosemantic feature should have a clear on/off distinction:
        mostly zero activations with a separated cluster of non-zero values.

        Args:
            feat: (n_samples,) feature activations.

        Returns:
            Sharpness score in [0, 1].
        """
        active = feat[feat > 0]
        if active.numel() < 2:
            return 0.0

        # Coefficient of variation of active values (lower = sharper peak)
        cv = active.std() / (active.mean() + 1e-8)
        # Kurtosis of active distribution (higher = sharper)
        if active.numel() > 3:
            centered = active - active.mean()
            kurtosis = (centered.pow(4).mean() / (centered.pow(2).mean().pow(2) + 1e-8)).item()
            kurtosis_score = min(kurtosis / 10.0, 1.0)
        else:
            kurtosis_score = 0.5

        # Combine: high kurtosis + low CV = sharp
        sharpness = 0.5 * (1 - min(cv.item(), 1.0)) + 0.5 * kurtosis_score
        return max(min(sharpness, 1.0), 0.0)

    def _specificity_score(self, decoder_col: Tensor) -> float:
        """Score how concentrated the decoder weights are.

        Interpretable features typically write to a small number of
        output dimensions (concentrated decoder vector), rather than
        diffusely across all dimensions.

        Args:
            decoder_col: (d_model,) decoder weight vector for this feature.

        Returns:
            Specificity score in [0, 1].
        """
        # Use entropy of squared weight distribution as specificity measure
        weights_sq = decoder_col.pow(2)
        weights_sq = weights_sq / (weights_sq.sum() + 1e-8)

        # Shannon entropy (lower = more concentrated = higher specificity)
        entropy = -(weights_sq * (weights_sq + 1e-10).log()).sum().item()
        max_entropy = torch.log(torch.tensor(float(decoder_col.numel()))).item()

        specificity = 1.0 - entropy / (max_entropy + 1e-8)
        return max(min(specificity, 1.0), 0.0)

    def _consistency_score(
        self,
        activations: Tensor,
        active_mask: Tensor,
    ) -> float:
        """Score how consistent the inputs are that activate this feature.

        A monosemantic feature should fire on semantically similar inputs,
        which should have similar activation vectors.

        Args:
            activations: (n_samples, d_model) original model activations.
            active_mask: (n_samples,) boolean mask of active samples.

        Returns:
            Consistency score in [0, 1].
        """
        active_acts = activations[active_mask]
        if active_acts.size(0) < 2:
            return 0.0

        # Limit computation for large datasets
        if active_acts.size(0) > 500:
            indices = torch.randperm(active_acts.size(0))[:500]
            active_acts = active_acts[indices]

        # Mean pairwise cosine similarity among activating inputs
        normed = active_acts / (active_acts.norm(dim=1, keepdim=True) + 1e-8)
        sim_matrix = normed @ normed.T
        n = sim_matrix.size(0)

        # Exclude diagonal
        mask = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
        mean_sim = sim_matrix[mask].mean().item()

        return max(min(mean_sim, 1.0), 0.0)

    def _reconstruction_score(
        self,
        feat: Tensor,
        decoder_col: Tensor,
        activations: Tensor,
    ) -> float:
        """Score how much this feature contributes to reconstruction.

        Args:
            feat: (n_samples,) feature activations.
            decoder_col: (d_model,) decoder weight vector.
            activations: (n_samples, d_model) original activations.

        Returns:
            Reconstruction score in [0, 1].
        """
        # Reconstruction from this single feature
        feature_contrib = feat.unsqueeze(1) * decoder_col.unsqueeze(0)

        # Correlation between feature contribution and original activations
        corr = F.cosine_similarity(
            feature_contrib.mean(dim=0, keepdim=True),
            activations.mean(dim=0, keepdim=True),
        ).item()

        return max(min(abs(corr), 1.0), 0.0)

    def _polysemanticity_score(
        self,
        features: Tensor,
        idx: int,
        activations: Tensor,
    ) -> float:
        """Score the degree of polysemantic behavior.

        A polysemantic feature activates on multiple distinct clusters
        of inputs. We detect this by clustering the activating inputs
        and measuring cluster separation.

        Args:
            features: (n_samples, d_sae) all feature activations.
            idx: Feature index being scored.
            activations: (n_samples, d_model) original activations.

        Returns:
            Polysemanticity score in [0, 1]. Lower is better (more monosemantic).
        """
        feat = features[:, idx]
        active_mask = feat > 0
        active_acts = activations[active_mask]

        if active_acts.size(0) < 10:
            return 0.0

        # Count how many other features co-activate
        active_features = features[active_mask]
        co_activation_counts = (active_features > 0).float().sum(dim=0)
        co_activation_counts[idx] = 0

        # High co-activation with many features suggests polysemanticity
        n_coactive = (co_activation_counts > active_acts.size(0) * 0.1).sum().item()
        max_possible = features.size(1) - 1

        return min(n_coactive / max(max_possible * 0.1, 1.0), 1.0)
