"""Feature analysis utilities for trained sparse autoencoders.

After training an SAE, these tools help analyze the learned features:
- Find maximally activating examples for each feature
- Compute feature density (how often each feature fires)
- Measure inter-feature correlations
- Generate feature statistics

Reference:
    Feature analysis methodology from "Towards Monosemanticity" (Anthropic, 2023)
    and the SAE-Vis visualization library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class FeatureStats:
    """Statistics for a single SAE feature."""
    feature_idx: int
    mean_activation: float = 0.0
    max_activation: float = 0.0
    firing_rate: float = 0.0  # Fraction of inputs where feature is active
    mean_active_value: float = 0.0  # Mean activation when active


@dataclass
class MaxActivatingExample:
    """A maximally activating example for a feature."""
    activation_value: float
    token_ids: Optional[List[int]] = None
    position: int = 0
    batch_idx: int = 0


class FeatureAnalyzer:
    """Analyze features learned by a trained sparse autoencoder.

    Provides tools to understand what each feature represents by finding
    maximally activating examples, computing statistics, and measuring
    inter-feature relationships.

    Example:
        analyzer = FeatureAnalyzer(trained_sae)
        stats = analyzer.compute_feature_stats(activation_dataset)
        top_examples = analyzer.get_max_activating_examples(activation_dataset, feature_idx=42, k=10)
    """

    def __init__(self, sae: SAEModel) -> None:
        self.sae = sae
        self.sae.eval()

    @torch.no_grad()
    def get_max_activating_examples(
        self,
        activations: Tensor,
        feature_idx: int,
        k: int = 10,
        token_ids: Optional[Tensor] = None,
    ) -> List[MaxActivatingExample]:
        """Find the top-k most activating examples for a given feature.

        Args:
            activations: (n_samples, d_model) or (n_samples, seq_len, d_model) activation tensor.
            feature_idx: Index of the feature to analyze.
            k: Number of top examples to return.
            token_ids: Optional (n_samples, seq_len) token IDs for context.

        Returns:
            List of MaxActivatingExample objects sorted by activation value (descending).
        """
        has_seq = activations.dim() == 3
        if has_seq:
            n_samples, seq_len, d_model = activations.shape
            flat_acts = activations.reshape(-1, d_model)
        else:
            flat_acts = activations
            n_samples = activations.size(0)
            seq_len = 1

        features = self.sae.encode(flat_acts)
        feature_acts = features[:, feature_idx]

        top_k = min(k, len(feature_acts))
        topk_values, topk_indices = torch.topk(feature_acts, top_k)

        examples = []
        for val, idx in zip(topk_values.tolist(), topk_indices.tolist()):
            batch_idx = idx // seq_len if has_seq else idx
            position = idx % seq_len if has_seq else 0

            ex = MaxActivatingExample(
                activation_value=val,
                position=position,
                batch_idx=batch_idx,
            )
            if token_ids is not None:
                ex.token_ids = token_ids[batch_idx].tolist()

            examples.append(ex)

        return examples

    @torch.no_grad()
    def compute_feature_stats(
        self,
        activations: Tensor,
    ) -> List[FeatureStats]:
        """Compute statistics for all features across a dataset.

        Args:
            activations: (n_samples, d_model) or (n_samples, seq, d_model) tensor.

        Returns:
            List of FeatureStats, one per feature.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        features = self.sae.encode(activations)
        d_sae = features.size(-1)

        stats = []
        for i in range(d_sae):
            feat = features[:, i]
            active_mask = feat > 0
            active_values = feat[active_mask]

            stats.append(FeatureStats(
                feature_idx=i,
                mean_activation=feat.mean().item(),
                max_activation=feat.max().item(),
                firing_rate=active_mask.float().mean().item(),
                mean_active_value=active_values.mean().item() if active_values.numel() > 0 else 0.0,
            ))

        return stats

    @torch.no_grad()
    def compute_feature_density(
        self,
        activations: Tensor,
    ) -> Tensor:
        """Compute feature density (firing rate) for all features.

        Args:
            activations: (n_samples, d_model) tensor.

        Returns:
            (d_sae,) tensor of firing rates.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        features = self.sae.encode(activations)
        return (features > 0).float().mean(dim=0)

    @torch.no_grad()
    def compute_feature_correlation(
        self,
        activations: Tensor,
        top_k_features: Optional[int] = None,
    ) -> Tensor:
        """Compute pairwise correlation between feature activations.

        Args:
            activations: (n_samples, d_model) tensor.
            top_k_features: If set, only compute for the top-k most active features.

        Returns:
            (d_sae, d_sae) or (top_k, top_k) correlation matrix.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        features = self.sae.encode(activations)

        if top_k_features is not None:
            # Select most frequently active features
            density = (features > 0).float().mean(dim=0)
            _, top_indices = torch.topk(density, top_k_features)
            features = features[:, top_indices]

        # Normalize for correlation
        features = features - features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True)
        std = std.clamp(min=1e-8)
        features_normed = features / std

        corr = (features_normed.T @ features_normed) / features.size(0)
        return corr

    @torch.no_grad()
    def find_dead_features(
        self,
        activations: Tensor,
        threshold: float = 1e-6,
    ) -> List[int]:
        """Find features that never (or rarely) activate.

        Dead features are a common problem in SAE training where some dictionary
        elements never learn to represent any input pattern.

        Args:
            activations: (n_samples, d_model) tensor.
            threshold: Firing rate below this is considered "dead".

        Returns:
            List of dead feature indices.
        """
        density = self.compute_feature_density(activations)
        dead_mask = density < threshold
        return torch.where(dead_mask)[0].tolist()
