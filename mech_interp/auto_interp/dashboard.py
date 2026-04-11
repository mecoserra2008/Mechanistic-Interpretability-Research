"""Feature dashboards: aggregate interpretability info per SAE feature.

For each feature in a trained SAE, a feature dashboard collects the
diagnostic information needed for human inspection:

- Maximum activating examples (tokens where the feature fires most)
- Activation histogram
- Logit attribution: which output tokens does this feature promote?
- Co-occurring features
- Layer/position statistics

This is the data structure that feeds visualization libraries like
SAE-Vis and NeuronPedia.

Reference:
    Bricken et al., "Towards Monosemanticity" (Anthropic, 2023) -
    feature dashboards and inspection methodology
    SAE-Vis library (https://github.com/callummcdougall/sae_vis)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class MaxActivatingExample:
    """A single maximum-activating example for a feature.

    Attributes:
        activation: The feature's activation value.
        token_id: The token at the activating position.
        position: Position within the sequence.
        sequence: The full sequence (for context).
    """

    activation: float
    token_id: int
    position: int
    sequence: List[int] = field(default_factory=list)


@dataclass
class FeatureDashboard:
    """Comprehensive inspection data for one SAE feature.

    Attributes:
        feature_idx: Index in the SAE dictionary.
        firing_rate: Fraction of tokens where feature is active.
        mean_activation: Mean of non-zero activations.
        max_activation: Maximum activation seen.
        top_examples: Top max-activating examples.
        top_positive_logits: Token ids this feature promotes, with
            their logit contributions.
        top_negative_logits: Token ids this feature suppresses.
        activation_histogram: Binned activation histogram.
        histogram_edges: Bin edges for the histogram.
        cooccurring_features: Other feature indices that tend to
            co-activate with this one.
    """

    feature_idx: int
    firing_rate: float = 0.0
    mean_activation: float = 0.0
    max_activation: float = 0.0
    top_examples: List[MaxActivatingExample] = field(default_factory=list)
    top_positive_logits: List[Tuple[int, float]] = field(default_factory=list)
    top_negative_logits: List[Tuple[int, float]] = field(default_factory=list)
    activation_histogram: List[int] = field(default_factory=list)
    histogram_edges: List[float] = field(default_factory=list)
    cooccurring_features: List[Tuple[int, float]] = field(default_factory=list)


class FeatureDashboardBuilder:
    """Build feature dashboards for inspection.

    Args:
        sae: The SAE whose features to dashboard.
        model: Optional HookedTransformer for logit attribution.
    """

    def __init__(
        self,
        sae: SAEModel,
        model: Optional[HookedTransformer] = None,
    ) -> None:
        self.sae = sae
        self.model = model

    @torch.no_grad()
    def build(
        self,
        activations: Tensor,
        tokens: Optional[Tensor] = None,
        feature_indices: Optional[List[int]] = None,
        top_k_examples: int = 10,
        top_k_logits: int = 10,
        n_hist_bins: int = 20,
    ) -> List[FeatureDashboard]:
        """Build dashboards for the specified features.

        Args:
            activations: (n, d_model) or (batch, seq, d_model) activations.
            tokens: Optional (batch, seq) tokens for context display.
            feature_indices: Features to build. If None, all features.
            top_k_examples: Number of max-activating examples per feature.
            top_k_logits: Number of top tokens for logit attribution.
            n_hist_bins: Number of histogram bins.

        Returns:
            List of FeatureDashboard, one per requested feature.
        """
        is_3d = activations.dim() == 3
        if is_3d:
            batch, seq, d_model = activations.shape
            flat = activations.reshape(-1, d_model)
            flat_tokens = tokens.reshape(-1) if tokens is not None else None
        else:
            batch, seq = activations.size(0), 1
            flat = activations
            flat_tokens = tokens.reshape(-1) if tokens is not None else None
            d_model = flat.size(-1)

        features = self.sae.encode(flat)
        d_sae = features.size(-1)

        if feature_indices is None:
            feature_indices = list(range(d_sae))

        dashboards = []
        for idx in feature_indices:
            feat_col = features[:, idx]
            dashboard = FeatureDashboard(feature_idx=idx)
            dashboard.firing_rate = (feat_col > 0).float().mean().item()
            active = feat_col[feat_col > 0]
            if active.numel() > 0:
                dashboard.mean_activation = active.mean().item()
                dashboard.max_activation = active.max().item()

            # Top examples
            n_top = min(top_k_examples, feat_col.size(0))
            top_vals, top_idx = torch.topk(feat_col, n_top)
            for v, i in zip(top_vals.tolist(), top_idx.tolist()):
                if v <= 0:
                    continue
                example = MaxActivatingExample(
                    activation=v,
                    token_id=int(flat_tokens[i].item()) if flat_tokens is not None else -1,
                    position=i % seq,
                )
                if tokens is not None and is_3d:
                    batch_idx = i // seq
                    example.sequence = tokens[batch_idx].tolist()
                dashboard.top_examples.append(example)

            # Logit attribution
            if self.model is not None:
                pos, neg = self._logit_attribution(idx, top_k_logits)
                dashboard.top_positive_logits = pos
                dashboard.top_negative_logits = neg

            # Histogram
            hist, edges = self._compute_histogram(feat_col, n_hist_bins)
            dashboard.activation_histogram = hist
            dashboard.histogram_edges = edges

            # Co-occurrence (top 5 features)
            dashboard.cooccurring_features = self._compute_cooccurrence(
                features, idx, top_k=5,
            )

            dashboards.append(dashboard)

        return dashboards

    def _logit_attribution(
        self, feature_idx: int, top_k: int,
    ) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
        """Compute the logit contribution of a feature to vocabulary.

        Uses the direct path: feature direction -> unembedding -> logits.
        """
        if self.model is None:
            return [], []
        dec_row = self.sae.W_dec[feature_idx]  # (d_model,)
        # Get the unembedding matrix
        try:
            W_U = self.model.unembed.W_U.data  # (d_model, vocab)
            logit_contrib = dec_row @ W_U  # (vocab,)
        except AttributeError:
            return [], []

        pos_vals, pos_idx = torch.topk(logit_contrib, top_k)
        neg_vals, neg_idx = torch.topk(-logit_contrib, top_k)

        pos_list = [
            (int(i), float(v)) for v, i in zip(pos_vals.tolist(), pos_idx.tolist())
        ]
        neg_list = [
            (int(i), float(-v)) for v, i in zip(neg_vals.tolist(), neg_idx.tolist())
        ]
        return pos_list, neg_list

    def _compute_histogram(
        self, values: Tensor, n_bins: int,
    ) -> Tuple[List[int], List[float]]:
        """Compute a histogram of activation values."""
        active = values[values > 0]
        if active.numel() == 0:
            return [0] * n_bins, [0.0] * (n_bins + 1)
        hist = torch.histogram(active, bins=n_bins)
        return hist.hist.long().tolist(), hist.bin_edges.tolist()

    def _compute_cooccurrence(
        self, features: Tensor, idx: int, top_k: int,
    ) -> List[Tuple[int, float]]:
        """Find features that tend to co-activate with this one."""
        active_mask = features[:, idx] > 0
        if active_mask.sum() == 0:
            return []

        cooccur_features = (features[active_mask] > 0).float().mean(dim=0)
        cooccur_features[idx] = 0.0
        if cooccur_features.numel() == 0:
            return []

        k = min(top_k, cooccur_features.size(0))
        top_vals, top_idx = torch.topk(cooccur_features, k)
        return [
            (int(i), float(v)) for v, i in zip(top_vals.tolist(), top_idx.tolist())
        ]
