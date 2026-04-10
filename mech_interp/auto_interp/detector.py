"""Automated pattern detection in SAE feature activations.

Detects structural patterns in how features activate, providing
evidence about what concepts features might represent without
requiring natural language descriptions.

Patterns detected:
1. **Positional features**: Features that activate based on token position
2. **Frequency features**: Features that fire at consistent rates
3. **Contextual features**: Features sensitive to surrounding context
4. **Compositional features**: Features that fire only when other
   features also fire (feature AND logic)
5. **Inhibitory features**: Features that suppress other features
   (feature NOT logic)

Open hypothesis:
    The distribution of pattern types changes with layer depth:
    earlier layers have more positional/frequency features while
    later layers have more compositional/contextual features.

Reference:
    "Towards Monosemanticity" (Anthropic, 2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
from torch import Tensor

from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class DetectedPattern:
    """A detected activation pattern for a feature.

    Attributes:
        feature_idx: Index of the feature.
        pattern_type: Type of pattern detected.
        confidence: Confidence in the detection [0, 1].
        details: Additional details about the pattern.
    """

    feature_idx: int
    pattern_type: str
    confidence: float
    details: Dict[str, float] = field(default_factory=dict)


class PatternDetector:
    """Detect structural patterns in SAE feature activations.

    Analyzes activation patterns to classify features by their
    computational role, providing evidence about feature function
    without requiring semantic labels.

    Args:
        sae: Trained sparse autoencoder.
    """

    def __init__(self, sae: SAEModel) -> None:
        self.sae = sae
        self.sae.eval()

    @torch.no_grad()
    def detect_all_patterns(
        self,
        activations: Tensor,
        token_positions: Optional[Tensor] = None,
    ) -> List[DetectedPattern]:
        """Run all pattern detectors on all features.

        Args:
            activations: (n_samples, seq_len, d_model) model activations.
            token_positions: Optional (n_samples, seq_len) position indices.

        Returns:
            List of detected patterns across all features.
        """
        if activations.dim() == 2:
            activations = activations.unsqueeze(1)

        n_samples, seq_len, d_model = activations.shape
        flat_acts = activations.reshape(-1, d_model)
        features = self.sae.encode(flat_acts)
        features_3d = features.reshape(n_samples, seq_len, -1)
        d_sae = features.size(-1)

        all_patterns = []

        for idx in range(d_sae):
            feat_3d = features_3d[:, :, idx]

            # Skip dead features
            if (feat_3d > 0).float().mean() < 1e-5:
                continue

            # Positional pattern
            pos_pattern = self._detect_positional(feat_3d, idx)
            if pos_pattern is not None:
                all_patterns.append(pos_pattern)

            # Frequency pattern
            freq_pattern = self._detect_frequency(feat_3d, idx)
            if freq_pattern is not None:
                all_patterns.append(freq_pattern)

            # Contextual pattern
            ctx_pattern = self._detect_contextual(feat_3d, idx)
            if ctx_pattern is not None:
                all_patterns.append(ctx_pattern)

        # Compositional patterns (need all features)
        comp_patterns = self._detect_compositional(features_3d)
        all_patterns.extend(comp_patterns)

        # Inhibitory patterns
        inhib_patterns = self._detect_inhibitory(features_3d)
        all_patterns.extend(inhib_patterns)

        return all_patterns

    def _detect_positional(
        self,
        feat_3d: Tensor,
        feature_idx: int,
    ) -> Optional[DetectedPattern]:
        """Detect whether a feature is position-dependent.

        A positional feature fires primarily at specific token positions,
        regardless of the token content.

        Args:
            feat_3d: (n_samples, seq_len) feature activations.
            feature_idx: Feature index.

        Returns:
            DetectedPattern if positional, None otherwise.
        """
        # Mean activation per position
        pos_means = feat_3d.mean(dim=0)  # (seq_len,)

        if pos_means.sum() < 1e-8:
            return None

        # Normalized positional distribution
        pos_dist = pos_means / (pos_means.sum() + 1e-8)

        # Entropy of positional distribution (low = positional)
        entropy = -(pos_dist * (pos_dist + 1e-10).log()).sum().item()
        max_entropy = torch.log(torch.tensor(float(feat_3d.size(1)))).item()
        normalized_entropy = entropy / (max_entropy + 1e-8)

        # Low entropy = strong positional pattern
        confidence = 1.0 - normalized_entropy

        if confidence > 0.5:
            peak_pos = pos_means.argmax().item()
            return DetectedPattern(
                feature_idx=feature_idx,
                pattern_type="positional",
                confidence=confidence,
                details={
                    "peak_position": float(peak_pos),
                    "entropy": entropy,
                    "peak_activation": pos_means.max().item(),
                },
            )
        return None

    def _detect_frequency(
        self,
        feat_3d: Tensor,
        feature_idx: int,
    ) -> Optional[DetectedPattern]:
        """Detect whether a feature fires at a consistent rate.

        A frequency feature fires with similar probability across all
        inputs and positions, suggesting it encodes a global property.

        Args:
            feat_3d: (n_samples, seq_len) feature activations.
            feature_idx: Feature index.

        Returns:
            DetectedPattern if frequency-based, None otherwise.
        """
        # Per-sample firing rate
        per_sample_rate = (feat_3d > 0).float().mean(dim=1)

        if per_sample_rate.mean() < 1e-5:
            return None

        # Low variance in per-sample firing rate = frequency feature
        cv = per_sample_rate.std() / (per_sample_rate.mean() + 1e-8)
        confidence = max(1.0 - cv.item(), 0.0)

        if confidence > 0.7:
            return DetectedPattern(
                feature_idx=feature_idx,
                pattern_type="frequency",
                confidence=confidence,
                details={
                    "mean_firing_rate": per_sample_rate.mean().item(),
                    "firing_rate_cv": cv.item(),
                },
            )
        return None

    def _detect_contextual(
        self,
        feat_3d: Tensor,
        feature_idx: int,
    ) -> Optional[DetectedPattern]:
        """Detect whether a feature is context-dependent.

        A contextual feature's activation at position t depends on
        the content at other positions, not just position t itself.

        Args:
            feat_3d: (n_samples, seq_len) feature activations.
            feature_idx: Feature index.

        Returns:
            DetectedPattern if contextual, None otherwise.
        """
        n_samples, seq_len = feat_3d.shape
        if seq_len < 3:
            return None

        # Check if feature at position t correlates with neighboring positions
        center = feat_3d[:, 1:-1]  # (n_samples, seq_len-2)
        left = feat_3d[:, :-2]
        right = feat_3d[:, 2:]

        if center.std() < 1e-8:
            return None

        # Correlation with neighbors
        def _corr(a: Tensor, b: Tensor) -> float:
            a_c = a - a.mean()
            b_c = b - b.mean()
            return (
                (a_c * b_c).mean() / (a_c.std() * b_c.std() + 1e-8)
            ).item()

        left_corr = _corr(center.reshape(-1), left.reshape(-1))
        right_corr = _corr(center.reshape(-1), right.reshape(-1))

        context_score = (abs(left_corr) + abs(right_corr)) / 2

        if context_score > 0.3:
            return DetectedPattern(
                feature_idx=feature_idx,
                pattern_type="contextual",
                confidence=min(context_score, 1.0),
                details={
                    "left_correlation": left_corr,
                    "right_correlation": right_corr,
                },
            )
        return None

    def _detect_compositional(
        self,
        features_3d: Tensor,
    ) -> List[DetectedPattern]:
        """Detect compositional (AND) relationships between features.

        Compositional features fire only when specific other features
        also fire, suggesting they represent conjunctions of simpler concepts.

        Args:
            features_3d: (n_samples, seq_len, d_sae) feature activations.

        Returns:
            List of DetectedPatterns for compositional features.
        """
        n_samples, seq_len, d_sae = features_3d.shape
        flat = features_3d.reshape(-1, d_sae)

        # Binary activation matrix
        active = (flat > 0).float()
        firing_rates = active.mean(dim=0)

        patterns = []

        # Check top features for compositional dependencies
        active_features = torch.where(firing_rates > 0.01)[0]
        if active_features.numel() < 2:
            return patterns

        # Limit to top features for computational tractability
        if active_features.numel() > 50:
            _, top_idx = torch.topk(firing_rates[active_features], 50)
            active_features = active_features[top_idx]

        for i_pos in range(active_features.numel()):
            i = active_features[i_pos].item()
            for j_pos in range(i_pos + 1, active_features.numel()):
                j = active_features[j_pos].item()

                # Check if feature i fires mostly when j also fires
                i_active = active[:, i]
                j_active = active[:, j]
                both_active = (i_active * j_active).sum()

                conditional_i_given_j = both_active / (j_active.sum() + 1e-8)
                conditional_j_given_i = both_active / (i_active.sum() + 1e-8)

                # Strong conditional dependence suggests composition
                if conditional_i_given_j > 0.8:
                    patterns.append(DetectedPattern(
                        feature_idx=i,
                        pattern_type="compositional",
                        confidence=conditional_i_given_j.item(),
                        details={
                            "depends_on": float(j),
                            "conditional_prob": conditional_i_given_j.item(),
                        },
                    ))

                if conditional_j_given_i > 0.8:
                    patterns.append(DetectedPattern(
                        feature_idx=j,
                        pattern_type="compositional",
                        confidence=conditional_j_given_i.item(),
                        details={
                            "depends_on": float(i),
                            "conditional_prob": conditional_j_given_i.item(),
                        },
                    ))

        return patterns

    def _detect_inhibitory(
        self,
        features_3d: Tensor,
    ) -> List[DetectedPattern]:
        """Detect inhibitory relationships between features.

        Feature i inhibits feature j if j almost never fires when i fires
        (strong negative correlation), despite both having reasonable
        individual firing rates.

        Args:
            features_3d: (n_samples, seq_len, d_sae) feature activations.

        Returns:
            List of DetectedPatterns for inhibitory relationships.
        """
        n_samples, seq_len, d_sae = features_3d.shape
        flat = features_3d.reshape(-1, d_sae)

        active = (flat > 0).float()
        firing_rates = active.mean(dim=0)

        patterns = []
        active_features = torch.where(firing_rates > 0.01)[0]

        if active_features.numel() < 2:
            return patterns

        if active_features.numel() > 50:
            _, top_idx = torch.topk(firing_rates[active_features], 50)
            active_features = active_features[top_idx]

        for i_pos in range(active_features.numel()):
            i = active_features[i_pos].item()
            for j_pos in range(i_pos + 1, active_features.numel()):
                j = active_features[j_pos].item()

                i_active = active[:, i]
                j_active = active[:, j]
                both = (i_active * j_active).sum()

                expected = i_active.mean() * j_active.mean() * flat.size(0)

                if expected > 5:  # Enough expected co-activations
                    ratio = both / (expected + 1e-8)
                    if ratio < 0.2:  # Much less co-activation than expected
                        patterns.append(DetectedPattern(
                            feature_idx=i,
                            pattern_type="inhibitory",
                            confidence=1.0 - ratio.item(),
                            details={
                                "inhibits": float(j),
                                "observed_to_expected_ratio": ratio.item(),
                            },
                        ))

        return patterns
