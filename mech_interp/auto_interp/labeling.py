"""Automated feature labeling via template matching.

Assigns human-readable labels to SAE features without calling an
external LLM. Uses a library of template patterns (e.g., "fires on
numbers", "fires on punctuation", "positional feature at position k")
and scores each feature against the templates based on its activation
pattern on a probe dataset.

This is a purely programmatic alternative to LLM-based labeling
(e.g., OpenAI's "Language Models Can Explain Neurons"), suitable for
scenarios where calling an external API is not practical.

Template categories:
- **Content templates**: fires on specific token types
- **Positional templates**: fires at specific sequence positions
- **Pattern templates**: fires on regular activation patterns
- **Compositional templates**: fires only when another feature fires

Reference:
    Bills et al., "Language Models Can Explain Neurons in Language
    Models" (OpenAI, 2023) - for LLM-based labeling baseline
    "Scaling Monosemanticity" (Anthropic, 2024)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class FeatureLabel:
    """A programmatic label assigned to a feature.

    Attributes:
        feature_idx: SAE feature index.
        label: Human-readable label string.
        confidence: Confidence in the label (0-1).
        evidence: List of supporting observations.
    """

    feature_idx: int
    label: str
    confidence: float
    evidence: List[str] = field(default_factory=list)


class AutomatedLabeler:
    """Assign programmatic labels to SAE features.

    Args:
        sae: The SAE whose features to label.
        token_vocab_size: Vocabulary size of the model.
    """

    def __init__(
        self,
        sae: SAEModel,
        token_vocab_size: int = 50257,
    ) -> None:
        self.sae = sae
        self.vocab_size = token_vocab_size

    @torch.no_grad()
    def label_all(
        self,
        activations: Tensor,
        tokens: Optional[Tensor] = None,
        token_categories: Optional[Dict[str, List[int]]] = None,
    ) -> List[FeatureLabel]:
        """Label every feature in the SAE.

        Args:
            activations: (batch, seq, d_model) or (n, d_model) activations.
            tokens: Optional (batch, seq) tokens corresponding to
                activations.
            token_categories: Optional dict mapping category names to
                lists of token ids that belong to that category
                (e.g., {"digits": [49, 50, ...], "punctuation": [...]}).

        Returns:
            List of FeatureLabel, one per feature.
        """
        if activations.dim() == 3:
            batch, seq, d_model = activations.shape
            flat = activations.reshape(-1, d_model)
            flat_tokens = tokens.reshape(-1) if tokens is not None else None
        else:
            flat = activations
            seq = 1
            batch = flat.size(0)
            flat_tokens = tokens.reshape(-1) if tokens is not None else None

        features = self.sae.encode(flat)
        d_sae = features.size(-1)

        labels: List[FeatureLabel] = []

        for idx in range(d_sae):
            label = self._label_feature(
                idx, features, flat_tokens, seq, token_categories,
            )
            labels.append(label)

        return labels

    def _label_feature(
        self,
        idx: int,
        features: Tensor,
        flat_tokens: Optional[Tensor],
        seq_len: int,
        token_categories: Optional[Dict[str, List[int]]],
    ) -> FeatureLabel:
        """Score templates for a single feature and pick the best match."""
        feat_col = features[:, idx]
        active_mask = feat_col > 0
        firing_rate = active_mask.float().mean().item()

        candidates: List[Tuple[str, float, List[str]]] = []

        # Dead feature
        if firing_rate < 1e-5:
            return FeatureLabel(
                feature_idx=idx,
                label="dead feature",
                confidence=1.0,
                evidence=["firing_rate < 1e-5"],
            )

        # Always-on feature
        if firing_rate > 0.95:
            candidates.append((
                "always-on bias feature",
                firing_rate,
                [f"firing_rate={firing_rate:.3f}"],
            ))

        # Positional feature
        if seq_len > 1:
            position_mask = active_mask.view(-1, seq_len)
            per_pos_rate = position_mask.float().mean(dim=0)
            if per_pos_rate.numel() > 1:
                peak_pos = per_pos_rate.argmax().item()
                peak_val = per_pos_rate[peak_pos].item()
                base_val = per_pos_rate.mean().item() + 1e-8
                if peak_val / base_val > 3.0:
                    candidates.append((
                        f"positional feature (pos={peak_pos})",
                        min(peak_val, 1.0),
                        [f"peak_rate={peak_val:.3f}"],
                    ))

        # Token-category feature
        if flat_tokens is not None and token_categories is not None:
            for category, token_ids in token_categories.items():
                cat_tensor = torch.tensor(token_ids, device=flat_tokens.device)
                cat_mask = (flat_tokens.unsqueeze(-1) == cat_tensor.unsqueeze(0)).any(dim=-1)
                if cat_mask.sum() == 0:
                    continue
                # P(feature active | token in category)
                p_given_cat = active_mask[cat_mask].float().mean().item()
                p_overall = firing_rate
                if p_given_cat > 2 * p_overall and p_given_cat > 0.1:
                    candidates.append((
                        f"fires on {category}",
                        min(p_given_cat, 1.0),
                        [
                            f"P(active | {category})={p_given_cat:.3f}",
                            f"baseline={p_overall:.3f}",
                        ],
                    ))

        # Sharp activation feature
        active_values = feat_col[active_mask]
        if active_values.numel() > 10:
            mean_a = active_values.mean().item()
            std_a = active_values.std().item()
            cv = std_a / (mean_a + 1e-8)
            if cv < 0.2:
                candidates.append((
                    "sharp / deterministic feature",
                    1.0 - cv,
                    [f"coefficient_of_variation={cv:.3f}"],
                ))

        if not candidates:
            return FeatureLabel(
                feature_idx=idx,
                label=f"generic feature (firing_rate={firing_rate:.3f})",
                confidence=0.1,
                evidence=[f"firing_rate={firing_rate:.3f}"],
            )

        candidates.sort(key=lambda t: t[1], reverse=True)
        best_label, best_conf, best_evidence = candidates[0]
        return FeatureLabel(
            feature_idx=idx,
            label=best_label,
            confidence=best_conf,
            evidence=best_evidence,
        )
