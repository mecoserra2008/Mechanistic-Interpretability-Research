"""Backdoor / sleeper agent detection via interpretability.

Sleeper agent models are trained to behave benignly under most inputs
but to exhibit dangerous behavior when a specific trigger is present
(e.g., a keyword or time stamp). Hubinger et al. (2024) showed that
such backdoors can survive safety fine-tuning.

This module provides interpretability-based detection methods:
1. **Activation anomaly detection**: backdoored inputs produce
   activations that are statistically different from clean inputs
   at specific layers.
2. **Residual stream divergence**: the residual stream diverges from
   the "normal" distribution at the layer where the backdoor fires.
3. **Feature firing anomalies**: specific SAE features fire only on
   trigger inputs, revealing the backdoor's internal structure.

Reference:
    Hubinger et al., "Sleeper Agents: Training Deceptive LLMs that
    Persist Through Safety Training" (2024)
    https://arxiv.org/abs/2401.05566
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer


@dataclass
class BackdoorReport:
    """Report from backdoor detection.

    Attributes:
        backdoor_detected: Whether statistical anomalies were found.
        anomaly_scores: Per-layer anomaly scores.
        suspicious_layers: Layers with highest anomaly scores.
        anomaly_threshold: Threshold used for detection.
        p_value: Approximate significance level.
    """

    backdoor_detected: bool
    anomaly_scores: Dict[str, float]
    suspicious_layers: List[str]
    anomaly_threshold: float
    p_value: float = 1.0


class BackdoorDetector:
    """Detect backdoors via activation anomaly analysis.

    Args:
        model: HookedTransformer under investigation.
        anomaly_threshold: Z-score threshold for anomaly detection.
    """

    def __init__(
        self,
        model: HookedTransformer,
        anomaly_threshold: float = 3.0,
    ) -> None:
        self.model = model
        self.anomaly_threshold = anomaly_threshold

    @torch.no_grad()
    def detect_via_anomaly(
        self,
        clean_tokens: Tensor,
        suspicious_tokens: Tensor,
        hook_filter: str = "hook_resid_post",
    ) -> BackdoorReport:
        """Detect backdoors by comparing activation distributions.

        Compares mean and variance of residual stream activations
        between clean and suspicious inputs. Large mismatches at
        a specific layer indicate a potential backdoor trigger.

        Args:
            clean_tokens: (n_clean, seq_len) normal input tokens.
            suspicious_tokens: (n_susp, seq_len) tokens possibly
                containing a trigger.
            hook_filter: Substring to select hook points.

        Returns:
            BackdoorReport with per-layer anomaly scores.
        """
        _, clean_cache = self.model.run_with_cache(clean_tokens)
        _, susp_cache = self.model.run_with_cache(suspicious_tokens)

        scores: Dict[str, float] = {}
        for hook_name in clean_cache:
            if hook_filter not in hook_name:
                continue
            if hook_name not in susp_cache:
                continue

            clean_act = clean_cache[hook_name]
            susp_act = susp_cache[hook_name]

            if clean_act.dim() == 3:
                clean_flat = clean_act.reshape(-1, clean_act.size(-1))
                susp_flat = susp_act.reshape(-1, susp_act.size(-1))
            else:
                clean_flat = clean_act
                susp_flat = susp_act

            # Z-score of per-dimension mean difference
            clean_mean = clean_flat.mean(dim=0)
            clean_std = clean_flat.std(dim=0).clamp(min=1e-8)
            susp_mean = susp_flat.mean(dim=0)

            z_scores = (susp_mean - clean_mean).abs() / clean_std
            max_z = z_scores.max().item()
            scores[hook_name] = max_z

        suspicious = [
            name for name, score in scores.items()
            if score > self.anomaly_threshold
        ]

        backdoor_detected = len(suspicious) > 0

        # Rough p-value approximation (one-tailed normal)
        max_score = max(scores.values()) if scores else 0.0
        # Very rough: z > 3 -> p < 0.003
        p_value = 2.0 * (1.0 - self._normal_cdf(max_score))

        return BackdoorReport(
            backdoor_detected=backdoor_detected,
            anomaly_scores=scores,
            suspicious_layers=sorted(
                suspicious, key=lambda n: scores[n], reverse=True,
            ),
            anomaly_threshold=self.anomaly_threshold,
            p_value=p_value,
        )

    @torch.no_grad()
    def detect_via_sae_features(
        self,
        clean_tokens: Tensor,
        suspicious_tokens: Tensor,
        sae,
        hook_name: str,
        rare_threshold: float = 0.05,
    ) -> Dict[int, float]:
        """Detect backdoors by finding SAE features that fire only on triggers.

        Args:
            clean_tokens: Normal inputs.
            suspicious_tokens: Suspicious inputs.
            sae: A trained SAE at the given hook point.
            hook_name: Hook point for the SAE.
            rare_threshold: Max firing rate on clean data to qualify.

        Returns:
            Dict mapping feature indices to trigger-selectivity score.
        """
        _, clean_cache = self.model.run_with_cache(clean_tokens)
        _, susp_cache = self.model.run_with_cache(suspicious_tokens)

        clean_act = clean_cache[hook_name]
        susp_act = susp_cache[hook_name]

        if clean_act.dim() == 3:
            clean_act = clean_act.reshape(-1, clean_act.size(-1))
            susp_act = susp_act.reshape(-1, susp_act.size(-1))

        clean_features = sae.encode(clean_act)
        susp_features = sae.encode(susp_act)

        clean_rate = (clean_features > 0).float().mean(dim=0)
        susp_rate = (susp_features > 0).float().mean(dim=0)

        trigger_features: Dict[int, float] = {}
        for idx in range(clean_features.size(-1)):
            if clean_rate[idx].item() < rare_threshold:
                selectivity = susp_rate[idx].item() - clean_rate[idx].item()
                if selectivity > rare_threshold:
                    trigger_features[idx] = selectivity
        return dict(sorted(
            trigger_features.items(), key=lambda kv: kv[1], reverse=True,
        ))

    def _normal_cdf(self, z: float) -> float:
        """Approximate standard normal CDF."""
        import math
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))
