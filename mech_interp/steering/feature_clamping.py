"""Feature clamping via SAE encode-modify-decode.

Feature clamping provides more precise control than activation steering
by operating in the SAE feature space rather than the residual stream.
The procedure:
1. Encode the residual stream activation through the SAE
2. Modify specific feature activations (clamp to values, zero out, amplify)
3. Decode back to the residual stream

This provides per-feature control that respects the dictionary structure,
avoiding interference between features.

Open hypothesis:
    Feature clamping produces more targeted effects than activation
    steering because it operates in the (approximately) orthogonal
    feature basis rather than the entangled neuron basis.

Reference:
    Templeton et al., "Scaling Monosemanticity" (Anthropic, 2024) -
    Feature clamping experiments on Claude 3 Sonnet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

import logging

import torch
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

logger = logging.getLogger(__name__)

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]
MetricFn = Callable[[Tensor], Tensor]


@dataclass
class ClampSpec:
    """Specification for clamping a single feature.

    Attributes:
        feature_idx: Index of the SAE feature.
        value: Target activation value. None means zero-out.
        mode: Clamping mode:
            - "set": Force to exact value
            - "min": Clamp to minimum value (amplify if below)
            - "max": Clamp to maximum value (suppress if above)
            - "scale": Multiply current activation by value
    """

    feature_idx: int
    value: Optional[float] = None
    mode: str = "set"


@dataclass
class ClampingResult:
    """Result of a feature clamping experiment.

    Attributes:
        original_metric: Metric before clamping.
        clamped_metric: Metric after clamping.
        metric_change: Change in metric.
        reconstruction_error: MSE between original and clamped-then-decoded
            activations.
        feature_activation_changes: How much each clamped feature changed.
        kl_divergence: KL divergence in output distributions.
    """

    original_metric: float
    clamped_metric: float
    metric_change: float
    reconstruction_error: float
    feature_activation_changes: Dict[int, float]
    kl_divergence: float


class FeatureClamper:
    """Clamp SAE features to control model behavior precisely.

    Operates by hooking into the model, encoding activations through the
    SAE, modifying specific feature activations, and decoding back. This
    provides per-feature control over model computation.

    Args:
        model: HookedTransformer model.
        sae: Trained SAE for the target layer.
        hook_point: Hook point where the SAE was trained on.
        metric_fn: Optional metric function for evaluation.
    """

    def __init__(
        self,
        model: HookedTransformer,
        sae: SAEModel,
        hook_point: str,
        metric_fn: Optional[MetricFn] = None,
    ) -> None:
        self.model = model
        self.sae = sae
        self.sae.eval()
        self.hook_point = hook_point
        self.metric_fn = metric_fn

    @torch.no_grad()
    def clamp(
        self,
        tokens: Tensor,
        clamp_specs: List[ClampSpec],
    ) -> Tensor:
        """Run the model with feature clamping applied.

        Args:
            tokens: (batch, seq_len) input token IDs.
            clamp_specs: List of feature clamping specifications.

        Returns:
            (batch, seq_len, d_vocab) clamped logits.
        """
        def clamping_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            return self._apply_clamps(activation, clamp_specs)

        return self.model.run_with_hooks(
            tokens, fwd_hooks=[(self.hook_point, clamping_hook)]
        )

    @torch.no_grad()
    def evaluate_clamping(
        self,
        tokens: Tensor,
        clamp_specs: List[ClampSpec],
    ) -> ClampingResult:
        """Evaluate the effect of feature clamping.

        Args:
            tokens: (batch, seq_len) input token IDs.
            clamp_specs: Feature clamping specifications.

        Returns:
            ClampingResult with evaluation metrics.
        """
        # Original output
        original_logits = self.model(tokens)
        original_metric = (
            self.metric_fn(original_logits).item()
            if self.metric_fn is not None else 0.0
        )

        # Clamped output
        clamped_logits = self.clamp(tokens, clamp_specs)
        clamped_metric = (
            self.metric_fn(clamped_logits).item()
            if self.metric_fn is not None else 0.0
        )

        # Reconstruction error
        _, cache = self.model.run_with_cache(tokens)
        if self.hook_point in cache:
            original_acts = cache[self.hook_point]
            clamped_acts = self._apply_clamps(original_acts, clamp_specs)
            recon_error = (original_acts - clamped_acts).pow(2).mean().item()
        else:
            recon_error = 0.0

        # Feature activation changes
        feature_changes = {}
        if self.hook_point in cache:
            original_acts_flat = cache[self.hook_point]
            if original_acts_flat.dim() == 3:
                original_acts_flat = original_acts_flat.reshape(-1, original_acts_flat.size(-1))
            original_features = self.sae.encode(original_acts_flat)
            for spec in clamp_specs:
                original_val = original_features[:, spec.feature_idx].mean().item()
                target_val = spec.value if spec.value is not None else 0.0
                feature_changes[spec.feature_idx] = target_val - original_val

        # KL divergence
        log_p = F.log_softmax(original_logits[:, -1], dim=-1)
        log_q = F.log_softmax(clamped_logits[:, -1], dim=-1)
        kl_div = F.kl_div(log_q, log_p, log_target=True, reduction="batchmean").item()

        return ClampingResult(
            original_metric=original_metric,
            clamped_metric=clamped_metric,
            metric_change=clamped_metric - original_metric,
            reconstruction_error=recon_error,
            feature_activation_changes=feature_changes,
            kl_divergence=kl_div,
        )

    @torch.no_grad()
    def scan_features(
        self,
        tokens: Tensor,
        feature_indices: List[int],
        clamp_value: float = 0.0,
    ) -> Dict[int, float]:
        """Scan multiple features to measure their individual impact.

        Clamps each feature to zero one at a time and measures the
        metric change. This identifies which features are most important
        for the current behavior.

        Args:
            tokens: Input tokens.
            feature_indices: Features to scan.
            clamp_value: Value to clamp features to (default: 0 = ablation).

        Returns:
            Dict mapping feature index to metric impact.
        """
        if self.metric_fn is None:
            raise ValueError("metric_fn required for scan_features")

        original_logits = self.model(tokens)
        original_metric = self.metric_fn(original_logits).item()

        impacts = {}
        for idx in feature_indices:
            spec = ClampSpec(feature_idx=idx, value=clamp_value, mode="set")
            clamped_logits = self.clamp(tokens, [spec])
            clamped_metric = self.metric_fn(clamped_logits).item()
            impacts[idx] = abs(original_metric - clamped_metric)

        return impacts

    def _apply_clamps(
        self,
        activation: Tensor,
        clamp_specs: List[ClampSpec],
    ) -> Tensor:
        """Apply clamping operations in the SAE feature space.

        Encodes the activation, modifies features, then decodes back.

        Args:
            activation: (..., d_model) activation tensor.
            clamp_specs: Feature clamping specifications.

        Returns:
            Modified activation tensor with same shape.
        """
        original_shape = activation.shape
        if activation.dim() == 3:
            batch, seq, d = activation.shape
            flat = activation.reshape(-1, d)
        else:
            flat = activation

        # Encode through SAE
        features = self.sae.encode(flat)

        # Apply clamps
        for spec in clamp_specs:
            if spec.mode == "set":
                value = spec.value if spec.value is not None else 0.0
                features[:, spec.feature_idx] = value
            elif spec.mode == "min":
                value = spec.value if spec.value is not None else 0.0
                features[:, spec.feature_idx] = torch.clamp(
                    features[:, spec.feature_idx], min=value
                )
            elif spec.mode == "max":
                value = spec.value if spec.value is not None else 0.0
                features[:, spec.feature_idx] = torch.clamp(
                    features[:, spec.feature_idx], max=value
                )
            elif spec.mode == "scale":
                scale = spec.value if spec.value is not None else 0.0
                features[:, spec.feature_idx] = features[:, spec.feature_idx] * scale

        # Decode back
        modified = self.sae.decode(features)

        return modified.reshape(original_shape)
