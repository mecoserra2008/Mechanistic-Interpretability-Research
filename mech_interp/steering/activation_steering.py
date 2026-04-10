"""Activation steering via feature direction addition/subtraction.

Activation steering modifies model behavior by adding scaled feature
directions to the residual stream at specific layers. This is a
lightweight intervention that doesn't require retraining and can be
applied at inference time.

The key advantage of SAE-based steering over raw activation addition is
*specificity*: SAE features correspond to monosemantic concepts, so
steering along a feature direction modifies a specific behavior without
broadly disrupting the model.

Open hypothesis:
    SAE-based steering produces fewer unintended side effects than
    raw activation addition because SAE feature directions are more
    orthogonal to unrelated computations.

Reference:
    Turner et al., "Activation Addition: Steering Language Models
    Without Optimization" (2023) - https://arxiv.org/abs/2308.10248
    Templeton et al., "Scaling Monosemanticity" (Anthropic, 2024)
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
class SteeringConfig:
    """Configuration for activation steering.

    Attributes:
        feature_indices: Indices of SAE features to steer.
        coefficients: Scaling coefficients for each feature direction.
            Positive = amplify, negative = suppress.
        hook_point: Hook point name where steering is applied.
        layer: Layer index (alternative to hook_point for convenience).
        normalize: Whether to normalize steering vectors to unit norm.
    """

    feature_indices: List[int] = field(default_factory=list)
    coefficients: List[float] = field(default_factory=list)
    hook_point: Optional[str] = None
    layer: Optional[int] = None
    normalize: bool = True


@dataclass
class SteeringResult:
    """Result of an activation steering experiment.

    Attributes:
        original_metric: Metric before steering.
        steered_metric: Metric after steering.
        metric_change: Absolute change in metric.
        relative_change: Relative change in metric.
        kl_divergence: KL divergence between original and steered output
            distributions.
        side_effects: Per-feature activation changes for unsteered features.
        steering_vector_norm: L2 norm of the applied steering vector.
    """

    original_metric: float
    steered_metric: float
    metric_change: float
    relative_change: float
    kl_divergence: float
    side_effects: Dict[str, float]
    steering_vector_norm: float


class ActivationSteerer:
    """Steer model behavior by adding SAE feature directions.

    Extracts feature directions from a trained SAE and adds them
    (scaled by coefficients) to the residual stream at a specified
    layer during inference. This provides targeted behavioral
    modification without retraining.

    Args:
        model: HookedTransformer model to steer.
        sae: Trained SAE from which to extract feature directions.
        metric_fn: Optional metric function for evaluating steering effects.
    """

    def __init__(
        self,
        model: HookedTransformer,
        sae: SAEModel,
        metric_fn: Optional[MetricFn] = None,
    ) -> None:
        self.model = model
        self.sae = sae
        self.sae.eval()
        self.metric_fn = metric_fn

    @torch.no_grad()
    def steer(
        self,
        tokens: Tensor,
        config: SteeringConfig,
    ) -> Tensor:
        """Run the model with activation steering applied.

        Args:
            tokens: (batch, seq_len) input token IDs.
            config: Steering configuration specifying features and coefficients.

        Returns:
            (batch, seq_len, d_vocab) steered logits.
        """
        steering_vector = self._build_steering_vector(config)
        hook_point = self._resolve_hook_point(config)

        def steering_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            return activation + steering_vector.to(activation.device)

        return self.model.run_with_hooks(
            tokens, fwd_hooks=[(hook_point, steering_hook)]
        )

    @torch.no_grad()
    def evaluate_steering(
        self,
        tokens: Tensor,
        config: SteeringConfig,
    ) -> SteeringResult:
        """Evaluate the effect of steering on model behavior.

        Compares original vs steered outputs across multiple metrics
        to quantify both the intended effect and unintended side effects.

        Args:
            tokens: (batch, seq_len) input token IDs.
            config: Steering configuration.

        Returns:
            SteeringResult with comprehensive evaluation.
        """
        # Original output
        original_logits = self.model(tokens)
        original_metric = (
            self.metric_fn(original_logits).item()
            if self.metric_fn is not None else 0.0
        )

        # Steered output
        steered_logits = self.steer(tokens, config)
        steered_metric = (
            self.metric_fn(steered_logits).item()
            if self.metric_fn is not None else 0.0
        )

        # KL divergence between distributions
        log_p = F.log_softmax(original_logits[:, -1], dim=-1)
        log_q = F.log_softmax(steered_logits[:, -1], dim=-1)
        kl_div = F.kl_div(log_q, log_p, log_target=True, reduction="batchmean").item()

        # Measure side effects on other features
        side_effects = self._measure_side_effects(tokens, config)

        steering_vector = self._build_steering_vector(config)

        return SteeringResult(
            original_metric=original_metric,
            steered_metric=steered_metric,
            metric_change=steered_metric - original_metric,
            relative_change=(
                (steered_metric - original_metric) / (abs(original_metric) + 1e-10)
            ),
            kl_divergence=kl_div,
            side_effects=side_effects,
            steering_vector_norm=steering_vector.norm().item(),
        )

    @torch.no_grad()
    def find_optimal_coefficient(
        self,
        tokens: Tensor,
        feature_idx: int,
        hook_point: str,
        target_metric: float,
        coeff_range: Tuple[float, float] = (-10.0, 10.0),
        n_steps: int = 20,
    ) -> float:
        """Find the optimal steering coefficient to achieve a target metric.

        Uses a grid search over coefficient values to find the one that
        produces the closest metric to the target.

        Args:
            tokens: Input tokens.
            feature_idx: SAE feature index to steer.
            hook_point: Hook point for steering.
            target_metric: Desired metric value.
            coeff_range: Range of coefficients to search.
            n_steps: Number of grid points.

        Returns:
            Optimal coefficient value.
        """
        if self.metric_fn is None:
            raise ValueError("metric_fn required for find_optimal_coefficient")

        coefficients = torch.linspace(coeff_range[0], coeff_range[1], n_steps)
        best_coeff = 0.0
        best_dist = float("inf")

        for coeff in coefficients:
            config = SteeringConfig(
                feature_indices=[feature_idx],
                coefficients=[coeff.item()],
                hook_point=hook_point,
            )
            steered_logits = self.steer(tokens, config)
            metric = self.metric_fn(steered_logits).item()

            dist = abs(metric - target_metric)
            if dist < best_dist:
                best_dist = dist
                best_coeff = coeff.item()

        return best_coeff

    @torch.no_grad()
    def test_compositionality(
        self,
        tokens: Tensor,
        configs: List[SteeringConfig],
    ) -> Dict[str, float]:
        """Test whether steering effects compose linearly.

        Applies each steering config individually and together, then
        compares the combined effect to the sum of individual effects.
        Linear composition suggests features are independent.

        Args:
            tokens: Input tokens.
            configs: List of steering configs to test.

        Returns:
            Dict with:
                - individual_effects: Sum of individual metric changes.
                - combined_effect: Metric change from simultaneous steering.
                - linearity_score: Ratio of combined/individual (1.0 = linear).
        """
        if self.metric_fn is None:
            raise ValueError("metric_fn required for test_compositionality")

        original_logits = self.model(tokens)
        original_metric = self.metric_fn(original_logits).item()

        # Individual effects
        individual_changes = []
        for config in configs:
            steered_logits = self.steer(tokens, config)
            metric = self.metric_fn(steered_logits).item()
            individual_changes.append(metric - original_metric)

        sum_individual = sum(individual_changes)

        # Combined effect: merge all configs
        combined_features = []
        combined_coeffs = []
        hook_point = None
        for config in configs:
            combined_features.extend(config.feature_indices)
            combined_coeffs.extend(config.coefficients)
            hook_point = hook_point or self._resolve_hook_point(config)

        combined_config = SteeringConfig(
            feature_indices=combined_features,
            coefficients=combined_coeffs,
            hook_point=hook_point,
        )
        combined_logits = self.steer(tokens, combined_config)
        combined_metric = self.metric_fn(combined_logits).item()
        combined_change = combined_metric - original_metric

        linearity = (
            combined_change / (sum_individual + 1e-10)
            if abs(sum_individual) > 1e-10 else 1.0
        )

        return {
            "individual_effects": sum_individual,
            "combined_effect": combined_change,
            "linearity_score": linearity,
        }

    def _build_steering_vector(self, config: SteeringConfig) -> Tensor:
        """Build the steering vector from feature directions and coefficients.

        Args:
            config: Steering configuration.

        Returns:
            (d_model,) steering vector.
        """
        decoder_weights = self.sae.W_dec.data  # (d_sae, d_model)

        steering = torch.zeros(decoder_weights.size(1), device=decoder_weights.device)
        for idx, coeff in zip(config.feature_indices, config.coefficients):
            direction = decoder_weights[idx]
            if config.normalize:
                direction = direction / (direction.norm() + 1e-8)
            steering = steering + coeff * direction

        return steering

    def _resolve_hook_point(self, config: SteeringConfig) -> str:
        """Resolve the hook point name from the config.

        Args:
            config: Steering configuration.

        Returns:
            Hook point name string.
        """
        if config.hook_point is not None:
            return config.hook_point
        if config.layer is not None:
            return f"blocks.{config.layer}.hook_resid_post"
        return "blocks.0.hook_resid_post"

    def _measure_side_effects(
        self,
        tokens: Tensor,
        config: SteeringConfig,
    ) -> Dict[str, float]:
        """Measure unintended changes to non-steered features.

        Args:
            tokens: Input tokens.
            config: Steering configuration.

        Returns:
            Dict with side effect metrics.
        """
        hook_point = self._resolve_hook_point(config)

        # Get activations at the steering point
        _, original_cache = self.model.run_with_cache(tokens)

        steered_logits = self.steer(tokens, config)

        # Can't easily get steered cache without hooks, so measure output-level effects
        original_probs = F.softmax(self.model(tokens)[:, -1], dim=-1)
        steered_probs = F.softmax(steered_logits[:, -1], dim=-1)

        # Top-k probability changes
        top_k_changes = (original_probs - steered_probs).abs().topk(10).values.mean().item()

        # Entropy change
        orig_entropy = -(original_probs * (original_probs + 1e-10).log()).sum(dim=-1).mean().item()
        steered_entropy = -(steered_probs * (steered_probs + 1e-10).log()).sum(dim=-1).mean().item()

        return {
            "top_k_prob_change": top_k_changes,
            "entropy_change": steered_entropy - orig_entropy,
            "max_prob_change": (original_probs - steered_probs).abs().max().item(),
        }
