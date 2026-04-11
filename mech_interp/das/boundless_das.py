"""Boundless DAS: scalable variant for large models.

Standard DAS learns a single rotation matrix which is O(d_model^2) in
memory. For large models this is prohibitive. Boundless DAS (Wu et al.
NeurIPS 2023) makes two key simplifications:

1. **Learnable mask instead of full rotation**: Instead of a d x d
   orthogonal matrix, learn a soft mask m in [0, 1]^d that selects
   which neurons participate in the alignment.
2. **Batched interchange interventions**: Amortize the intervention
   cost across many (source, target) pairs by training on batches.

The result is much cheaper to train and often achieves comparable
alignment accuracy for the most common cases.

Reference:
    Wu et al., "Interpretability at Scale: Identifying Causal
    Mechanisms in Alpaca" (NeurIPS 2023)
    https://arxiv.org/abs/2305.08809
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import logging

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)

MetricFn = Callable[[Tensor], Tensor]


@dataclass
class BoundlessDASResult:
    """Result of Boundless DAS training.

    Attributes:
        mask: (d_model,) soft mask in [0, 1] indicating subspace membership.
        active_dims: Number of dimensions with mask > 0.5.
        final_loss: Final training loss.
        loss_history: Per-step losses.
    """

    mask: Tensor
    active_dims: int
    final_loss: float
    loss_history: List[float] = field(default_factory=list)


class BoundlessDAS:
    """Scalable variant of DAS using a learnable soft mask.

    Args:
        model: HookedTransformer.
        hook_point: Hook point where interventions are applied.
        lr: Learning rate.
        mask_temperature: Sigmoid temperature for mask sharpening.
    """

    def __init__(
        self,
        model: HookedTransformer,
        hook_point: str,
        lr: float = 1e-2,
        mask_temperature: float = 10.0,
    ) -> None:
        self.model = model
        self.hook_point = hook_point
        self.lr = lr
        self.temp = mask_temperature
        d = model.cfg.d_model
        self.mask_logits = nn.Parameter(torch.zeros(d) - 1.0)

    def _soft_mask(self) -> Tensor:
        """Return the current mask with sigmoid sharpening."""
        return torch.sigmoid(self.mask_logits * self.temp)

    def train(
        self,
        source_batches: List[Tensor],
        target_batches: List[Tensor],
        metric_fn: MetricFn,
        expected_metrics: List[float],
        n_steps: int = 100,
    ) -> BoundlessDASResult:
        """Train the Boundless DAS mask.

        Args:
            source_batches: List of (batch, seq_len) source token tensors.
            target_batches: List of (batch, seq_len) target token tensors.
            metric_fn: Metric to match after intervention.
            expected_metrics: Expected metric per batch.
            n_steps: Total training steps (iterates through batches).

        Returns:
            BoundlessDASResult with the learned mask.
        """
        optimizer = torch.optim.Adam([self.mask_logits], lr=self.lr)
        loss_history: List[float] = []

        for step in range(n_steps):
            idx = step % len(source_batches)
            src = source_batches[idx]
            tgt = target_batches[idx]
            expected = expected_metrics[idx]

            optimizer.zero_grad()
            loss = self._compute_loss(src, tgt, metric_fn, expected)
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())

        with torch.no_grad():
            final_loss = loss_history[-1] if loss_history else 0.0
            mask = self._soft_mask()
            active = int((mask > 0.5).sum().item())

        return BoundlessDASResult(
            mask=mask.detach(),
            active_dims=active,
            final_loss=final_loss,
            loss_history=loss_history,
        )

    def _compute_loss(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        metric_fn: MetricFn,
        expected_metric: float,
    ) -> Tensor:
        """Compute squared loss to the expected metric under intervention."""
        with torch.no_grad():
            _, source_cache = self.model.run_with_cache(source_tokens)
        source_act = source_cache[self.hook_point]

        mask = self._soft_mask()

        def intervention_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            # Elementwise blend: target * (1 - mask) + source * mask
            m = mask.view(*([1] * (activation.dim() - 1)), -1)
            # Broadcast source_act to match activation shape
            source_flat = source_act
            if source_flat.shape != activation.shape:
                if source_flat.numel() == activation.numel():
                    source_flat = source_flat.view_as(activation)
                else:
                    # Average over source batch, broadcast to target batch
                    source_flat = source_flat.mean(dim=0, keepdim=True).expand_as(activation)
            return activation * (1.0 - m) + source_flat * m

        patched_logits = self.model.run_with_hooks(
            target_tokens, fwd_hooks=[(self.hook_point, intervention_hook)],
        )
        observed = metric_fn(patched_logits)
        return (observed - expected_metric) ** 2
