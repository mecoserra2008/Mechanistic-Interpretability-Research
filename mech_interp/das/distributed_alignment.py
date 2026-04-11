"""Distributed Alignment Search (DAS).

DAS learns an orthogonal rotation of a hidden representation so that
a specified subspace carries a hypothesized causal variable. Once the
rotation is learned, interchange interventions on the rotated subspace
match the behavior predicted by the high-level causal graph, verifying
the alignment.

Algorithm:
1. Initialize a learnable orthogonal matrix R
2. For each (source, target) input pair:
   a. Run the model on both to get hidden states h_s, h_t
   b. Rotate both: z_s = R h_s, z_t = R h_t
   c. Swap the first k components: z_patched = [z_s[:k], z_t[k:]]
   d. Unrotate and continue the forward pass
3. Loss = downstream task loss matching the expected high-level behavior
   of the swap. R is updated via gradient descent, and the rotation is
   re-orthogonalized after each step (or parameterized via an exponential
   of a skew-symmetric matrix).

Reference:
    Geiger et al., "Finding Alignments Between Interpretable Causal
    Variables and Distributed Neural Representations" (CLeaR 2023)
    https://arxiv.org/abs/2303.02536
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)

MetricFn = Callable[[Tensor], Tensor]


@dataclass
class DASConfig:
    """Configuration for DAS training.

    Attributes:
        d_model: Dimension of the hidden representation.
        subspace_dim: Number of dimensions to align with the causal variable.
        hook_point: Where to apply the rotation.
        lr: Learning rate.
        n_steps: Number of training steps.
        orthogonalize_every: Re-orthogonalize R every N steps.
    """

    d_model: int = 768
    subspace_dim: int = 1
    hook_point: str = "blocks.0.hook_resid_post"
    lr: float = 1e-2
    n_steps: int = 100
    orthogonalize_every: int = 10


@dataclass
class DASResult:
    """Result of DAS training.

    Attributes:
        rotation: Learned (d_model, d_model) orthogonal rotation matrix.
        subspace_dim: Number of aligned dimensions.
        final_loss: Final training loss.
        alignment_accuracy: How often the intervention matches expectation.
        loss_history: Training loss at each step.
    """

    rotation: Tensor
    subspace_dim: int
    final_loss: float
    alignment_accuracy: float = 0.0
    loss_history: List[float] = field(default_factory=list)


class DASTrainer:
    """Distributed Alignment Search trainer.

    Learns an orthogonal rotation of activations at a hook point so
    that a small subspace corresponds to a hypothesized causal variable.

    Args:
        model: HookedTransformer to analyze.
        cfg: DASConfig specifying subspace and training.
    """

    def __init__(
        self,
        model: HookedTransformer,
        cfg: DASConfig,
    ) -> None:
        self.model = model
        self.cfg = cfg
        # Parameterize rotation via an arbitrary matrix; orthogonalize
        # periodically during training via QR decomposition
        self.rotation = nn.Parameter(
            torch.eye(cfg.d_model) + 0.01 * torch.randn(cfg.d_model, cfg.d_model)
        )

    def train(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        metric_fn: MetricFn,
        expected_metric: float,
    ) -> DASResult:
        """Train DAS to align the subspace with a causal variable.

        Args:
            source_tokens: (batch, seq_len) source input where the
                causal variable takes one value.
            target_tokens: (batch, seq_len) target input where the
                variable takes a different value.
            metric_fn: Metric on logits (e.g., logit of correct answer).
            expected_metric: The metric value expected after the
                interchange intervention, if the alignment is correct.

        Returns:
            DASResult with the learned rotation and metrics.
        """
        optimizer = torch.optim.Adam([self.rotation], lr=self.cfg.lr)
        loss_history: List[float] = []

        for step in range(self.cfg.n_steps):
            optimizer.zero_grad()
            loss = self._compute_intervention_loss(
                source_tokens, target_tokens, metric_fn, expected_metric,
            )
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())

            if (step + 1) % self.cfg.orthogonalize_every == 0:
                self._orthogonalize()

        # Final orthogonalization
        self._orthogonalize()

        # Evaluate alignment accuracy
        with torch.no_grad():
            final_loss = self._compute_intervention_loss(
                source_tokens, target_tokens, metric_fn, expected_metric,
            ).item()
            alignment_acc = self._evaluate_alignment(
                source_tokens, target_tokens, metric_fn, expected_metric,
            )

        return DASResult(
            rotation=self.rotation.data.clone(),
            subspace_dim=self.cfg.subspace_dim,
            final_loss=final_loss,
            alignment_accuracy=alignment_acc,
            loss_history=loss_history,
        )

    @torch.no_grad()
    def _orthogonalize(self) -> None:
        """Re-orthogonalize the rotation matrix via QR decomposition."""
        Q, _ = torch.linalg.qr(self.rotation.data)
        self.rotation.data = Q

    def _compute_intervention_loss(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        metric_fn: MetricFn,
        expected_metric: float,
    ) -> Tensor:
        """Compute loss = (observed_metric - expected_metric)^2.

        Runs a DAS interchange intervention: rotates activations,
        swaps the first subspace_dim components from source to target,
        unrotates, and continues the forward pass.
        """
        # 1. Cache source activations at the hook point
        _, source_cache = self.model.run_with_cache(source_tokens)
        source_act = source_cache[self.cfg.hook_point]

        # 2. Forward pass on target with intervention at hook point
        def intervention_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            R = self.rotation
            # Rotate both
            # For 3D activations (batch, seq, d), rotate along last dim
            source_flat = source_act.reshape(-1, source_act.size(-1))
            target_flat = activation.reshape(-1, activation.size(-1))

            source_rot = source_flat @ R
            target_rot = target_flat @ R

            # Ensure shapes match (broadcasting)
            n = min(source_rot.size(0), target_rot.size(0))
            target_rot_new = target_rot.clone()
            k = self.cfg.subspace_dim
            target_rot_new[:n, :k] = source_rot[:n, :k]

            # Unrotate
            target_new = target_rot_new @ R.T
            return target_new.reshape(activation.shape)

        patched_logits = self.model.run_with_hooks(
            target_tokens,
            fwd_hooks=[(self.cfg.hook_point, intervention_hook)],
        )
        observed = metric_fn(patched_logits)
        return (observed - expected_metric) ** 2

    @torch.no_grad()
    def _evaluate_alignment(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        metric_fn: MetricFn,
        expected_metric: float,
    ) -> float:
        """Evaluate how close the intervention matches the expected metric.

        Returns:
            Alignment accuracy (1 - normalized distance) in [0, 1].
        """
        _, source_cache = self.model.run_with_cache(source_tokens)
        source_act = source_cache[self.cfg.hook_point]

        def intervention_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            R = self.rotation
            source_flat = source_act.reshape(-1, source_act.size(-1))
            target_flat = activation.reshape(-1, activation.size(-1))
            source_rot = source_flat @ R
            target_rot = target_flat @ R
            n = min(source_rot.size(0), target_rot.size(0))
            new_target = target_rot.clone()
            k = self.cfg.subspace_dim
            new_target[:n, :k] = source_rot[:n, :k]
            return (new_target @ R.T).reshape(activation.shape)

        logits = self.model.run_with_hooks(
            target_tokens,
            fwd_hooks=[(self.cfg.hook_point, intervention_hook)],
        )
        observed = metric_fn(logits).item()

        # Normalized distance
        denom = max(abs(expected_metric), 1e-8)
        distance = abs(observed - expected_metric) / denom
        return max(0.0, 1.0 - min(distance, 1.0))
