"""Contrast-Consistent Search (CCS) for unsupervised truthfulness latents.

CCS searches for a direction in activation space such that, for every
(positive, negated) pair of statements, the projection onto the
direction gives probabilities P(positive) and P(negated) = 1 - P(positive).
This "consistency" constraint is so strong that, even without labeled
data, the learned direction tracks the model's internal sense of truth.

Loss:
    L_consistency = (p_pos + p_neg - 1)^2
    L_confidence = min(p_pos, p_neg)^2
    L = L_consistency + L_confidence

Key insight: the consistency loss alone is enough to find a truth
latent, because most random directions do not satisfy the constraint.
The confidence loss breaks the trivial p = 0.5 solution.

Reference:
    Burns et al., "Discovering Latent Knowledge in Language Models
    Without Supervision" (ICLR 2023)
    https://arxiv.org/abs/2212.03827
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import logging

import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class CCSResult:
    """Result of CCS training.

    Attributes:
        direction: (d_model,) unit-norm truth direction.
        bias: Scalar bias for the linear probe.
        final_loss: Final CCS loss.
        accuracy: Optional labeled accuracy (if labels provided).
        consistency: Mean consistency score on the training set.
        loss_history: Per-step training loss.
    """

    direction: Tensor
    bias: float
    final_loss: float
    accuracy: Optional[float] = None
    consistency: float = 0.0
    loss_history: List[float] = field(default_factory=list)


class CCS:
    """Contrast-Consistent Search for truth direction.

    Trains a linear probe on (positive, negative) contrast pairs
    without any labels, using the CCS consistency + confidence loss.

    Args:
        d_model: Activation dimension.
        lr: Learning rate.
        n_steps: Number of training iterations.
        n_restarts: Number of random restarts (best result returned).
        device: Torch device.
    """

    def __init__(
        self,
        d_model: int,
        lr: float = 1e-2,
        n_steps: int = 1000,
        n_restarts: int = 5,
        device: str = "cpu",
    ) -> None:
        self.d_model = d_model
        self.lr = lr
        self.n_steps = n_steps
        self.n_restarts = n_restarts
        self.device = device

    def train(
        self,
        positive_acts: Tensor,
        negative_acts: Tensor,
        labels: Optional[Tensor] = None,
    ) -> CCSResult:
        """Train CCS on (positive, negative) activation pairs.

        Args:
            positive_acts: (n, d_model) activations for "positive"
                statements (e.g., "The sky is blue").
            negative_acts: (n, d_model) activations for the negated
                versions ("The sky is not blue").
            labels: Optional (n,) binary ground-truth labels for
                evaluation. Not used during training.

        Returns:
            CCSResult with the best direction across restarts.
        """
        pos = positive_acts.to(self.device).float()
        neg = negative_acts.to(self.device).float()

        # Normalize each set independently (recommended in the paper)
        pos = self._normalize(pos)
        neg = self._normalize(neg)

        best_result: Optional[CCSResult] = None

        for restart in range(self.n_restarts):
            direction = nn.Parameter(
                torch.randn(self.d_model, device=self.device)
            )
            bias = nn.Parameter(torch.zeros(1, device=self.device))

            optimizer = torch.optim.Adam([direction, bias], lr=self.lr)
            loss_history: List[float] = []

            for step in range(self.n_steps):
                optimizer.zero_grad()
                p_pos = torch.sigmoid(pos @ direction + bias)
                p_neg = torch.sigmoid(neg @ direction + bias)

                consistency = (p_pos + p_neg - 1).pow(2).mean()
                confidence = torch.minimum(p_pos, p_neg).pow(2).mean()
                loss = consistency + confidence

                loss.backward()
                optimizer.step()
                loss_history.append(loss.item())

            with torch.no_grad():
                direction_norm = direction.data / (
                    direction.data.norm() + 1e-8
                )
                p_pos = torch.sigmoid(pos @ direction_norm + bias)
                p_neg = torch.sigmoid(neg @ direction_norm + bias)
                avg_consistency = 1.0 - (p_pos + p_neg - 1).pow(2).mean().item()

                acc = None
                if labels is not None:
                    labels_ = labels.to(self.device).float()
                    preds = (p_pos > 0.5).float()
                    acc = (preds == labels_).float().mean().item()
                    # CCS has a label-flipping ambiguity: also check inverted
                    acc = max(acc, 1.0 - acc)

            result = CCSResult(
                direction=direction_norm.detach().cpu(),
                bias=bias.item(),
                final_loss=loss_history[-1],
                accuracy=acc,
                consistency=avg_consistency,
                loss_history=loss_history,
            )

            if best_result is None or result.final_loss < best_result.final_loss:
                best_result = result

        assert best_result is not None
        return best_result

    def _normalize(self, acts: Tensor) -> Tensor:
        """Center and unit-variance scale each dimension."""
        centered = acts - acts.mean(dim=0, keepdim=True)
        std = centered.std(dim=0, keepdim=True).clamp(min=1e-8)
        return centered / std
