"""Deep ensembles for epistemic uncertainty.

Deep ensembles are a simple but state-of-the-art method for epistemic
uncertainty: train K independently-initialized models and use the
variance of their predictions as an uncertainty estimate.

Despite being conceptually simple, Lakshminarayanan et al. (NeurIPS
2017) showed that deep ensembles match or beat more sophisticated
Bayesian methods on most benchmarks. Ovadia et al. (NeurIPS 2019)
confirmed this under distribution shift, which is critical for
trading applications.

For a K-member ensemble:
    predictive_mean = 1/K * sum_k f_k(x)
    predictive_variance = 1/K * sum_k (f_k(x) - mean)^2

Reference:
    Lakshminarayanan et al., "Simple and Scalable Predictive
    Uncertainty Estimation using Deep Ensembles" (NeurIPS 2017)
    https://arxiv.org/abs/1612.01474
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class EnsembleReport:
    """Output of a deep ensemble prediction.

    Attributes:
        mean: Ensemble mean.
        variance: Ensemble variance (epistemic uncertainty).
        individual_predictions: (K, batch, output) per-member predictions.
        std: Standard deviation.
    """

    mean: Tensor
    variance: Tensor
    individual_predictions: Tensor
    std: Tensor


class DeepEnsemble(nn.Module):
    """A simple deep ensemble of K independently-initialized members.

    Each member is trained separately (or jointly via batched forward
    passes) to provide diverse predictions. The ensemble mean serves
    as the point prediction and the variance as an uncertainty estimate.

    Args:
        member_factory: Callable returning a fresh model instance.
        n_members: Number of ensemble members.
    """

    def __init__(
        self,
        member_factory: Callable[[], nn.Module],
        n_members: int = 5,
    ) -> None:
        super().__init__()
        self.n_members = n_members
        self.members = nn.ModuleList([
            member_factory() for _ in range(n_members)
        ])

    def forward(self, x: Tensor) -> EnsembleReport:
        """Forward pass through all ensemble members.

        Args:
            x: Input tensor.

        Returns:
            EnsembleReport with mean, variance, and raw predictions.
        """
        preds = torch.stack([m(x) for m in self.members], dim=0)
        mean = preds.mean(dim=0)
        var = preds.var(dim=0, unbiased=False)
        std = var.sqrt()
        return EnsembleReport(
            mean=mean,
            variance=var,
            individual_predictions=preds,
            std=std,
        )

    def train_members(
        self,
        train_fn: Callable[[nn.Module], None],
    ) -> None:
        """Train each member independently.

        Args:
            train_fn: Function that trains a single member in place.
        """
        for i, m in enumerate(self.members):
            train_fn(m)
