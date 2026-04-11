"""Robust loss functions for noisy financial time series.

Standard MSE is dominated by outliers and assumes Gaussian residuals.
For financial data, where heavy tails and extreme moves are common,
more robust losses are essential:

- **Huber loss**: quadratic near zero, linear in the tails --- robust
  to outliers while remaining differentiable.
- **Quantile / Pinball loss**: asymmetric loss that learns the tau-th
  quantile of the conditional distribution. Essential for learning
  confidence intervals directly.
- **Expectile loss**: like quantile but based on asymmetric squared
  error; smoother and differentiable.
- **Implicit Quantile Network (IQN)**: parameterize the entire
  distribution with a single network that takes tau as input.
- **CRPS (Continuous Ranked Probability Score)**: proper scoring rule
  for predicting distributions, lower is better.

References:
    Huber, "Robust Estimation of a Location Parameter" (1964)
    Koenker & Bassett, "Regression Quantiles" (Econometrica 1978)
    Newey & Powell, "Asymmetric Least Squares Estimation" (1987)
    Dabney et al., "Implicit Quantile Networks for Distributional RL"
    (ICML 2018) - https://arxiv.org/abs/1806.06923
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class HuberLoss(nn.Module):
    """Robust Huber loss with configurable delta.

    Loss:
        L(r) = 0.5 * r^2                    if |r| <= delta
             = delta * (|r| - 0.5 * delta)  otherwise

    Args:
        delta: Transition point between quadratic and linear regions.
            Smaller delta = more robust to outliers.
    """

    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        self.delta = delta

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute Huber loss.

        Args:
            pred: (..., d) predictions.
            target: (..., d) targets.

        Returns:
            Scalar loss.
        """
        r = pred - target
        abs_r = r.abs()
        mask = (abs_r <= self.delta).float()
        quad = 0.5 * r.pow(2)
        lin = self.delta * (abs_r - 0.5 * self.delta)
        return (mask * quad + (1.0 - mask) * lin).mean()


class QuantileLoss(nn.Module):
    """Pinball (quantile) loss.

    L_tau(r) = max(tau * r, (tau - 1) * r)

    where r = target - pred. Learns the conditional tau-th quantile.

    Args:
        quantiles: List of target quantiles in (0, 1).
    """

    def __init__(
        self, quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    ) -> None:
        super().__init__()
        self.register_buffer(
            "quantiles",
            torch.tensor(list(quantiles), dtype=torch.float32),
        )

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute pinball loss.

        Args:
            pred: (batch, n_quantiles) predicted quantile values.
            target: (batch,) or (batch, 1) target values.

        Returns:
            Scalar loss averaged across quantiles.
        """
        if target.dim() == 1:
            target = target.unsqueeze(-1)
        residual = target - pred  # (batch, n_quantiles)
        q = self.quantiles.to(residual.device)
        loss = torch.maximum(q * residual, (q - 1.0) * residual)
        return loss.mean()


class ExpectileLoss(nn.Module):
    """Asymmetric squared error for expectile regression.

    L_alpha(r) = |alpha - I[r < 0]| * r^2

    Unlike quantile loss, the expectile loss is smooth and
    differentiable everywhere, making it easier to optimize. The
    alpha = 0.5 case recovers mean squared error.

    Args:
        alpha: Expectile level in (0, 1).
    """

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """Compute expectile loss.

        Args:
            pred: Predictions.
            target: Targets.

        Returns:
            Scalar loss.
        """
        r = pred - target
        weight = torch.where(
            r < 0,
            torch.full_like(r, self.alpha),
            torch.full_like(r, 1.0 - self.alpha),
        )
        return (weight * r.pow(2)).mean()


class ImplicitQuantileNetwork(nn.Module):
    """Implicit Quantile Network output head.

    Takes a feature vector and a randomly sampled quantile tau, and
    returns the corresponding quantile value. This learns the entire
    conditional distribution in a single network rather than a fixed
    set of quantiles.

    Args:
        feature_dim: Dimension of the input feature vector.
        hidden_size: Hidden dimension of the quantile embedding.
        output_dim: Output dimension (usually 1 for scalar targets).
        n_cos: Number of cosine basis functions for embedding tau.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_size: int = 64,
        output_dim: int = 1,
        n_cos: int = 64,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.n_cos = n_cos
        self.phi = nn.Linear(n_cos, feature_dim)
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )

    def _cos_embedding(self, tau: Tensor) -> Tensor:
        """Cosine embedding of tau values."""
        device = tau.device
        i = torch.arange(1, self.n_cos + 1, device=device).float() * torch.pi
        # tau: (batch, 1) -> (batch, n_cos)
        return torch.cos(tau.unsqueeze(-1) * i)

    def forward(
        self, features: Tensor, tau: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute quantile predictions.

        Args:
            features: (batch, feature_dim) feature vectors.
            tau: (batch,) quantile levels in (0, 1). If None,
                samples uniformly.

        Returns:
            (batch, output_dim) quantile predictions.
        """
        if tau is None:
            tau = torch.rand(features.size(0), device=features.device)
        cos = self._cos_embedding(tau)  # (batch, n_cos)
        phi_tau = F.relu(self.phi(cos))  # (batch, feature_dim)
        modulated = features * phi_tau
        return self.fc(modulated)

    def quantile_regression_loss(
        self,
        features: Tensor,
        targets: Tensor,
        n_tau: int = 8,
    ) -> Tensor:
        """Train via Huber-pinball loss over random tau samples.

        Args:
            features: (batch, feature_dim) features.
            targets: (batch, output_dim) targets.
            n_tau: Number of tau samples per example.

        Returns:
            Scalar loss.
        """
        batch = features.size(0)
        tau = torch.rand(n_tau, device=features.device)
        # Repeat features for each tau
        expanded_features = features.unsqueeze(0).expand(
            n_tau, batch, self.feature_dim,
        ).reshape(-1, self.feature_dim)
        tau_expanded = tau.unsqueeze(1).expand(n_tau, batch).reshape(-1)
        q_pred = self(expanded_features, tau_expanded)
        q_pred = q_pred.reshape(n_tau, batch, -1)

        if targets.dim() == 1:
            targets = targets.unsqueeze(-1)
        targets_exp = targets.unsqueeze(0).expand(n_tau, batch, targets.size(-1))
        residual = targets_exp - q_pred
        t = tau.view(n_tau, 1, 1)
        huber = F.smooth_l1_loss(q_pred, targets_exp, reduction="none")
        pinball = (t - (residual < 0).float()).abs() * huber
        return pinball.mean()


class CRPSLoss(nn.Module):
    """Continuous Ranked Probability Score for ensemble predictions.

    A proper scoring rule for probabilistic forecasts: lower is better,
    and the minimum is achieved iff the predicted distribution matches
    the target. For an ensemble of samples:

        CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|

    where X, X' are independent samples from the predicted distribution.
    """

    def forward(self, samples: Tensor, target: Tensor) -> Tensor:
        """Compute ensemble CRPS.

        Args:
            samples: (batch, n_samples) forecast ensemble.
            target: (batch,) target values.

        Returns:
            Scalar CRPS (lower is better).
        """
        if target.dim() == 1:
            target = target.unsqueeze(-1)  # (batch, 1)

        # E|X - y| term
        term1 = (samples - target).abs().mean(dim=-1)

        # E|X - X'| term (all pairs)
        n = samples.size(-1)
        # Expand to (batch, n, n) pairwise differences
        s1 = samples.unsqueeze(-1)  # (batch, n, 1)
        s2 = samples.unsqueeze(-2)  # (batch, 1, n)
        term2 = 0.5 * (s1 - s2).abs().mean(dim=(-1, -2))

        return (term1 - term2).mean()
