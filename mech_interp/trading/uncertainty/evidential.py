"""Deep Evidential Regression for single-pass uncertainty.

Evidential regression outputs the parameters of a higher-order
distribution over the target's distribution, giving a principled
separation of:

- **Aleatoric uncertainty**: irreducible noise in the data
- **Epistemic uncertainty**: model uncertainty about its own parameters

Unlike Bayesian deep learning (which needs multiple forward passes or
variational inference) or deep ensembles (multiple models), evidential
regression provides both types of uncertainty in a *single forward
pass* by outputting the parameters of a Normal-Inverse-Gamma prior.

Predicted distribution:
    y ~ Normal(mu, sigma^2)
    mu ~ Normal(gamma, sigma^2 / nu)
    sigma^2 ~ InvGamma(alpha, beta)

Model outputs: (gamma, nu, alpha, beta).

Predictive mean:       E[y] = gamma
Aleatoric variance:    beta / (alpha - 1)
Epistemic variance:    beta / (nu * (alpha - 1))

Reference:
    Amini et al., "Deep Evidential Regression" (NeurIPS 2020)
    https://arxiv.org/abs/1910.02600
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class EvidentialConfig:
    """Configuration for evidential regression.

    Attributes:
        input_size: Input feature dimension.
        hidden_size: Hidden dimension.
        output_size: Target dimension (typically 1).
        depth: Network depth.
        lambda_reg: Regularization coefficient on total evidence.
    """

    input_size: int = 4
    hidden_size: int = 32
    output_size: int = 1
    depth: int = 3
    lambda_reg: float = 1.0


@dataclass
class EvidentialOutput:
    """Parameters of the predicted NIG distribution.

    Attributes:
        gamma: Predictive mean.
        nu: Confidence in the mean (higher = less epistemic).
        alpha: Inverse-gamma shape parameter.
        beta: Inverse-gamma scale parameter.
    """

    gamma: Tensor
    nu: Tensor
    alpha: Tensor
    beta: Tensor

    @property
    def aleatoric_variance(self) -> Tensor:
        """Irreducible noise variance."""
        return self.beta / (self.alpha - 1.0 + 1e-8)

    @property
    def epistemic_variance(self) -> Tensor:
        """Model-parameter uncertainty variance."""
        return self.beta / (self.nu * (self.alpha - 1.0 + 1e-8))

    @property
    def total_variance(self) -> Tensor:
        """Sum of aleatoric and epistemic variances."""
        return self.aleatoric_variance + self.epistemic_variance


class EvidentialRegression(nn.Module):
    """Deep Evidential Regression network.

    Args:
        cfg: EvidentialConfig.
    """

    def __init__(self, cfg: EvidentialConfig) -> None:
        super().__init__()
        self.cfg = cfg

        layers = [nn.Linear(cfg.input_size, cfg.hidden_size), nn.GELU()]
        for _ in range(cfg.depth - 1):
            layers += [nn.Linear(cfg.hidden_size, cfg.hidden_size), nn.GELU()]
        self.backbone = nn.Sequential(*layers)
        # Output 4 * output_size parameters: gamma, nu, alpha, beta
        self.head = nn.Linear(cfg.hidden_size, 4 * cfg.output_size)

    def forward(self, x: Tensor) -> EvidentialOutput:
        """Compute NIG parameters for each input.

        Args:
            x: (batch, input_size) input.

        Returns:
            EvidentialOutput with NIG parameters.
        """
        h = self.backbone(x)
        raw = self.head(h)
        gamma, log_nu, log_alpha, log_beta = raw.chunk(4, dim=-1)

        nu = F.softplus(log_nu) + 1e-6
        alpha = F.softplus(log_alpha) + 1.0 + 1e-6  # alpha > 1
        beta = F.softplus(log_beta) + 1e-6
        return EvidentialOutput(
            gamma=gamma, nu=nu, alpha=alpha, beta=beta,
        )

    def evidential_loss(
        self, output: EvidentialOutput, target: Tensor,
    ) -> Tensor:
        """Negative log-likelihood + evidence regularization.

        Args:
            output: Predicted NIG parameters.
            target: (batch, output_size) target values.

        Returns:
            Scalar evidential loss.
        """
        if target.dim() == 1:
            target = target.unsqueeze(-1)

        gamma, nu, alpha, beta = (
            output.gamma, output.nu, output.alpha, output.beta,
        )

        # Student's-t NLL for the NIG marginal
        two_beta_lambda = 2.0 * beta * (1.0 + nu)
        nll = (
            0.5 * torch.log(math.pi / nu)
            - alpha * torch.log(two_beta_lambda)
            + (alpha + 0.5) * torch.log(
                nu * (target - gamma).pow(2) + two_beta_lambda
            )
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + 0.5)
        )

        # Evidence regularizer: penalize confident wrong predictions
        reg = (target - gamma).abs() * (2.0 * nu + alpha)

        return nll.mean() + self.cfg.lambda_reg * reg.mean()
