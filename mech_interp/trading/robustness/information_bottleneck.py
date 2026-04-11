"""Variational Information Bottleneck (VIB).

The Information Bottleneck principle (Tishby) says that a good
representation should minimize I(X; Z) while maximizing I(Z; Y).
That is, the representation Z should contain just enough information
about the input X to predict Y, and nothing more.

For noisy financial data, this is extremely useful: the bottleneck
forces the model to discard noise and keep only predictive information.
In practice, the variational approximation (VIB, Alemi et al.) uses a
Gaussian encoder and KL regularization:

    L = E[CE(y, f(z))] + beta * KL(q(z|x) || N(0, I))

where z ~ q(z|x) = N(mu(x), sigma(x)^2) and beta controls the
compression-prediction tradeoff.

Reference:
    Tishby et al., "The Information Bottleneck Method" (1999)
    Alemi et al., "Deep Variational Information Bottleneck" (ICLR 2017)
    https://arxiv.org/abs/1612.00410
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class VIBConfig:
    """Configuration for the variational information bottleneck.

    Attributes:
        input_size: Input feature dimension.
        latent_size: Bottleneck dimension.
        hidden_size: Encoder/decoder hidden size.
        output_size: Output dimension.
        beta: KL coefficient; higher = more compression.
    """

    input_size: int = 8
    latent_size: int = 4
    hidden_size: int = 32
    output_size: int = 1
    beta: float = 1e-2


class VariationalInformationBottleneck(nn.Module):
    """VIB module with Gaussian latent bottleneck.

    Encodes input into a Gaussian distribution over a latent
    representation, samples via reparameterization, then decodes to
    the target. KL divergence to a unit Gaussian prior acts as the
    information bottleneck.

    Args:
        cfg: VIBConfig.
    """

    def __init__(self, cfg: VIBConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.encoder = nn.Sequential(
            nn.Linear(cfg.input_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(cfg.hidden_size, cfg.latent_size)
        self.log_sigma_head = nn.Linear(cfg.hidden_size, cfg.latent_size)

        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.output_size),
        )

    def encode(
        self, x: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Encode input to Gaussian parameters.

        Args:
            x: (batch, input_size) input.

        Returns:
            Tuple of (mu, log_sigma), each (batch, latent_size).
        """
        h = self.encoder(x)
        mu = self.mu_head(h)
        log_sigma = self.log_sigma_head(h).clamp(min=-5, max=5)
        return mu, log_sigma

    def reparameterize(self, mu: Tensor, log_sigma: Tensor) -> Tensor:
        """Sample from N(mu, sigma^2) via the reparameterization trick."""
        sigma = log_sigma.exp()
        eps = torch.randn_like(mu)
        return mu + sigma * eps

    def forward(
        self, x: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Full forward pass.

        Args:
            x: (batch, input_size) input.

        Returns:
            Tuple of (output, mu, log_sigma).
        """
        mu, log_sigma = self.encode(x)
        z = self.reparameterize(mu, log_sigma)
        output = self.decoder(z)
        return output, mu, log_sigma

    def kl_divergence(self, mu: Tensor, log_sigma: Tensor) -> Tensor:
        """KL divergence from N(mu, sigma^2) to N(0, I).

        KL = 0.5 * sum(mu^2 + sigma^2 - 1 - 2 log sigma)
        """
        return (
            0.5
            * (mu.pow(2) + (2 * log_sigma).exp() - 1.0 - 2 * log_sigma).sum(dim=-1).mean()
        )

    def compute_loss(
        self,
        x: Tensor,
        y: Tensor,
        task_loss_fn: Optional[nn.Module] = None,
    ) -> Tensor:
        """Combined task loss + KL bottleneck loss.

        Args:
            x: Inputs.
            y: Targets.
            task_loss_fn: Loss function for the downstream task.
                Defaults to MSE.

        Returns:
            Scalar total loss.
        """
        if task_loss_fn is None:
            task_loss_fn = nn.MSELoss()
        output, mu, log_sigma = self(x)
        task_loss = task_loss_fn(output, y)
        kl = self.kl_divergence(mu, log_sigma)
        return task_loss + self.cfg.beta * kl
