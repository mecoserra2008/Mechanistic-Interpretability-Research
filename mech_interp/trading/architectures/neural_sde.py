"""Neural SDE / ODE for continuous-time price dynamics.

Financial prices are stochastic processes. Standard discrete-time NNs
force you to pick a time grid in advance, which is wasteful if the
underlying process is continuous and hurts performance on irregularly
sampled data. Neural ODEs and SDEs model the dynamics directly as:

    dX_t = f_theta(t, X_t) dt + g_theta(t, X_t) dW_t

where f (drift) and g (diffusion) are neural networks. The drift
captures the expected direction, the diffusion captures the volatility.

For trading, this is valuable because:
- Handles irregular sampling natively
- Provides calibrated distributions over future prices
- Can be trained with the adjoint method for memory efficiency
- Enforces inductive biases (smoothness, Ito process constraints)

This module implements a minimal-dependency Neural SDE using Euler-
Maruyama discretization, avoiding the need for `torchsde`. For
production use, we recommend Kidger et al.'s `torchsde` library.

Reference:
    Chen et al., "Neural Ordinary Differential Equations" (NeurIPS 2018)
    Kidger et al., "Neural SDEs as Infinite-Dimensional GANs" (ICML 2021)
    https://arxiv.org/abs/2102.03657
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class SDEConfig:
    """Configuration for Neural SDE / ODE models.

    Attributes:
        state_size: Dimension of the state vector X_t.
        hidden_size: Hidden dimension of drift/diffusion networks.
        noise_size: Dimension of the Brownian motion (diffusion cols).
        num_steps: Euler-Maruyama discretization steps per dt.
        dt: Default time step.
    """

    state_size: int = 1
    hidden_size: int = 16
    noise_size: int = 1
    num_steps: int = 10
    dt: float = 0.01


class _DriftDiffusionNet(nn.Module):
    """Small MLP used for both drift and diffusion."""

    def __init__(
        self, in_dim: int, hidden: int, out_dim: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, t: Tensor, x: Tensor) -> Tensor:
        """Evaluate f(t, x).

        Args:
            t: (batch, 1) scalar time values.
            x: (batch, state_size) current state.

        Returns:
            (batch, out_dim) output.
        """
        tx = torch.cat([t, x], dim=-1)
        return self.net(tx)


class NeuralODE(nn.Module):
    """Continuous-time neural ODE via Euler integration.

    Solves dX/dt = f_theta(t, X) from t_start to t_end using simple
    forward Euler steps. For more accurate integration use the adjoint
    method from `torchdiffeq`.

    Args:
        cfg: SDEConfig (noise_size is ignored).
    """

    def __init__(self, cfg: SDEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.drift = _DriftDiffusionNet(
            1 + cfg.state_size, cfg.hidden_size, cfg.state_size,
        )

    def forward(
        self,
        x0: Tensor,
        t_span: Tensor,
    ) -> Tensor:
        """Integrate the ODE from t_span[0] to t_span[-1].

        Args:
            x0: (batch, state_size) initial state.
            t_span: (n_steps,) times at which to record the solution.

        Returns:
            (n_steps, batch, state_size) trajectory.
        """
        batch = x0.size(0)
        trajectory = [x0]
        x = x0
        for i in range(1, t_span.size(0)):
            dt = (t_span[i] - t_span[i - 1]).item()
            n_sub = self.cfg.num_steps
            sub_dt = dt / n_sub
            for _ in range(n_sub):
                t = torch.full(
                    (batch, 1), t_span[i - 1].item(), device=x.device,
                )
                drift = self.drift(t, x)
                x = x + sub_dt * drift
            trajectory.append(x)
        return torch.stack(trajectory, dim=0)


class NeuralSDE(nn.Module):
    """Neural Stochastic Differential Equation via Euler-Maruyama.

    Solves dX = f(t, X) dt + g(t, X) dW where W is Brownian motion.
    Used to model noisy continuous-time price processes.

    Args:
        cfg: SDEConfig.
    """

    def __init__(self, cfg: SDEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.drift = _DriftDiffusionNet(
            1 + cfg.state_size, cfg.hidden_size, cfg.state_size,
        )
        self.diffusion = _DriftDiffusionNet(
            1 + cfg.state_size,
            cfg.hidden_size,
            cfg.state_size * cfg.noise_size,
        )

    def forward(
        self,
        x0: Tensor,
        t_span: Tensor,
        n_samples: int = 1,
    ) -> Tensor:
        """Simulate SDE trajectories.

        Args:
            x0: (batch, state_size) initial state (possibly replicated).
            t_span: (n_steps,) times at which to record the solution.
            n_samples: Number of stochastic sample paths per initial
                condition.

        Returns:
            (n_samples, n_steps, batch, state_size) trajectories.
        """
        batch = x0.size(0)
        paths = []
        for _ in range(n_samples):
            trajectory = [x0]
            x = x0
            for i in range(1, t_span.size(0)):
                dt = (t_span[i] - t_span[i - 1]).item()
                n_sub = self.cfg.num_steps
                sub_dt = dt / n_sub
                for _ in range(n_sub):
                    t = torch.full(
                        (batch, 1), t_span[i - 1].item(), device=x.device,
                    )
                    drift = self.drift(t, x)
                    diff = self.diffusion(t, x).reshape(
                        batch, self.cfg.state_size, self.cfg.noise_size,
                    )
                    dw = torch.randn(
                        batch, self.cfg.noise_size, device=x.device,
                    ) * (sub_dt ** 0.5)
                    stoch = (diff @ dw.unsqueeze(-1)).squeeze(-1)
                    x = x + sub_dt * drift + stoch
                trajectory.append(x)
            paths.append(torch.stack(trajectory, dim=0))
        return torch.stack(paths, dim=0)

    def log_likelihood(
        self,
        x_traj: Tensor,
        t_span: Tensor,
    ) -> Tensor:
        """Euler-Maruyama log-likelihood of an observed trajectory.

        Treats transitions as Gaussian with mean x_t + f(t, x_t) * dt
        and covariance g(t, x_t) g(t, x_t)^T * dt. Useful for training
        the drift/diffusion networks on historical price data.

        Args:
            x_traj: (n_steps, batch, state_size) observed trajectory.
            t_span: (n_steps,) observation times.

        Returns:
            Scalar log-likelihood (higher = better fit).
        """
        n_steps, batch, state_size = x_traj.shape
        log_lik = torch.zeros(1, device=x_traj.device)
        for i in range(1, n_steps):
            dt = (t_span[i] - t_span[i - 1]).item()
            t = torch.full(
                (batch, 1), t_span[i - 1].item(), device=x_traj.device,
            )
            x_prev = x_traj[i - 1]
            x_curr = x_traj[i]

            drift = self.drift(t, x_prev)
            diff = self.diffusion(t, x_prev).reshape(
                batch, state_size, self.cfg.noise_size,
            )
            cov = diff @ diff.transpose(-1, -2) * dt + 1e-6 * torch.eye(
                state_size, device=x_traj.device,
            )

            mean = x_prev + drift * dt
            residual = (x_curr - mean).unsqueeze(-1)

            # Gaussian log-likelihood
            try:
                inv_cov = torch.linalg.inv(cov)
                log_det = torch.logdet(cov)
            except RuntimeError:
                continue
            mahalanobis = (
                residual.transpose(-1, -2) @ inv_cov @ residual
            ).squeeze(-1).squeeze(-1)
            ll = -0.5 * (
                mahalanobis
                + log_det
                + state_size * torch.log(torch.tensor(2 * torch.pi))
            )
            log_lik = log_lik + ll.mean()

        return log_lik
