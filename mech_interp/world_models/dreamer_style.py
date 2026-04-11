"""DreamerV3-style latent world model.

Dreamer uses a latent dynamics model to learn a compact representation
of the environment. Instead of predicting raw observations directly,
it predicts in a low-dimensional latent space, which is both more
data-efficient and more robust to noise.

The RSSM (Recurrent State Space Model) architecture splits the latent
into a deterministic state `h` and a stochastic state `z`. At each
step:
    h_t = f(h_{t-1}, z_{t-1}, a_{t-1})  # deterministic recurrence
    z_t ~ q(z_t | h_t, x_t)             # stochastic posterior
    prior: p(z_t | h_t)

Losses:
    reconstruction: decoder(h_t, z_t) ~ x_t
    KL balance: KL(q || sg(p)) + alpha * KL(sg(q) || p)
    reward / return prediction head (optional)

For trading, we use the world model to:
- Imagine market trajectories from a compact state
- Train policies in imagination (sample-efficient)
- Detect regime changes as increases in prior KL divergence

This is a minimal reference implementation suitable for small
experiments, not a full DreamerV3 reproduction.

Reference:
    Hafner et al., "Mastering Diverse Domains through World Models"
    (2023) - https://arxiv.org/abs/2301.04104
    Hafner et al., "Dream to Control" (DreamerV1, ICLR 2020)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class DreamerConfig:
    """Configuration for the Dreamer-style world model.

    Attributes:
        obs_size: Observation dimension.
        action_size: Action dimension (0 for no actions).
        deter_size: Deterministic latent dimension.
        stoch_size: Stochastic latent dimension.
        hidden_size: Hidden dimension of encoders/decoders.
        kl_balance: Alpha parameter for KL balancing.
        kl_free_bits: Minimum KL per dimension (nats).
    """

    obs_size: int = 4
    action_size: int = 0
    deter_size: int = 32
    stoch_size: int = 16
    hidden_size: int = 32
    kl_balance: float = 0.8
    kl_free_bits: float = 1.0


def symlog(x: Tensor) -> Tensor:
    """Symmetric log transformation used by DreamerV3 for stable targets."""
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: Tensor) -> Tensor:
    """Inverse of symlog."""
    return torch.sign(x) * (torch.expm1(x.abs()))


class RecurrentStateSpaceModel(nn.Module):
    """Dreamer-style RSSM latent dynamics.

    Args:
        cfg: DreamerConfig.
    """

    def __init__(self, cfg: DreamerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(cfg.obs_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
        )

        # Deterministic recurrence (GRU) over (z, a, h)
        recurrent_input = cfg.stoch_size + cfg.action_size
        self.rnn = nn.GRUCell(recurrent_input, cfg.deter_size)

        # Prior p(z | h)
        self.prior = nn.Sequential(
            nn.Linear(cfg.deter_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, 2 * cfg.stoch_size),
        )

        # Posterior q(z | h, x)
        self.posterior = nn.Sequential(
            nn.Linear(cfg.deter_size + cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, 2 * cfg.stoch_size),
        )

        # Decoder p(x | h, z)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.deter_size + cfg.stoch_size, cfg.hidden_size),
            nn.GELU(),
            nn.Linear(cfg.hidden_size, cfg.obs_size),
        )

    def _gaussian(self, params: Tensor) -> Tuple[Tensor, Tensor]:
        mu, log_sigma = params.chunk(2, dim=-1)
        log_sigma = log_sigma.clamp(min=-5, max=5)
        return mu, log_sigma

    def _sample(self, mu: Tensor, log_sigma: Tensor) -> Tensor:
        sigma = log_sigma.exp()
        return mu + sigma * torch.randn_like(mu)

    def observe(
        self,
        obs: Tensor,
        actions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Run the RSSM over a sequence with posterior sampling.

        Args:
            obs: (batch, seq, obs_size) observations.
            actions: Optional (batch, seq, action_size) actions.

        Returns:
            Tuple of (h_seq, z_seq, prior_params_seq, post_params_seq,
            reconstruction).
        """
        batch, seq, _ = obs.shape
        device = obs.device

        h = torch.zeros(batch, self.cfg.deter_size, device=device)
        z = torch.zeros(batch, self.cfg.stoch_size, device=device)

        h_list, z_list = [], []
        prior_list, post_list = [], []

        for t in range(seq):
            x_t = obs[:, t, :]
            a_t = (
                actions[:, t, :]
                if actions is not None and self.cfg.action_size > 0
                else torch.zeros(
                    batch, self.cfg.action_size, device=device,
                )
            )

            rnn_in = torch.cat([z, a_t], dim=-1)
            h = self.rnn(rnn_in, h)

            prior_params = self.prior(h)
            prior_mu, prior_log_sigma = self._gaussian(prior_params)

            x_enc = self.obs_encoder(x_t)
            post_params = self.posterior(torch.cat([h, x_enc], dim=-1))
            post_mu, post_log_sigma = self._gaussian(post_params)

            z = self._sample(post_mu, post_log_sigma)

            h_list.append(h)
            z_list.append(z)
            prior_list.append(torch.cat([prior_mu, prior_log_sigma], dim=-1))
            post_list.append(torch.cat([post_mu, post_log_sigma], dim=-1))

        h_seq = torch.stack(h_list, dim=1)
        z_seq = torch.stack(z_list, dim=1)
        prior_seq = torch.stack(prior_list, dim=1)
        post_seq = torch.stack(post_list, dim=1)

        # Decode all steps
        hz = torch.cat([h_seq, z_seq], dim=-1)
        reconstruction = self.decoder(hz)

        return h_seq, z_seq, prior_seq, post_seq, reconstruction

    def imagine(
        self,
        initial_h: Tensor,
        initial_z: Tensor,
        horizon: int,
        actions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Roll out the world model in imagination.

        Args:
            initial_h: (batch, deter_size) starting deterministic state.
            initial_z: (batch, stoch_size) starting stochastic state.
            horizon: Number of imagination steps.
            actions: Optional (batch, horizon, action_size) actions.

        Returns:
            Tuple of (imagined_h, imagined_z, imagined_obs).
        """
        h = initial_h
        z = initial_z
        batch = h.size(0)
        device = h.device

        h_list, z_list = [], []
        for t in range(horizon):
            a_t = (
                actions[:, t, :]
                if actions is not None and self.cfg.action_size > 0
                else torch.zeros(
                    batch, self.cfg.action_size, device=device,
                )
            )
            rnn_in = torch.cat([z, a_t], dim=-1)
            h = self.rnn(rnn_in, h)

            prior_params = self.prior(h)
            prior_mu, prior_log_sigma = self._gaussian(prior_params)
            z = self._sample(prior_mu, prior_log_sigma)

            h_list.append(h)
            z_list.append(z)

        h_seq = torch.stack(h_list, dim=1)
        z_seq = torch.stack(z_list, dim=1)
        hz = torch.cat([h_seq, z_seq], dim=-1)
        obs = self.decoder(hz)
        return h_seq, z_seq, obs

    def compute_loss(
        self,
        obs: Tensor,
        actions: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute reconstruction + KL balancing loss.

        Args:
            obs: (batch, seq, obs_size) target observations.
            actions: Optional actions.

        Returns:
            Scalar loss.
        """
        _, _, prior_seq, post_seq, recon = self.observe(obs, actions)

        # Reconstruction with symlog targets
        recon_loss = F.mse_loss(symlog(recon), symlog(obs))

        prior_mu, prior_log_sigma = self._gaussian(prior_seq)
        post_mu, post_log_sigma = self._gaussian(post_seq)

        # KL between Gaussian posterior and prior
        def gauss_kl(mu_q, ls_q, mu_p, ls_p):
            var_q = (2 * ls_q).exp()
            var_p = (2 * ls_p).exp()
            return (
                ls_p - ls_q
                + (var_q + (mu_q - mu_p) ** 2) / (2 * var_p)
                - 0.5
            ).sum(dim=-1)

        kl_dyn = gauss_kl(
            post_mu.detach(), post_log_sigma.detach(),
            prior_mu, prior_log_sigma,
        )
        kl_rep = gauss_kl(
            post_mu, post_log_sigma,
            prior_mu.detach(), prior_log_sigma.detach(),
        )

        alpha = self.cfg.kl_balance
        kl = alpha * kl_dyn + (1.0 - alpha) * kl_rep
        # Free bits
        kl = kl.clamp(min=self.cfg.kl_free_bits).mean()

        return recon_loss + kl


class LatentWorldModel(nn.Module):
    """High-level interface around the RSSM for training and sampling.

    Args:
        cfg: DreamerConfig.
    """

    def __init__(self, cfg: DreamerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rssm = RecurrentStateSpaceModel(cfg)

    def forward(self, obs: Tensor) -> Tensor:
        """Return reconstruction loss for training."""
        return self.rssm.compute_loss(obs)

    @torch.no_grad()
    def imagine_future(
        self,
        context_obs: Tensor,
        horizon: int,
    ) -> Tensor:
        """Given context observations, imagine future trajectories.

        Args:
            context_obs: (batch, seq, obs_size) historical context.
            horizon: Imagination horizon.

        Returns:
            (batch, horizon, obs_size) imagined future observations.
        """
        h_seq, z_seq, _, _, _ = self.rssm.observe(context_obs)
        initial_h = h_seq[:, -1, :]
        initial_z = z_seq[:, -1, :]
        _, _, imagined_obs = self.rssm.imagine(
            initial_h, initial_z, horizon,
        )
        return imagined_obs
