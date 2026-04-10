"""JumpReLU Sparse Autoencoder with learnable per-feature thresholds.

JumpReLU uses a discontinuous activation function: f(x) = x * (x > threshold),
where the threshold is a learnable parameter for each feature. This provides
a middle ground between soft L1 sparsity and hard TopK sparsity.

Reference:
    - "JumpReLU SAEs" section in Anthropic's SAE training research
    - DeepMind's "Jumping Ahead: Improving Reconstruction Fidelity with
      JumpReLU Sparse Autoencoders" (Rajamanoharan et al., 2024)
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.config import SAEConfig


class JumpReLUSAE(nn.Module):
    """JumpReLU Sparse Autoencoder with learnable thresholds.

    Each feature has a learnable threshold. Activations below the threshold
    are set to zero; those above are passed through unchanged (not shifted).
    The threshold is optimized during training using a straight-through
    estimator for the gradient of the discontinuous step function.

    Args:
        cfg: SAE configuration.
    """

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.W_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))
        self.W_dec = nn.Parameter(torch.empty(cfg.d_sae, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))

        # Learnable per-feature thresholds (in log space for positivity)
        self.log_threshold = nn.Parameter(
            torch.full((cfg.d_sae,), fill_value=torch.tensor(cfg.jumprelu_init_threshold).log().item())
        )

        self.bandwidth = cfg.jumprelu_bandwidth
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.W_enc)
        nn.init.kaiming_uniform_(self.W_dec)
        if self.cfg.normalize_decoder:
            self._normalize_decoder()

    def _normalize_decoder(self) -> None:
        with torch.no_grad():
            norms = self.W_dec.norm(dim=1, keepdim=True)
            self.W_dec.data = self.W_dec.data / (norms + 1e-8)

    @property
    def threshold(self) -> Tensor:
        """Get the actual threshold values (exponentiated from log space)."""
        return self.log_threshold.exp()

    def _jumprelu(self, pre_acts: Tensor) -> Tensor:
        """Apply JumpReLU activation: x * (x > threshold).

        Uses a straight-through estimator for gradients through the
        discontinuous step function.

        Args:
            pre_acts: Pre-activation values of shape (..., d_sae).

        Returns:
            Activated values with sub-threshold entries zeroed.
        """
        threshold = self.threshold
        mask = (pre_acts > threshold).float()

        if self.training:
            # Straight-through estimator: use sigmoid approximation for gradient
            soft_mask = torch.sigmoid((pre_acts - threshold) / self.bandwidth)
            mask = mask + (soft_mask - soft_mask.detach())

        return pre_acts * mask

    def encode(self, x: Tensor) -> Tensor:
        """Encode with JumpReLU activation."""
        x_centered = x - self.b_dec
        pre_acts = x_centered @ self.W_enc + self.b_enc
        return self._jumprelu(pre_acts)

    def decode(self, features: Tensor) -> Tensor:
        """Reconstruct activations from sparse features."""
        return features @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Full forward pass with loss computation.

        JumpReLU uses an L0-like sparsity penalty based on the expected
        number of active features, rather than an L1 penalty.

        Returns:
            Tuple of (reconstructed, features, loss_dict).
        """
        features = self.encode(x)
        x_hat = self.decode(features)

        mse_loss = (x - x_hat).pow(2).mean()
        l0 = (features > 0).float().sum(dim=-1).mean()

        # Sparsity loss: penalize expected number of active features
        # using the soft mask for differentiability
        pre_acts = (x - self.b_dec) @ self.W_enc + self.b_enc
        expected_active = torch.sigmoid((pre_acts - self.threshold) / self.bandwidth).sum(dim=-1).mean()
        sparsity_loss = self.cfg.l1_coeff * expected_active

        total_loss = mse_loss + sparsity_loss

        loss_dict = {
            "mse_loss": mse_loss,
            "sparsity_loss": sparsity_loss,
            "total_loss": total_loss,
            "l0": l0,
            "mean_threshold": self.threshold.mean(),
        }

        return x_hat, features, loss_dict
