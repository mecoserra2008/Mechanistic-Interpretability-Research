"""Standard Sparse Autoencoder with ReLU activation and L1 penalty.

Architecture:
    x -> (x - b_dec) @ W_enc + b_enc -> ReLU -> features
    features @ W_dec + b_dec -> x_hat

Loss:
    L = MSE(x, x_hat) + l1_coeff * L1(features)

Reference:
    "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"
    (Anthropic, 2023) - https://transformer-circuits.pub/2023/monosemantic-features
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.config import SAEConfig


class StandardSAE(nn.Module):
    """Standard Sparse Autoencoder with ReLU + L1 sparsity.

    The encoder projects activations into an overcomplete dictionary space.
    ReLU activation ensures non-negative features, and an L1 penalty on the
    feature activations encourages sparsity.

    Args:
        cfg: SAE configuration.
    """

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Encoder: maps activations to sparse feature space
        self.W_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))

        # Decoder: reconstructs activations from features
        self.W_dec = nn.Parameter(torch.empty(cfg.d_sae, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Kaiming uniform initialization."""
        nn.init.kaiming_uniform_(self.W_enc)
        nn.init.kaiming_uniform_(self.W_dec)
        if self.cfg.normalize_decoder:
            self._normalize_decoder()

    def _normalize_decoder(self) -> None:
        """Normalize decoder columns to unit norm."""
        with torch.no_grad():
            norms = self.W_dec.norm(dim=1, keepdim=True)
            self.W_dec.data = self.W_dec.data / (norms + 1e-8)

    def encode(self, x: Tensor) -> Tensor:
        """Encode activations into sparse feature space.

        Args:
            x: (batch, d_model) or (batch, seq, d_model) activation tensor.

        Returns:
            Sparse feature activations of shape (..., d_sae).
        """
        x_centered = x - self.b_dec
        pre_acts = x_centered @ self.W_enc + self.b_enc
        return torch.relu(pre_acts)

    def decode(self, features: Tensor) -> Tensor:
        """Reconstruct activations from sparse features.

        Args:
            features: (..., d_sae) sparse feature tensor.

        Returns:
            Reconstructed activations of shape (..., d_model).
        """
        return features @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Full forward pass with loss computation.

        Args:
            x: Input activations of shape (..., d_model).

        Returns:
            Tuple of (reconstructed, features, loss_dict) where:
            - reconstructed: (..., d_model) reconstructed activations
            - features: (..., d_sae) sparse feature activations
            - loss_dict: Dictionary with 'mse_loss', 'l1_loss', 'total_loss', 'l0'
        """
        features = self.encode(x)
        x_hat = self.decode(features)

        # Losses
        mse_loss = (x - x_hat).pow(2).mean()
        l1_loss = features.abs().sum(dim=-1).mean()
        total_loss = mse_loss + self.cfg.l1_coeff * l1_loss

        # L0: average number of active features
        l0 = (features > 0).float().sum(dim=-1).mean()

        loss_dict = {
            "mse_loss": mse_loss,
            "l1_loss": l1_loss,
            "total_loss": total_loss,
            "l0": l0,
        }

        return x_hat, features, loss_dict

    @torch.no_grad()
    def remove_parallel_decoder_grad(self) -> None:
        """Remove gradient component parallel to decoder directions.

        This ensures decoder columns stay normalized during training,
        as recommended in the Anthropic SAE training methodology.
        """
        if self.W_dec.grad is not None:
            dec_normed = self.W_dec.data / (self.W_dec.data.norm(dim=1, keepdim=True) + 1e-8)
            parallel = (self.W_dec.grad * dec_normed).sum(dim=1, keepdim=True) * dec_normed
            self.W_dec.grad.data -= parallel
