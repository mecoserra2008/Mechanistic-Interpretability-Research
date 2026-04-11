"""Gated Sparse Autoencoder.

Gated SAEs separate the feature *detection* computation from the feature
*magnitude* computation. A gate network decides which features are active,
while a magnitude network estimates activation strength. This addresses
the "shrinkage bias" of standard SAEs, where the L1 penalty causes active
features to underestimate their true magnitude.

Architecture:
    pre_gate = (x - b_dec) @ W_gate + b_gate
    pre_mag  = (x - b_dec) @ W_mag + b_mag
    gate = ReLU(pre_gate) > 0    # heaviside, straight-through
    features = gate * ReLU(pre_mag)

Loss:
    L = MSE(x, x_hat) + l1_coeff * |pre_gate| + MSE(x, gate_only_reconstruction)

The auxiliary MSE loss on gate-only reconstruction is the "gated frozen
auxiliary loss" trick from the DeepMind paper: it ensures the gate
network learns meaningful sparsity patterns even though the magnitude
network does the heavy lifting.

Reference:
    Rajamanoharan et al., "Improving Dictionary Learning with Gated
    Sparse Autoencoders" (DeepMind, April 2024)
    https://arxiv.org/abs/2404.16014
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.config import SAEConfig


class GatedSAE(nn.Module):
    """Gated Sparse Autoencoder with separate gate and magnitude paths.

    The gate network uses a frozen auxiliary reconstruction loss to
    learn feature *which-are-active* decisions, while the magnitude
    network learns activation strengths without shrinkage bias.

    Args:
        cfg: SAE configuration (L1 coefficient applies to the gate
            network).
    """

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Gate network: decides which features are active
        self.W_gate = nn.Parameter(torch.empty(cfg.d_model, cfg.d_sae))
        self.b_gate = nn.Parameter(torch.zeros(cfg.d_sae))

        # Magnitude network: shares encoder direction with gate, but
        # has its own scale (r_mag) and bias (b_mag). This is the
        # "weight sharing" trick from the paper that reduces parameter
        # count while keeping the gate/magnitude split.
        self.r_mag = nn.Parameter(torch.zeros(cfg.d_sae))
        self.b_mag = nn.Parameter(torch.zeros(cfg.d_sae))

        # Shared decoder
        self.W_dec = nn.Parameter(torch.empty(cfg.d_sae, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with Kaiming uniform."""
        nn.init.kaiming_uniform_(self.W_gate)
        nn.init.kaiming_uniform_(self.W_dec)
        if self.cfg.normalize_decoder:
            self._normalize_decoder()

    @torch.no_grad()
    def _normalize_decoder(self) -> None:
        """Normalize decoder rows to unit norm."""
        norms = self.W_dec.norm(dim=1, keepdim=True)
        self.W_dec.data = self.W_dec.data / (norms + 1e-8)

    def encode(self, x: Tensor) -> Tensor:
        """Encode with gated activation.

        Args:
            x: (..., d_model) activation tensor.

        Returns:
            (..., d_sae) gated feature activations.
        """
        x_centered = x - self.b_dec

        # Gate network: heaviside of pre-activation
        pre_gate = x_centered @ self.W_gate + self.b_gate
        gate = (pre_gate > 0).to(pre_gate.dtype)

        # Magnitude network: ReLU of exp-scaled pre-activation
        # W_mag is shared with W_gate via elementwise exp(r_mag) scaling
        W_mag_scale = self.r_mag.exp()
        pre_mag = x_centered @ (self.W_gate * W_mag_scale) + self.b_mag
        mag = torch.relu(pre_mag)

        return gate * mag

    def encode_gate_only(self, x: Tensor) -> Tensor:
        """Encode using only the gate network (for auxiliary loss).

        Args:
            x: (..., d_model) activation tensor.

        Returns:
            (..., d_sae) gate-network-only activations.
        """
        x_centered = x - self.b_dec
        pre_gate = x_centered @ self.W_gate + self.b_gate
        return torch.relu(pre_gate)

    def decode(self, features: Tensor) -> Tensor:
        """Reconstruct activations from features."""
        return features @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Full forward pass with gated loss computation.

        Returns:
            Tuple of (reconstruction, features, loss_dict). The loss_dict
            contains:
                - mse_loss: Main reconstruction loss
                - l1_loss: Sparsity penalty on gate network
                - aux_loss: Auxiliary gate-only reconstruction loss
                - total_loss: Sum of all losses
                - l0: Mean active features
        """
        features = self.encode(x)
        x_hat = self.decode(features)

        gate_features = self.encode_gate_only(x)

        # Use the detached decoder and bias for auxiliary loss -- the
        # auxiliary loss only trains the gate network, not the decoder.
        with torch.no_grad():
            W_dec_frozen = self.W_dec.detach()
            b_dec_frozen = self.b_dec.detach()
        x_hat_aux = gate_features @ W_dec_frozen + b_dec_frozen

        mse_loss = (x - x_hat).pow(2).mean()
        aux_loss = (x - x_hat_aux).pow(2).mean()
        l1_loss = gate_features.abs().sum(dim=-1).mean()
        total_loss = mse_loss + self.cfg.l1_coeff * l1_loss + aux_loss

        l0 = (features > 0).float().sum(dim=-1).mean()

        loss_dict = {
            "mse_loss": mse_loss,
            "l1_loss": l1_loss,
            "aux_loss": aux_loss,
            "total_loss": total_loss,
            "l0": l0,
        }
        return x_hat, features, loss_dict
