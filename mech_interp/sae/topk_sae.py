"""TopK Sparse Autoencoder with structural sparsity.

Instead of an L1 penalty, the TopK SAE enforces sparsity structurally by
keeping only the top-k feature activations and zeroing the rest. This removes
the need to tune the L1 coefficient.

Reference:
    - "Scaling and evaluating sparse autoencoders" (Gao et al., 2024)
    - SAELens implementation of BatchTopK and TopK architectures
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.config import SAEConfig


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder with structural sparsity enforcement.

    The encoder computes feature activations, then only the top-k values
    are kept. All other features are set to zero. This guarantees an
    exact L0 of k per input.

    Args:
        cfg: SAE configuration. Uses cfg.k for the number of active features.
    """

    def __init__(self, cfg: SAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.k = cfg.k

        self.W_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))
        self.W_dec = nn.Parameter(torch.empty(cfg.d_sae, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))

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

    def _topk_activation(self, pre_acts: Tensor) -> Tensor:
        """Apply top-k selection to feature activations.

        Args:
            pre_acts: Pre-activation values of shape (..., d_sae).

        Returns:
            Sparse activations with only top-k values preserved.
        """
        # ReLU first, then select top-k
        activated = torch.relu(pre_acts)
        topk_values, topk_indices = torch.topk(activated, k=self.k, dim=-1)

        # Create sparse output
        result = torch.zeros_like(activated)
        result.scatter_(-1, topk_indices, topk_values)
        return result

    def encode(self, x: Tensor) -> Tensor:
        """Encode with top-k sparsity.

        Args:
            x: (..., d_model) activation tensor.

        Returns:
            Sparse feature activations with exactly k non-zero values.
        """
        x_centered = x - self.b_dec
        pre_acts = x_centered @ self.W_enc + self.b_enc
        return self._topk_activation(pre_acts)

    def decode(self, features: Tensor) -> Tensor:
        """Reconstruct activations from sparse features."""
        return features @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Full forward pass with loss computation.

        Note: TopK does not need an L1 loss since sparsity is structurally enforced.
        The loss is purely reconstruction MSE.

        Returns:
            Tuple of (reconstructed, features, loss_dict).
        """
        features = self.encode(x)
        x_hat = self.decode(features)

        mse_loss = (x - x_hat).pow(2).mean()
        l0 = (features > 0).float().sum(dim=-1).mean()

        loss_dict = {
            "mse_loss": mse_loss,
            "total_loss": mse_loss,
            "l0": l0,
        }

        return x_hat, features, loss_dict
