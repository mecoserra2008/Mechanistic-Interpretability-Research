"""Skip transcoder with learnable affine bypass.

Adds a learnable skip connection (affine transformation) that handles the
"boring" linear part of the MLP's computation, allowing the sparse features
to focus on the nonlinear, interesting computation.

Architecture:
    output = skip(mlp_input) + sparse_path(mlp_input)
    where skip(x) = W_skip @ x + b_skip

Reference:
    "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.transcoders.config import TranscoderConfig
from mech_interp.transcoders.transcoder import Transcoder


class SkipTranscoder(Transcoder):
    """Skip transcoder with affine skip connection.

    The skip connection handles the linear part of the MLP, while the
    sparse path captures non-linear feature interactions.

    Args:
        cfg: Transcoder configuration.
    """

    def __init__(self, cfg: TranscoderConfig) -> None:
        super().__init__(cfg)

        # Learnable skip connection
        self.W_skip = nn.Parameter(torch.eye(cfg.d_model))
        self.b_skip = nn.Parameter(torch.zeros(cfg.d_model))

    def skip(self, mlp_input: Tensor) -> Tensor:
        """Apply the skip connection.

        Args:
            mlp_input: (..., d_model) input tensor.

        Returns:
            (..., d_model) skip output.
        """
        return mlp_input @ self.W_skip + self.b_skip

    def forward(
        self, mlp_input: Tensor, mlp_output: Tensor | None = None,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Forward pass combining skip and sparse paths.

        Args:
            mlp_input: Input to the MLP layer.
            mlp_output: Actual MLP output (target for training).

        Returns:
            Tuple of (predicted_output, features, loss_dict).
        """
        features = self.encode(mlp_input)
        sparse_out = self.decode(features)
        skip_out = self.skip(mlp_input)
        output_hat = skip_out + sparse_out

        loss_dict = {}
        if mlp_output is not None:
            mse_loss = (mlp_output - output_hat).pow(2).mean()
            l1_loss = features.abs().sum(dim=-1).mean()
            total_loss = mse_loss + self.cfg.l1_coeff * l1_loss

            loss_dict = {
                "mse_loss": mse_loss,
                "l1_loss": l1_loss,
                "total_loss": total_loss,
                "l0": (features > 0).float().sum(dim=-1).mean(),
            }

        return output_hat, features, loss_dict
