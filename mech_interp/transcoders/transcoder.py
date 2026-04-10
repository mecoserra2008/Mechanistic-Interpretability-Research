"""Standard MLP-replacement transcoder.

A transcoder maps the input of an MLP layer to its output through a sparse
bottleneck, learning a dictionary of features that explains the MLP's
computation. Unlike SAEs which reconstruct activations at a single site,
transcoders learn the input->output mapping.

Architecture:
    mlp_input -> W_enc -> ReLU -> sparse features -> W_dec -> mlp_output_hat

Reference:
    "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.transcoders.config import TranscoderConfig


class Transcoder(nn.Module):
    """Standard MLP-replacement transcoder.

    Maps MLP input to MLP output through a sparse feature bottleneck.
    Each feature represents a specific input pattern that triggers a
    specific output contribution.

    Args:
        cfg: Transcoder configuration.
    """

    def __init__(self, cfg: TranscoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.W_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.d_hidden))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_hidden))
        self.W_dec = nn.Parameter(torch.empty(cfg.d_hidden, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))
        self.b_enc_input = nn.Parameter(torch.zeros(cfg.d_model))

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

    def encode(self, mlp_input: Tensor) -> Tensor:
        """Encode MLP input into sparse features.

        Args:
            mlp_input: (..., d_model) MLP input activations.

        Returns:
            Sparse feature activations of shape (..., d_hidden).
        """
        centered = mlp_input - self.b_enc_input
        pre_acts = centered @ self.W_enc + self.b_enc
        return torch.relu(pre_acts)

    def decode(self, features: Tensor) -> Tensor:
        """Decode sparse features to MLP output.

        Args:
            features: (..., d_hidden) sparse feature tensor.

        Returns:
            Predicted MLP output of shape (..., d_model).
        """
        return features @ self.W_dec + self.b_dec

    def forward(
        self, mlp_input: Tensor, mlp_output: Tensor | None = None,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Forward pass with loss computation.

        Args:
            mlp_input: Input to the MLP layer.
            mlp_output: Actual MLP output (target for training).

        Returns:
            Tuple of (predicted_output, features, loss_dict).
        """
        features = self.encode(mlp_input)
        output_hat = self.decode(features)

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
