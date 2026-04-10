"""Cross-Layer Transcoder (CLT).

Cross-layer transcoders extend standard transcoders by allowing features to
read from one layer's residual stream and contribute to multiple subsequent
MLP outputs. This captures cross-layer computational patterns that single-layer
transcoders miss.

Architecture:
    residual[layer_i] -> shared encoder -> features -> decoder[layer_j] for j > i

Reference:
    "Circuit Tracing: Revealing Computational Graphs in Language Models"
    (Anthropic, March 2025)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.transcoders.config import TranscoderConfig


class CrossLayerTranscoder(nn.Module):
    """Cross-Layer Transcoder (CLT).

    Features read from one layer's residual stream and can contribute to
    the MLP outputs of multiple subsequent layers. This models cross-layer
    computational dependencies.

    Args:
        cfg: Transcoder configuration. Uses cfg.n_layers for the span.
    """

    def __init__(self, cfg: TranscoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Shared encoder reads from residual stream
        self.W_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.d_hidden))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_hidden))
        self.b_enc_input = nn.Parameter(torch.zeros(cfg.d_model))

        # Per-layer decoders contribute to each layer's MLP output
        self.W_decs = nn.ParameterList([
            nn.Parameter(torch.empty(cfg.d_hidden, cfg.d_model))
            for _ in range(cfg.n_layers)
        ])
        self.b_decs = nn.ParameterList([
            nn.Parameter(torch.zeros(cfg.d_model))
            for _ in range(cfg.n_layers)
        ])

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.W_enc)
        for W_dec in self.W_decs:
            nn.init.kaiming_uniform_(W_dec)

    def encode(self, residual: Tensor) -> Tensor:
        """Encode residual stream into shared features.

        Args:
            residual: (..., d_model) residual stream from the source layer.

        Returns:
            Sparse feature activations of shape (..., d_hidden).
        """
        centered = residual - self.b_enc_input
        pre_acts = centered @ self.W_enc + self.b_enc
        return torch.relu(pre_acts)

    def decode_for_layer(self, features: Tensor, layer_idx: int) -> Tensor:
        """Decode features for a specific target layer.

        Args:
            features: (..., d_hidden) sparse feature tensor.
            layer_idx: Index of the target layer (0 to n_layers-1).

        Returns:
            MLP output contribution for the target layer.
        """
        return features @ self.W_decs[layer_idx] + self.b_decs[layer_idx]

    def forward(
        self,
        residual: Tensor,
        mlp_outputs: Optional[Dict[int, Tensor]] = None,
    ) -> Tuple[Dict[int, Tensor], Tensor, Dict[str, Tensor]]:
        """Forward pass computing contributions to all target layers.

        Args:
            residual: (..., d_model) residual stream input.
            mlp_outputs: Dict mapping layer_idx -> actual MLP output (for training).

        Returns:
            Tuple of (predicted_outputs_dict, features, loss_dict) where
            predicted_outputs_dict maps layer_idx -> predicted MLP output.
        """
        features = self.encode(residual)

        predictions = {}
        for i in range(self.cfg.n_layers):
            predictions[i] = self.decode_for_layer(features, i)

        loss_dict = {}
        if mlp_outputs is not None:
            total_mse = torch.tensor(0.0, device=residual.device)
            for i, target in mlp_outputs.items():
                if i in predictions:
                    total_mse = total_mse + (target - predictions[i]).pow(2).mean()

            l1_loss = features.abs().sum(dim=-1).mean()
            total_loss = total_mse + self.cfg.l1_coeff * l1_loss

            loss_dict = {
                "mse_loss": total_mse,
                "l1_loss": l1_loss,
                "total_loss": total_loss,
                "l0": (features > 0).float().sum(dim=-1).mean(),
            }

        return predictions, features, loss_dict
