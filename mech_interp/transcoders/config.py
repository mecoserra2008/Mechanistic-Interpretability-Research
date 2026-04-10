"""Transcoder configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TranscoderConfig:
    """Configuration for Transcoders.

    Attributes:
        d_model: Input/output dimension (residual stream width).
        d_hidden: Sparse hidden dimension (dictionary size).
        l1_coeff: L1 sparsity coefficient.
        lr: Learning rate.
        skip_connection: Whether to include a learnable skip connection.
        n_layers: Number of layers for cross-layer transcoders.
        normalize_decoder: Whether to normalize decoder weights.
        device: Device for the transcoder.
    """

    d_model: int = 768
    d_hidden: int = 768 * 8
    l1_coeff: float = 1e-4
    lr: float = 4e-4
    skip_connection: bool = False
    n_layers: int = 1
    normalize_decoder: bool = True
    device: str = "cpu"
