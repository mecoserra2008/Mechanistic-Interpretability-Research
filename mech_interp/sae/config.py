"""SAE configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class SAEConfig:
    """Configuration for Sparse Autoencoders.

    The expansion factor (d_sae / d_model) controls the overcomplete dictionary
    size. Typical values range from 4x to 64x. Larger dictionaries can capture
    more features but require more data and compute to train.

    Attributes:
        d_model: Input activation dimension.
        d_sae: SAE latent dimension (dictionary size).
        l1_coeff: L1 sparsity penalty coefficient (for StandardSAE).
        lr: Learning rate for training.
        k: Number of active features for TopKSAE.
        jumprelu_init_threshold: Initial threshold for JumpReLU activations.
        jumprelu_bandwidth: Bandwidth parameter for JumpReLU gradient estimation.
        normalize_decoder: Whether to normalize decoder columns to unit norm.
        tied_weights: Whether encoder weights = decoder weights transposed.
        device: Device for the SAE.
    """

    d_model: int = 768
    d_sae: int = 768 * 8  # 8x expansion factor
    l1_coeff: float = 8e-5
    lr: float = 4e-4
    k: int = 50
    jumprelu_init_threshold: float = 0.01
    jumprelu_bandwidth: float = 0.001
    normalize_decoder: bool = True
    tied_weights: bool = False
    device: str = "cpu"
