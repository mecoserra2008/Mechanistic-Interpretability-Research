"""Matryoshka Sparse Autoencoder with nested feature hierarchies.

Matryoshka SAEs train multiple nested SAEs simultaneously, where the
first m1 features must form a valid SAE, the first m2 > m1 features
must also form a valid SAE, and so on. This produces a *hierarchy*
of features: the earliest features are the most important/general,
while later features capture increasingly specific details.

Training procedure:
    For each nested size m in [m1, m2, ..., d_sae]:
        x_hat_m = features[:, :m] @ W_dec[:m] + b_dec
        loss_m = MSE(x, x_hat_m) + l1 * sum(features[:, :m])
    total_loss = mean over all m of loss_m

The resulting dictionary has a natural ordering: feature 0 is the
most general, feature 1 is the next most general given feature 0,
etc. This enables:
- Automatic feature importance ranking without human inspection
- Graceful degradation: you can truncate the SAE and keep interpretability
- Hierarchical concept discovery: broader concepts at earlier indices

Reference:
    Bussmann et al., "Learning Multi-Level Features with Matryoshka SAEs"
    (2024) - https://arxiv.org/abs/2503.17547
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.config import SAEConfig


class MatryoshkaSAE(nn.Module):
    """Matryoshka Sparse Autoencoder with nested feature hierarchies.

    Trains nested SAEs at multiple truncation sizes simultaneously,
    producing a dictionary where earlier features capture more general
    concepts and later features capture specific details.

    Args:
        cfg: SAE configuration.
        nested_sizes: List of truncation sizes. If None, uses geometric
            spacing from 1/8 of d_sae to full d_sae.
    """

    def __init__(
        self,
        cfg: SAEConfig,
        nested_sizes: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        if nested_sizes is None:
            # Default: 8 nested levels geometrically spaced
            log_max = torch.log2(torch.tensor(float(cfg.d_sae)))
            log_min = log_max - 3  # 1/8 of d_sae
            levels = torch.logspace(
                log_min.item(), log_max.item(), steps=8, base=2.0,
            )
            nested_sizes = sorted({
                max(int(level.item()), 1) for level in levels
            })
            if nested_sizes[-1] != cfg.d_sae:
                nested_sizes.append(cfg.d_sae)

        # Validate
        for size in nested_sizes:
            if not (1 <= size <= cfg.d_sae):
                raise ValueError(
                    f"Nested size {size} out of range [1, {cfg.d_sae}]"
                )
        self.nested_sizes = sorted(set(nested_sizes))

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

    @torch.no_grad()
    def _normalize_decoder(self) -> None:
        norms = self.W_dec.norm(dim=1, keepdim=True)
        self.W_dec.data = self.W_dec.data / (norms + 1e-8)

    def encode(self, x: Tensor) -> Tensor:
        """Encode with full dictionary (no truncation)."""
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        return torch.relu(pre)

    def encode_truncated(self, x: Tensor, size: int) -> Tensor:
        """Encode using only the first `size` features.

        Args:
            x: (..., d_model) input.
            size: Number of features to use.

        Returns:
            (..., size) sparse feature activations.
        """
        pre = (x - self.b_dec) @ self.W_enc[:, :size] + self.b_enc[:size]
        return torch.relu(pre)

    def decode_truncated(self, features: Tensor, size: int) -> Tensor:
        """Decode with the first `size` features only.

        Args:
            features: (..., size) truncated feature activations.
            size: Truncation level (must match features dimension).

        Returns:
            (..., d_model) reconstruction.
        """
        return features @ self.W_dec[:size] + self.b_dec

    def decode(self, features: Tensor) -> Tensor:
        """Full decoder (no truncation)."""
        return features @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Forward pass with nested reconstruction losses.

        Returns:
            (x_hat_full, features_full, loss_dict) where loss_dict has
            keys mse_loss (averaged across nested sizes), mse_m{size}
            for each nested size, l1_loss, total_loss, l0.
        """
        features_full = self.encode(x)
        x_hat_full = self.decode(features_full)

        loss_dict: Dict[str, Tensor] = {}
        mse_terms = []

        # Compute reconstruction loss at each nested size
        for size in self.nested_sizes:
            features_trunc = features_full[..., :size]
            x_hat_trunc = self.decode_truncated(features_trunc, size)
            mse_size = (x - x_hat_trunc).pow(2).mean()
            mse_terms.append(mse_size)
            loss_dict[f"mse_m{size}"] = mse_size

        mse_loss = torch.stack(mse_terms).mean()
        l1_loss = features_full.abs().sum(dim=-1).mean()
        total_loss = mse_loss + self.cfg.l1_coeff * l1_loss
        l0 = (features_full > 0).float().sum(dim=-1).mean()

        loss_dict["mse_loss"] = mse_loss
        loss_dict["l1_loss"] = l1_loss
        loss_dict["total_loss"] = total_loss
        loss_dict["l0"] = l0

        return x_hat_full, features_full, loss_dict

    @torch.no_grad()
    def get_feature_importance(self) -> Tensor:
        """Get importance ranking of features based on nested ordering.

        Features appearing in earlier nested levels are more important.

        Returns:
            (d_sae,) tensor where lower values = more important.
        """
        importance = torch.full(
            (self.cfg.d_sae,), float("inf"), device=self.W_enc.device,
        )
        for rank, size in enumerate(self.nested_sizes):
            for idx in range(size):
                importance[idx] = torch.minimum(
                    importance[idx],
                    torch.tensor(float(rank), device=importance.device),
                )
        return importance
