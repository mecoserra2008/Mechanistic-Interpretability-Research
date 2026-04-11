"""Kolmogorov-Arnold Networks (KAN).

KANs replace fixed activation functions on nodes with *learnable
activation functions on edges*, parameterized by B-splines. This yields
three properties that are extremely useful for trading:

1. **Better extrapolation**: splines interpolate locally, so predictions
   don't explode on out-of-distribution inputs the way ReLU MLPs do.
2. **Better sample efficiency**: smooth priors on activations help the
   model generalize from small datasets -- critical in finance.
3. **Interpretability via symbolic regression**: learned spline
   activations can often be distilled into closed-form expressions
   (e.g., linear combinations of sin, exp, polynomials).

Architecture:
    For each edge (i, j), the activation is a linear combination of
    B-spline basis functions plus a skip term (usually silu):
        f_ij(x) = w_b_ij * silu(x) + w_s_ij * sum_k c_k_ij * B_k(x)

    A KAN layer computes:
        y_j = sum_i f_ij(x_i)

    Multi-layer KANs stack these layers.

Reference:
    Liu et al., "KAN: Kolmogorov-Arnold Networks" (MIT, 2024)
    https://arxiv.org/abs/2404.19756
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class KANConfig:
    """Configuration for a Kolmogorov-Arnold Network.

    Attributes:
        layers: Width of each layer (including input and output).
            e.g., [4, 8, 4, 1] is a 3-layer KAN.
        grid_size: Number of grid points for each spline.
        spline_order: B-spline degree (typically 3).
        scale_noise: Scale of initial noise for spline coefficients.
        scale_base: Scale of the base (silu) weight.
        scale_spline: Scale of the spline weight.
        grid_range: (low, high) range covered by the grid.
    """

    layers: Tuple[int, ...] = (4, 8, 1)
    grid_size: int = 5
    spline_order: int = 3
    scale_noise: float = 0.1
    scale_base: float = 1.0
    scale_spline: float = 1.0
    grid_range: Tuple[float, float] = (-1.0, 1.0)


class KANLayer(nn.Module):
    """A single KAN layer with learnable B-spline edge activations.

    Each output feature is a sum over input features of a univariate
    function (B-spline + silu skip).

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        grid_size: Number of grid intervals.
        spline_order: B-spline degree.
        scale_noise: Initial noise scale.
        scale_base: Base-weight scale.
        scale_spline: Spline-weight scale.
        grid_range: Grid support range.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        grid_range: Tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_base = scale_base
        self.scale_spline = scale_spline

        # Grid: extended by spline_order on each side for boundary support
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(
            -spline_order, grid_size + spline_order + 1, dtype=torch.float32,
        ) * h + grid_range[0]
        self.register_buffer("grid", grid.unsqueeze(0).expand(in_features, -1))

        # Base weight (skip connection via silu)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        # Spline weight: (out_features, in_features, n_basis)
        n_basis = grid_size + spline_order
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, n_basis)
        )

        self._init_weights(scale_noise)

    def _init_weights(self, scale_noise: float) -> None:
        nn.init.kaiming_uniform_(
            self.base_weight, a=math.sqrt(5) * self.scale_base,
        )
        with torch.no_grad():
            # Small random initialization for spline coefficients.
            # Matches shape (out_features, in_features, n_basis).
            nn.init.normal_(self.spline_weight, mean=0.0, std=scale_noise)
            self.spline_weight.data.mul_(self.scale_spline)

    def _b_splines(self, x: Tensor) -> Tensor:
        """Compute B-spline basis values at x.

        Args:
            x: (batch, in_features) input.

        Returns:
            (batch, in_features, n_basis) B-spline basis values.
        """
        # x shape: (batch, in_features)
        x = x.unsqueeze(-1)  # (batch, in_features, 1)
        grid = self.grid  # (in_features, grid_size + 2*order + 1)

        # Order-0 B-splines
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)

        # Recursive de Boor formula
        for k in range(1, self.spline_order + 1):
            left_denom = grid[:, k:-1] - grid[:, : -(k + 1)]
            right_denom = grid[:, k + 1:] - grid[:, 1:-k]
            left = (x - grid[:, : -(k + 1)]) / (left_denom + 1e-8)
            right = (grid[:, k + 1:] - x) / (right_denom + 1e-8)
            bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]

        return bases  # (batch, in_features, grid_size + spline_order)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of a KAN layer.

        Args:
            x: (batch, in_features) input.

        Returns:
            (batch, out_features) output.
        """
        original_shape = x.shape
        if x.dim() > 2:
            x = x.reshape(-1, self.in_features)

        # Base (silu skip) term: (batch, out_features)
        base_output = F.silu(x) @ self.base_weight.T

        # Spline term: evaluate basis then contract with weights
        bases = self._b_splines(x)  # (batch, in_features, n_basis)
        # Reshape: (batch, in_features * n_basis)
        n_basis = bases.size(-1)
        bases_flat = bases.reshape(bases.size(0), self.in_features * n_basis)
        # Weight reshape: (out_features, in_features * n_basis)
        w = self.spline_weight.reshape(self.out_features, -1)
        spline_output = bases_flat @ w.T

        output = base_output + spline_output

        if len(original_shape) > 2:
            output = output.reshape(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def get_edge_function(
        self, in_idx: int, out_idx: int, n_points: int = 100,
    ) -> Tuple[Tensor, Tensor]:
        """Sample the learned edge function f(in_idx, out_idx).

        Used for symbolic regression / interpretability: extracts the
        univariate function that this edge implements.

        Args:
            in_idx: Input feature index.
            out_idx: Output feature index.
            n_points: Number of sample points.

        Returns:
            Tuple of (x_values, y_values), each of shape (n_points,).
        """
        low = self.grid[in_idx, self.spline_order].item()
        high = self.grid[in_idx, -self.spline_order - 1].item()
        x = torch.linspace(low, high, n_points)

        # Evaluate single-input column
        dummy_x = torch.zeros(n_points, self.in_features)
        dummy_x[:, in_idx] = x
        bases = self._b_splines(dummy_x)  # (n_points, in_features, n_basis)
        spline_val = (
            bases[:, in_idx, :] @ self.spline_weight[out_idx, in_idx]
        )
        base_val = F.silu(x) * self.base_weight[out_idx, in_idx]
        return x, base_val + spline_val


class KAN(nn.Module):
    """Multi-layer Kolmogorov-Arnold Network.

    Args:
        cfg: KANConfig.
    """

    def __init__(self, cfg: KANConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([
            KANLayer(
                in_features=cfg.layers[i],
                out_features=cfg.layers[i + 1],
                grid_size=cfg.grid_size,
                spline_order=cfg.spline_order,
                scale_noise=cfg.scale_noise,
                scale_base=cfg.scale_base,
                scale_spline=cfg.scale_spline,
                grid_range=cfg.grid_range,
            )
            for i in range(len(cfg.layers) - 1)
        ])

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through all KAN layers."""
        for layer in self.layers:
            x = layer(x)
        return x

    def regularization_loss(
        self, regularize_activation: float = 1.0, regularize_entropy: float = 1.0,
    ) -> Tensor:
        """L1 + entropy regularization on spline coefficients.

        Encourages sparse, interpretable splines (many edges pruned,
        remaining edges implement simple functions).

        Args:
            regularize_activation: L1 weight.
            regularize_entropy: Entropy weight.

        Returns:
            Scalar regularization loss.
        """
        reg_l1 = torch.tensor(0.0)
        reg_entropy = torch.tensor(0.0)
        for layer in self.layers:
            abs_w = layer.spline_weight.abs().mean(dim=-1)  # (out, in)
            reg_l1 = reg_l1 + abs_w.sum()
            # Entropy of normalized abs weights
            p = abs_w / (abs_w.sum() + 1e-8)
            reg_entropy = reg_entropy - (p * (p + 1e-10).log()).sum()
        return regularize_activation * reg_l1 + regularize_entropy * reg_entropy
