"""Physics-informed neural networks with no-arbitrage constraints.

Financial theory provides hard constraints that any correct pricing
model must satisfy:
1. **No arbitrage**: put-call parity, forward-spot relationships
2. **Monotonicity**: option prices monotone in strike, forward prices
   monotone in time
3. **Convexity**: option prices convex in strike
4. **Boundary conditions**: payoff at expiry, intrinsic value bounds

Physics-informed neural networks encode these constraints via
differentiable penalty terms, forcing the model to respect financial
theory even when the training data doesn't fully constrain it. This
dramatically reduces overfitting and improves extrapolation to
out-of-sample scenarios.

Reference:
    Raissi et al., "Physics-Informed Neural Networks" (JCP 2019)
    Horvath et al., "Deep Learning Volatility" (Quantitative Finance 2021)
    Ackerer et al., "Deep Smoothing of the Implied Volatility Surface"
    (NeurIPS 2020)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class PhysicsInformedConfig:
    """Configuration for a physics-informed trading NN.

    Attributes:
        input_size: Input feature dimension.
        hidden_size: Hidden dimension.
        output_size: Output dimension (typically 1 for price/volatility).
        depth: Network depth.
        monotonicity_weight: Weight on the monotonicity penalty.
        convexity_weight: Weight on the convexity penalty.
        boundary_weight: Weight on boundary-condition penalty.
    """

    input_size: int = 3
    hidden_size: int = 32
    output_size: int = 1
    depth: int = 3
    monotonicity_weight: float = 1.0
    convexity_weight: float = 1.0
    boundary_weight: float = 1.0


class NoArbitrageNN(nn.Module):
    """Neural network with embedded no-arbitrage constraints.

    The model outputs a non-negative scalar (e.g., option price or
    implied volatility). Loss terms enforce monotonicity and convexity
    in a specified input dimension.

    Args:
        cfg: PhysicsInformedConfig.
    """

    def __init__(self, cfg: PhysicsInformedConfig) -> None:
        super().__init__()
        self.cfg = cfg

        layers: List[nn.Module] = []
        prev = cfg.input_size
        for _ in range(cfg.depth):
            layers.append(nn.Linear(prev, cfg.hidden_size))
            layers.append(nn.Softplus())  # smooth, doubly-differentiable
            prev = cfg.hidden_size
        layers.append(nn.Linear(prev, cfg.output_size))
        layers.append(nn.Softplus())  # non-negative output
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: (batch, input_size) input.

        Returns:
            (batch, output_size) non-negative output.
        """
        return self.net(x)

    def monotonicity_loss(
        self,
        x: Tensor,
        dim: int = 0,
        direction: str = "increasing",
    ) -> Tensor:
        """Penalty encouraging monotonicity in a specific dimension.

        Computes the derivative of the output with respect to x[:, dim]
        and penalizes wrong-sign values.

        Args:
            x: (batch, input_size) input requiring gradient.
            dim: Input dimension to be monotone in.
            direction: "increasing" or "decreasing".

        Returns:
            Scalar monotonicity penalty.
        """
        x = x.detach().requires_grad_(True)
        y = self.net(x).sum()
        grad = torch.autograd.grad(y, x, create_graph=True)[0]
        dy_dx = grad[:, dim]
        if direction == "increasing":
            return F.relu(-dy_dx).pow(2).mean()
        return F.relu(dy_dx).pow(2).mean()

    def convexity_loss(
        self, x: Tensor, dim: int = 0,
    ) -> Tensor:
        """Penalty encouraging convexity in a specific dimension.

        Computes the second derivative and penalizes negative values.

        Args:
            x: (batch, input_size) input.
            dim: Dimension to be convex in.

        Returns:
            Scalar convexity penalty.
        """
        x = x.detach().requires_grad_(True)
        y = self.net(x).sum()
        grad = torch.autograd.grad(y, x, create_graph=True)[0]
        dy_dx = grad[:, dim].sum()
        grad2 = torch.autograd.grad(dy_dx, x, create_graph=True)[0]
        d2y_dx2 = grad2[:, dim]
        return F.relu(-d2y_dx2).pow(2).mean()

    def boundary_loss(
        self,
        boundary_inputs: Tensor,
        boundary_outputs: Tensor,
    ) -> Tensor:
        """Enforce output matches at specified boundary points.

        Args:
            boundary_inputs: (n_bound, input_size) boundary input points.
            boundary_outputs: (n_bound, output_size) expected values.

        Returns:
            Scalar MSE at boundary.
        """
        pred = self.net(boundary_inputs)
        return (pred - boundary_outputs).pow(2).mean()

    def compute_physics_loss(
        self,
        x: Tensor,
        boundary_x: Optional[Tensor] = None,
        boundary_y: Optional[Tensor] = None,
        monotone_dim: int = 0,
        monotone_direction: str = "increasing",
        convex_dim: int = 0,
    ) -> Tensor:
        """Combined physics-informed loss.

        Args:
            x: Interior collocation points.
            boundary_x: Optional boundary inputs.
            boundary_y: Optional boundary outputs.
            monotone_dim: Dimension to be monotone in.
            monotone_direction: "increasing" or "decreasing".
            convex_dim: Dimension to be convex in.

        Returns:
            Combined scalar loss.
        """
        loss = torch.zeros(1, device=x.device)
        loss = loss + self.cfg.monotonicity_weight * self.monotonicity_loss(
            x, dim=monotone_dim, direction=monotone_direction,
        )
        loss = loss + self.cfg.convexity_weight * self.convexity_loss(
            x, dim=convex_dim,
        )
        if boundary_x is not None and boundary_y is not None:
            loss = loss + self.cfg.boundary_weight * self.boundary_loss(
                boundary_x, boundary_y,
            )
        return loss.squeeze()
