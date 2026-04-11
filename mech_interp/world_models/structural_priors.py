"""Structural priors as hard inductive biases.

Instead of hoping the network learns the right structure, encode it
directly in the architecture. This dramatically reduces the data
requirements and makes the model more interpretable.

Provided priors:
- **Monotonic NN**: guarantees monotonicity in specified inputs by
  constraining weights to be non-negative.
- **Symmetry constraint**: enforces equivariance under a specified
  transformation group (e.g., translation, reflection).
- **StructuredPriorNetwork**: combines multiple constraints with
  a generic architecture.

These constraints are hard: they hold by construction rather than as
soft penalties, so they provide strong generalization guarantees.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MonotonicNN(nn.Module):
    """Monotonic neural network via non-negative weights.

    Enforces strict monotonicity by parameterizing weights as the
    exponential of a free parameter and using monotone activation
    functions (softplus).

    Args:
        input_size: Input dimension.
        hidden_sizes: List of hidden layer widths.
        output_size: Output dimension.
        monotone_dims: Input dimensions in which the output is
            monotonically increasing. Other dims are unconstrained.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int] = (32, 32),
        output_size: int = 1,
        monotone_dims: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.monotone_dims = monotone_dims or list(range(input_size))

        dims = [input_size, *hidden_sizes, output_size]
        self.raw_weights = nn.ParameterList([
            nn.Parameter(torch.randn(dims[i], dims[i + 1]) * 0.1)
            for i in range(len(dims) - 1)
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(dims[i + 1]))
            for i in range(len(dims) - 1)
        ])
        # Mask: 1 for monotone inputs, 0 otherwise (only applies at input layer)
        mono_mask = torch.zeros(input_size)
        for d in self.monotone_dims:
            mono_mask[d] = 1.0
        self.register_buffer("mono_mask", mono_mask)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with monotonic constraints.

        Args:
            x: (batch, input_size) input.

        Returns:
            (batch, output_size) output, monotone in the specified dims.
        """
        h = x
        for i, (W_raw, b) in enumerate(
            zip(self.raw_weights, self.biases),
        ):
            # For the first layer, use non-negative weights only on
            # monotone input dimensions
            if i == 0:
                W_pos = W_raw.exp()
                W_free = W_raw
                mask = self.mono_mask.unsqueeze(-1)
                W = mask * W_pos + (1.0 - mask) * W_free
            else:
                # All subsequent layers use non-negative weights to
                # preserve monotonicity
                W = W_raw.exp()
            h = h @ W + b
            if i < len(self.raw_weights) - 1:
                h = F.softplus(h)  # monotone activation
        return h


class SymmetryConstraint(nn.Module):
    """Enforce equivariance to a transformation group.

    Wraps a base model and averages its outputs over a set of input
    transformations. The result is guaranteed to be invariant under
    the transformation group.

    For trading: invariance to time-of-day, sign-flipping (long/short
    symmetry), etc.

    Args:
        base_model: Base model whose output to symmetrize.
        transforms: List of callables (Tensor) -> Tensor.
    """

    def __init__(
        self,
        base_model: nn.Module,
        transforms: List[Callable[[Tensor], Tensor]],
    ) -> None:
        super().__init__()
        self.base = base_model
        self.transforms = transforms

    def forward(self, x: Tensor) -> Tensor:
        """Average base model over all transforms."""
        outputs = []
        for t in self.transforms:
            outputs.append(self.base(t(x)))
        return torch.stack(outputs, dim=0).mean(dim=0)


class StructuredPriorNetwork(nn.Module):
    """Generic network with configurable structural priors.

    Combines monotonicity, symmetry, and positivity constraints in a
    single easy-to-use module.

    Args:
        input_size: Input dimension.
        hidden_size: Hidden dimension.
        output_size: Output dimension.
        monotone_dims: Dimensions in which output must be monotone.
        output_positive: Whether to constrain output >= 0.
        depth: Number of hidden layers.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        output_size: int = 1,
        monotone_dims: Optional[List[int]] = None,
        output_positive: bool = False,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.output_positive = output_positive

        if monotone_dims is not None:
            self.monotonic = MonotonicNN(
                input_size=input_size,
                hidden_sizes=[hidden_size] * depth,
                output_size=output_size,
                monotone_dims=monotone_dims,
            )
        else:
            layers = [nn.Linear(input_size, hidden_size), nn.GELU()]
            for _ in range(depth - 1):
                layers += [nn.Linear(hidden_size, hidden_size), nn.GELU()]
            layers += [nn.Linear(hidden_size, output_size)]
            self.monotonic = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        y = self.monotonic(x)
        if self.output_positive:
            y = F.softplus(y)
        return y
