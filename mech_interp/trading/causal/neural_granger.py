"""Neural Granger Causality for multivariate time series.

Granger causality tests whether past values of X_j help predict X_i
beyond what past values of X_i alone provide. The neural version
(Tank et al.) uses component-wise MLPs with a group-lasso penalty on
the input-to-first-layer weights: if the penalty drives the weights
for variable j to zero, then j does not Granger-cause i.

The output is a causal graph over the multivariate time series,
which is essential for:
- Identifying which markets influence which
- Pruning spurious correlations before building predictive models
- Detecting lead-lag relationships

Reference:
    Tank et al., "Neural Granger Causality" (TPAMI 2022)
    https://arxiv.org/abs/1802.05842
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class GrangerConfig:
    """Configuration for Neural Granger Causality.

    Attributes:
        n_variables: Number of time series variables.
        lag: Number of past time steps to use.
        hidden_size: Hidden dimension per component network.
        depth: Depth of each component network.
        group_lasso_weight: Group lasso regularization strength.
    """

    n_variables: int = 4
    lag: int = 5
    hidden_size: int = 32
    depth: int = 2
    group_lasso_weight: float = 0.1


@dataclass
class CausalGraph:
    """A discovered Granger causal graph.

    Attributes:
        adjacency: (n_variables, n_variables) boolean matrix where
            entry (i, j) = True means j Granger-causes i.
        importance: (n_variables, n_variables) continuous importance
            scores.
        variable_names: Optional identifiers.
    """

    adjacency: Tensor
    importance: Tensor
    variable_names: Optional[List[str]] = None

    def get_parents(self, var_idx: int) -> List[int]:
        """Return the list of variables that Granger-cause var_idx."""
        return torch.where(self.adjacency[var_idx])[0].tolist()

    def n_edges(self) -> int:
        return int(self.adjacency.sum().item())


class _ComponentMLP(nn.Module):
    """MLP that takes a lagged window of all variables and predicts one target."""

    def __init__(
        self, n_vars: int, lag: int, hidden: int, depth: int,
    ) -> None:
        super().__init__()
        in_dim = n_vars * lag
        layers: List[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)
        self.n_vars = n_vars
        self.lag = lag

    def first_layer_weight(self) -> Tensor:
        """Return the weight of the first linear layer."""
        return self.net[0].weight  # (hidden, n_vars * lag)

    def forward(self, x_window: Tensor) -> Tensor:
        """Predict the target from a lagged window.

        Args:
            x_window: (batch, n_vars, lag) windowed input.

        Returns:
            (batch, 1) prediction.
        """
        batch = x_window.size(0)
        flat = x_window.reshape(batch, -1)
        return self.net(flat)


class NeuralGrangerCausality(nn.Module):
    """Neural Granger causality model with group-lasso regularization.

    Trains one component MLP per variable. The group lasso is applied
    to the first-layer weights grouped by input variable: if variable
    j's group norm becomes zero, j does not Granger-cause the target.

    Args:
        cfg: GrangerConfig.
    """

    def __init__(self, cfg: GrangerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.components = nn.ModuleList([
            _ComponentMLP(cfg.n_variables, cfg.lag, cfg.hidden_size, cfg.depth)
            for _ in range(cfg.n_variables)
        ])

    def forward(self, x_window: Tensor) -> Tensor:
        """Predict all variables from a lagged window.

        Args:
            x_window: (batch, n_vars, lag) past values.

        Returns:
            (batch, n_vars) one-step-ahead predictions.
        """
        preds = torch.stack(
            [comp(x_window).squeeze(-1) for comp in self.components],
            dim=-1,
        )
        return preds

    def compute_loss(
        self,
        x_window: Tensor,
        y_next: Tensor,
    ) -> Tensor:
        """Prediction loss + group lasso penalty.

        Args:
            x_window: (batch, n_vars, lag) past.
            y_next: (batch, n_vars) next-step targets.

        Returns:
            Scalar loss.
        """
        preds = self(x_window)
        mse = F.mse_loss(preds, y_next)

        # Group lasso: for each component, group first-layer weights
        # by input variable and penalize their L2 norm.
        penalty = torch.zeros(1, device=x_window.device)
        for comp in self.components:
            W = comp.first_layer_weight()  # (hidden, n_vars * lag)
            W_reshaped = W.reshape(
                W.size(0), self.cfg.n_variables, self.cfg.lag,
            )
            # Norm per (target_component, input_variable)
            group_norms = W_reshaped.pow(2).sum(dim=(0, 2)).sqrt()
            penalty = penalty + group_norms.sum()

        return mse + self.cfg.group_lasso_weight * penalty.squeeze()

    @torch.no_grad()
    def discover_graph(
        self,
        importance_threshold: float = 0.1,
    ) -> CausalGraph:
        """Extract the causal graph from the trained model.

        For each target component i and input variable j, computes the
        L2 norm of the corresponding group of first-layer weights. An
        edge j -> i is added if this norm exceeds the threshold.

        Args:
            importance_threshold: Minimum group norm to count as edge.

        Returns:
            CausalGraph.
        """
        n = self.cfg.n_variables
        importance = torch.zeros(n, n)
        for i, comp in enumerate(self.components):
            W = comp.first_layer_weight()
            W_reshaped = W.reshape(W.size(0), n, self.cfg.lag)
            for j in range(n):
                importance[i, j] = W_reshaped[:, j, :].pow(2).sum().sqrt()

        adjacency = importance > importance_threshold
        return CausalGraph(adjacency=adjacency, importance=importance)
