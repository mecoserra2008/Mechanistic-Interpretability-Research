"""Regime-switching dataset generators for IRM and regime MoE.

Produces training datasets with clearly-defined regime labels, so that
you can train regime-invariant models (IRM), regime-switching MoEs,
and test causal feature selection across regimes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.trading.data.processes import (
    regime_switching_process,
)


@dataclass
class RegimeDataset:
    """A dataset split by regime labels.

    Attributes:
        x: (n, input_size) features.
        y: (n, output_size) targets.
        regime_labels: (n,) integer regime labels.
        n_regimes: Total number of regimes.
    """

    x: Tensor
    y: Tensor
    regime_labels: Tensor
    n_regimes: int

    def filter_by_regime(self, regime: int) -> Tuple[Tensor, Tensor]:
        """Extract the subset belonging to a specific regime."""
        mask = self.regime_labels == regime
        return self.x[mask], self.y[mask]


def generate_regime_environments(
    n_steps: int = 500,
    n_paths: int = 32,
    lookback: int = 10,
    regimes: Optional[List[dict]] = None,
    seed: Optional[int] = None,
) -> RegimeDataset:
    """Generate a supervised dataset from a regime-switching process.

    Each sample is a (lookback, 1) window of past log-returns with a
    target of the next return. Regime labels are carried through.

    Args:
        n_steps: Number of time steps per path.
        n_paths: Number of independent paths.
        lookback: Number of past steps to use as features.
        regimes: Regime specification (defaults to bull/bear).
        seed: Optional random seed.

    Returns:
        RegimeDataset.
    """
    if regimes is None:
        regimes = [
            {"mu": 0.12, "sigma": 0.15},
            {"mu": -0.08, "sigma": 0.30},
            {"mu": 0.00, "sigma": 0.08},
        ]
    n_regimes = len(regimes)

    prices, labels = regime_switching_process(
        n_steps=n_steps,
        n_paths=n_paths,
        regimes=regimes,
        seed=seed,
    )

    # Compute log returns and windowize
    log_returns = torch.log(
        prices[:, 1:] / prices[:, :-1].clamp(min=1e-8)
    )  # (n_paths, n_steps - 1)
    labels = labels[:, 1:]  # align with returns

    n_samples_per_path = log_returns.size(1) - lookback
    if n_samples_per_path <= 0:
        return RegimeDataset(
            x=torch.zeros(0, lookback),
            y=torch.zeros(0, 1),
            regime_labels=torch.zeros(0, dtype=torch.long),
            n_regimes=n_regimes,
        )

    xs: List[Tensor] = []
    ys: List[Tensor] = []
    regs: List[Tensor] = []
    for p in range(n_paths):
        for t in range(n_samples_per_path):
            xs.append(log_returns[p, t : t + lookback])
            ys.append(log_returns[p, t + lookback].unsqueeze(0))
            regs.append(labels[p, t + lookback].unsqueeze(0))

    x = torch.stack(xs, dim=0)
    y = torch.stack(ys, dim=0)
    reg = torch.cat(regs, dim=0).long()

    return RegimeDataset(
        x=x, y=y, regime_labels=reg, n_regimes=n_regimes,
    )
