"""Stationary bootstrap for dependent financial returns.

The standard i.i.d. bootstrap is invalid for serially correlated data
like financial returns. Politis & Romano's stationary bootstrap
resamples *blocks* of random length, preserving the local dependence
structure while still giving valid confidence intervals.

Reference:
    Politis & Romano, "The Stationary Bootstrap" (JASA 1994)
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import torch
from torch import Tensor


def stationary_bootstrap(
    data: Tensor,
    block_size: float = 10.0,
    n_samples: int = 1,
) -> Tensor:
    """Draw a stationary-bootstrap sample.

    Args:
        data: (n,) original time series.
        block_size: Expected block length (geometric distribution mean).
        n_samples: Number of resamples to draw.

    Returns:
        (n_samples, n) bootstrap samples.
    """
    n = data.size(0)
    if n == 0:
        return torch.zeros(n_samples, 0)
    p = 1.0 / max(block_size, 1.0)

    resamples = torch.zeros(n_samples, n)
    for s in range(n_samples):
        i = 0
        idx = torch.randint(0, n, (1,)).item()
        while i < n:
            resamples[s, i] = data[idx]
            if torch.rand(1).item() < p:
                idx = torch.randint(0, n, (1,)).item()
            else:
                idx = (idx + 1) % n
            i += 1
    return resamples


def block_bootstrap_ci(
    data: Tensor,
    statistic: Callable[[Tensor], float],
    block_size: float = 10.0,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Compute a (1 - alpha) bootstrap confidence interval.

    Args:
        data: (n,) original time series.
        statistic: Function returning a scalar statistic from the series.
        block_size: Expected bootstrap block length.
        n_bootstrap: Number of bootstrap samples.
        alpha: Significance level.

    Returns:
        Tuple of (lower, point_estimate, upper).
    """
    point = statistic(data)
    samples = stationary_bootstrap(data, block_size, n_bootstrap)
    stats = torch.tensor([statistic(samples[i]) for i in range(n_bootstrap)])
    lo = torch.quantile(stats, alpha / 2).item()
    hi = torch.quantile(stats, 1.0 - alpha / 2).item()
    return lo, point, hi
