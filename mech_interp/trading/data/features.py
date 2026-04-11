"""Classical feature engineering for financial time series.

Provides standard technical features (returns, log returns, rolling
statistics) and utilities to convert raw price paths into supervised
learning datasets with sliding windows.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import Tensor


def compute_returns(prices: Tensor) -> Tensor:
    """Simple returns: r_t = (p_t - p_{t-1}) / p_{t-1}.

    Args:
        prices: (..., n_steps) price series.

    Returns:
        (..., n_steps - 1) returns.
    """
    return (prices[..., 1:] - prices[..., :-1]) / prices[..., :-1].clamp(min=1e-8)


def compute_log_returns(prices: Tensor) -> Tensor:
    """Log returns: r_t = log(p_t / p_{t-1}).

    Args:
        prices: (..., n_steps) price series.

    Returns:
        (..., n_steps - 1) log returns.
    """
    return torch.log(prices[..., 1:] / prices[..., :-1].clamp(min=1e-8))


def rolling_features(
    series: Tensor,
    window: int,
) -> Tensor:
    """Compute rolling mean, std, min, max over a window.

    Args:
        series: (n_steps,) time series.
        window: Rolling window size.

    Returns:
        (n_steps - window + 1, 4) tensor with
        columns [mean, std, min, max].
    """
    n = series.size(0)
    if n < window:
        return torch.zeros(0, 4)

    means = torch.zeros(n - window + 1)
    stds = torch.zeros(n - window + 1)
    mins = torch.zeros(n - window + 1)
    maxs = torch.zeros(n - window + 1)

    for i in range(n - window + 1):
        w = series[i : i + window]
        means[i] = w.mean()
        stds[i] = w.std()
        mins[i] = w.min()
        maxs[i] = w.max()

    return torch.stack([means, stds, mins, maxs], dim=-1)


def create_supervised_dataset(
    series: Tensor,
    lookback: int,
    horizon: int = 1,
) -> Tuple[Tensor, Tensor]:
    """Build a supervised (X, y) dataset with sliding windows.

    Args:
        series: (n_steps,) time series.
        lookback: Number of past observations to include in each X.
        horizon: Number of steps ahead for the target.

    Returns:
        Tuple of (X, y):
            X: (n_samples, lookback) input windows
            y: (n_samples,) future values at lookback + horizon
    """
    n = series.size(0)
    n_samples = n - lookback - horizon + 1
    if n_samples <= 0:
        return torch.zeros(0, lookback), torch.zeros(0)

    X = torch.zeros(n_samples, lookback)
    y = torch.zeros(n_samples)
    for i in range(n_samples):
        X[i] = series[i : i + lookback]
        y[i] = series[i + lookback + horizon - 1]
    return X, y
