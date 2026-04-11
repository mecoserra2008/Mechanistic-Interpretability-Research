"""Standard trading performance metrics.

All metrics take a tensor of per-period returns as input. They are
designed to work with any periodicity (daily, hourly, etc.) by
accepting a `periods_per_year` argument for annualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import math

import torch
from torch import Tensor


@dataclass
class TradingMetrics:
    """Full set of trading performance metrics.

    Attributes:
        sharpe: Annualized Sharpe ratio.
        sortino: Annualized Sortino ratio.
        calmar: Annualized Calmar ratio.
        max_drawdown: Maximum peak-to-trough drawdown.
        cagr: Compound annual growth rate.
        volatility: Annualized standard deviation.
        mean_return: Mean period return.
        skew: Return distribution skewness.
        kurt: Return distribution (excess) kurtosis.
        n_periods: Number of return periods.
    """

    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    cagr: float
    volatility: float
    mean_return: float
    skew: float
    kurt: float
    n_periods: int


def sharpe_ratio(
    returns: Tensor,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> float:
    """Annualized Sharpe ratio.

    Args:
        returns: (n,) per-period returns.
        periods_per_year: Annualization factor.
        risk_free: Annualized risk-free rate.

    Returns:
        Annualized Sharpe ratio.
    """
    if returns.numel() < 2:
        return 0.0
    rf_period = risk_free / periods_per_year
    excess = returns - rf_period
    mean = excess.mean().item()
    std = excess.std(unbiased=False).item()
    if std < 1e-12:
        return 0.0
    return mean / std * math.sqrt(periods_per_year)


def sortino_ratio(
    returns: Tensor,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> float:
    """Annualized Sortino ratio (downside risk only)."""
    if returns.numel() < 2:
        return 0.0
    rf_period = risk_free / periods_per_year
    excess = returns - rf_period
    mean = excess.mean().item()
    downside = excess[excess < 0]
    if downside.numel() < 1:
        return float("inf") if mean > 0 else 0.0
    downside_std = downside.std(unbiased=False).item()
    if downside_std < 1e-12:
        return 0.0
    return mean / downside_std * math.sqrt(periods_per_year)


def max_drawdown(returns: Tensor) -> float:
    """Maximum drawdown (peak-to-trough) of the equity curve.

    Args:
        returns: (n,) per-period returns.

    Returns:
        Max drawdown as a positive fraction (e.g., 0.25 = 25% drawdown).
    """
    if returns.numel() == 0:
        return 0.0
    equity = (1.0 + returns).cumprod(dim=0)
    running_max = torch.cummax(equity, dim=0).values
    drawdowns = (equity - running_max) / running_max
    return -drawdowns.min().item()


def calmar_ratio(
    returns: Tensor,
    periods_per_year: int = 252,
) -> float:
    """Calmar ratio = CAGR / |max drawdown|."""
    mdd = max_drawdown(returns)
    if mdd < 1e-12:
        return 0.0
    return cagr(returns, periods_per_year) / mdd


def cagr(
    returns: Tensor,
    periods_per_year: int = 252,
) -> float:
    """Compound annual growth rate."""
    if returns.numel() == 0:
        return 0.0
    equity = (1.0 + returns).prod().item()
    years = returns.numel() / periods_per_year
    if years < 1e-12 or equity <= 0:
        return 0.0
    return equity ** (1.0 / years) - 1.0


def trading_metrics(
    returns: Tensor,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> TradingMetrics:
    """Compute all trading metrics in one call.

    Args:
        returns: (n,) per-period returns.
        periods_per_year: Annualization factor.
        risk_free: Risk-free rate.

    Returns:
        TradingMetrics with all performance figures.
    """
    n = returns.numel()
    if n == 0:
        return TradingMetrics(
            sharpe=0.0, sortino=0.0, calmar=0.0,
            max_drawdown=0.0, cagr=0.0, volatility=0.0,
            mean_return=0.0, skew=0.0, kurt=0.0, n_periods=0,
        )

    mean = returns.mean().item()
    std = returns.std(unbiased=False).item()
    vol = std * math.sqrt(periods_per_year)

    # Skewness and kurtosis
    centered = returns - mean
    variance = centered.pow(2).mean().item() + 1e-12
    skew = (centered.pow(3).mean() / (variance ** 1.5)).item()
    kurt = (centered.pow(4).mean() / (variance ** 2)).item() - 3.0

    return TradingMetrics(
        sharpe=sharpe_ratio(returns, periods_per_year, risk_free),
        sortino=sortino_ratio(returns, periods_per_year, risk_free),
        calmar=calmar_ratio(returns, periods_per_year),
        max_drawdown=max_drawdown(returns),
        cagr=cagr(returns, periods_per_year),
        volatility=vol,
        mean_return=mean,
        skew=skew,
        kurt=kurt,
        n_periods=n,
    )
