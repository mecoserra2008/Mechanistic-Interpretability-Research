"""Deflated Sharpe Ratio and Probabilistic Sharpe Ratio.

The standard Sharpe ratio is biased upward when:
1. Returns are non-normal (fat tails, skew)
2. You've tested multiple strategies and selected the best

Bailey & Lopez de Prado's **Deflated Sharpe Ratio (DSR)** corrects for
both of these issues, producing a statistically-honest performance
metric.

**Probabilistic Sharpe Ratio (PSR)** is the probability that the true
Sharpe exceeds a benchmark, given the observed returns and their
higher moments.

Reference:
    Bailey & Lopez de Prado, "The Sharpe Ratio Efficient Frontier"
    (2012) and "The Deflated Sharpe Ratio" (2014)
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import math

import torch
from torch import Tensor


@dataclass
class DeflatedSharpeReport:
    """Result of the deflated Sharpe ratio computation.

    Attributes:
        observed_sharpe: Raw in-sample Sharpe ratio.
        deflated_sharpe: Skew- and multiple-testing-corrected Sharpe.
        psr: Probabilistic Sharpe Ratio (probability the true SR > 0).
        skewness: Return skewness used in the correction.
        kurtosis: Return excess kurtosis used in the correction.
        n_trials: Effective number of strategy trials.
    """

    observed_sharpe: float
    deflated_sharpe: float
    psr: float
    skewness: float
    kurtosis: float
    n_trials: int = 1


def _standard_normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2)))


def _standard_normal_ppf(p: float) -> float:
    """Inverse standard normal CDF via rational approximation."""
    p = max(min(p, 1 - 1e-10), 1e-10)
    # Beasley-Springer-Moro approximation
    a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
         1.383577518672690e2, -3.066479806614716e1, 2.506628277459239]
    b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
         6.680131188771972e1, -1.328068155288572e1]
    c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783]
    d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996,
         3.754408661907416]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (
        (
            ((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]
        ) * q
        / ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


def probabilistic_sharpe_ratio(
    returns: Tensor,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Probability that the true Sharpe exceeds a benchmark.

    Args:
        returns: (n,) per-period returns.
        benchmark_sharpe: Benchmark Sharpe (per-period, not annualized).

    Returns:
        P(true_sharpe > benchmark | observed returns).
    """
    n = returns.numel()
    if n < 4:
        return 0.5

    mean = returns.mean().item()
    std = returns.std(unbiased=False).item() + 1e-12
    sr = mean / std

    # Skewness and kurtosis
    centered = returns - mean
    var = centered.pow(2).mean().item() + 1e-12
    skew = (centered.pow(3).mean() / (var ** 1.5)).item()
    kurt = (centered.pow(4).mean() / (var ** 2)).item() - 3.0

    # PSR formula (Bailey & Lopez de Prado 2012)
    numerator = (sr - benchmark_sharpe) * math.sqrt(n - 1)
    denominator = math.sqrt(1.0 - skew * sr + 0.25 * (kurt) * sr * sr)
    if denominator < 1e-12:
        return 0.5
    return _standard_normal_cdf(numerator / denominator)


def deflated_sharpe_ratio(
    returns: Tensor,
    n_trials: int = 1,
    expected_max_sharpe_across_trials: Optional[float] = None,
) -> DeflatedSharpeReport:
    """Compute the Deflated Sharpe Ratio.

    Deflates the observed Sharpe for:
    (a) non-normality (skew, kurtosis)
    (b) multiple-testing bias from selecting the best of N trials

    Args:
        returns: (n,) per-period returns of the selected strategy.
        n_trials: Number of strategies tried before selecting this one.
        expected_max_sharpe_across_trials: Optional expected maximum
            Sharpe across trials. If None, uses the standard
            extreme-value approximation.

    Returns:
        DeflatedSharpeReport.
    """
    n = returns.numel()
    mean = returns.mean().item()
    std = returns.std(unbiased=False).item() + 1e-12
    observed_sharpe = mean / std

    # Skewness and kurtosis
    centered = returns - mean
    var = centered.pow(2).mean().item() + 1e-12
    skew = (centered.pow(3).mean() / (var ** 1.5)).item()
    kurt = (centered.pow(4).mean() / (var ** 2)).item() - 3.0

    # Expected maximum Sharpe across trials via extreme-value theory
    if expected_max_sharpe_across_trials is None:
        euler_mascheroni = 0.5772156649
        n_trials_eff = max(n_trials, 2)
        emax = (
            (1 - euler_mascheroni)
            * _standard_normal_ppf(1.0 - 1.0 / n_trials_eff)
            + euler_mascheroni
            * _standard_normal_ppf(1.0 - 1.0 / (n_trials_eff * math.e))
        )
    else:
        emax = expected_max_sharpe_across_trials

    # Deflated PSR
    denom_squared = 1.0 - skew * observed_sharpe + 0.25 * kurt * observed_sharpe * observed_sharpe
    denom = math.sqrt(max(denom_squared, 1e-12))
    numerator = (observed_sharpe - emax) * math.sqrt(max(n - 1, 1))
    dsr = _standard_normal_cdf(numerator / denom)

    # Also compute plain PSR for reference
    psr = probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0)

    return DeflatedSharpeReport(
        observed_sharpe=observed_sharpe,
        deflated_sharpe=dsr,
        psr=psr,
        skewness=skew,
        kurtosis=kurt,
        n_trials=n_trials,
    )
