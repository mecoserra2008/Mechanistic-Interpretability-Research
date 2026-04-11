"""Stochastic process simulators for synthetic financial data.

Provides differentiable, reproducible generators for common stochastic
processes used in quantitative finance:

- **Geometric Brownian Motion (GBM)**: classical Black-Scholes model
- **Ornstein-Uhlenbeck (OU)**: mean-reverting process
- **Heston**: stochastic volatility
- **Merton jump-diffusion**: GBM with Poisson jumps (fat tails)
- **Regime-switching**: hidden Markov switching between sub-processes

These are deterministic given a random seed, so they work well for
reproducible experiments and benchmarking.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
from torch import Tensor


def geometric_brownian_motion(
    n_steps: int,
    n_paths: int = 1,
    mu: float = 0.05,
    sigma: float = 0.2,
    dt: float = 1.0 / 252,
    s0: float = 100.0,
    seed: Optional[int] = None,
) -> Tensor:
    """Simulate paths of Geometric Brownian Motion.

    dS = mu S dt + sigma S dW

    Args:
        n_steps: Number of time steps per path.
        n_paths: Number of parallel paths.
        mu: Drift (annualized).
        sigma: Volatility (annualized).
        dt: Time step size.
        s0: Initial price.
        seed: Optional random seed.

    Returns:
        (n_paths, n_steps) price paths.
    """
    if seed is not None:
        torch.manual_seed(seed)
    dw = torch.randn(n_paths, n_steps) * math.sqrt(dt)
    increments = (mu - 0.5 * sigma * sigma) * dt + sigma * dw
    log_prices = torch.log(torch.tensor(s0)) + increments.cumsum(dim=-1)
    return log_prices.exp()


def ornstein_uhlenbeck(
    n_steps: int,
    n_paths: int = 1,
    theta: float = 1.0,
    mu: float = 0.0,
    sigma: float = 0.1,
    dt: float = 1.0 / 252,
    x0: float = 0.0,
    seed: Optional[int] = None,
) -> Tensor:
    """Simulate paths of the Ornstein-Uhlenbeck process.

    dX = theta (mu - X) dt + sigma dW

    Args:
        n_steps: Number of time steps.
        n_paths: Number of parallel paths.
        theta: Mean-reversion speed.
        mu: Long-term mean.
        sigma: Volatility.
        dt: Time step.
        x0: Initial value.
        seed: Optional seed.

    Returns:
        (n_paths, n_steps) OU paths.
    """
    if seed is not None:
        torch.manual_seed(seed)
    x = torch.full((n_paths,), x0)
    paths = torch.zeros(n_paths, n_steps)
    for t in range(n_steps):
        dw = torch.randn(n_paths) * math.sqrt(dt)
        x = x + theta * (mu - x) * dt + sigma * dw
        paths[:, t] = x
    return paths


def heston_process(
    n_steps: int,
    n_paths: int = 1,
    mu: float = 0.05,
    kappa: float = 2.0,
    theta: float = 0.04,
    xi: float = 0.3,
    rho: float = -0.7,
    v0: float = 0.04,
    s0: float = 100.0,
    dt: float = 1.0 / 252,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Simulate paths of the Heston stochastic volatility model.

    dS = mu S dt + sqrt(V) S dW_S
    dV = kappa (theta - V) dt + xi sqrt(V) dW_V
    corr(dW_S, dW_V) = rho

    Args:
        n_steps: Number of time steps.
        n_paths: Number of paths.
        mu: Drift of the price.
        kappa: Mean-reversion speed of variance.
        theta: Long-term variance.
        xi: Volatility of volatility.
        rho: Correlation between price and variance Brownian motions.
        v0: Initial variance.
        s0: Initial price.
        dt: Time step.
        seed: Optional seed.

    Returns:
        Tuple of (prices, variances), each (n_paths, n_steps).
    """
    if seed is not None:
        torch.manual_seed(seed)

    prices = torch.zeros(n_paths, n_steps)
    variances = torch.zeros(n_paths, n_steps)
    s = torch.full((n_paths,), s0)
    v = torch.full((n_paths,), v0)

    for t in range(n_steps):
        z1 = torch.randn(n_paths)
        z2_ind = torch.randn(n_paths)
        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * z2_ind

        v_clip = v.clamp(min=1e-8)
        sqrt_v = v_clip.sqrt()

        s = s + mu * s * dt + sqrt_v * s * math.sqrt(dt) * z1
        v = v + kappa * (theta - v_clip) * dt + xi * sqrt_v * math.sqrt(dt) * z2
        v = v.clamp(min=0.0)

        prices[:, t] = s
        variances[:, t] = v

    return prices, variances


def merton_jump_diffusion(
    n_steps: int,
    n_paths: int = 1,
    mu: float = 0.05,
    sigma: float = 0.2,
    lambda_j: float = 1.0,
    mu_j: float = -0.05,
    sigma_j: float = 0.1,
    s0: float = 100.0,
    dt: float = 1.0 / 252,
    seed: Optional[int] = None,
) -> Tensor:
    """Merton's jump-diffusion process (GBM with Poisson jumps).

    Adds occasional large moves to GBM -> realistic fat tails.

    Args:
        n_steps: Number of time steps.
        n_paths: Number of paths.
        mu: Drift.
        sigma: Diffusive volatility.
        lambda_j: Jump intensity (jumps per year).
        mu_j: Mean log-jump size.
        sigma_j: Std of log-jump size.
        s0: Initial price.
        dt: Time step.
        seed: Optional seed.

    Returns:
        (n_paths, n_steps) price paths.
    """
    if seed is not None:
        torch.manual_seed(seed)

    dw = torch.randn(n_paths, n_steps) * math.sqrt(dt)
    diffusion = (mu - 0.5 * sigma * sigma) * dt + sigma * dw

    # Jumps: Poisson number per step, log-normal size
    jump_counts = torch.poisson(
        torch.full((n_paths, n_steps), lambda_j * dt),
    )
    jump_sizes = torch.randn(n_paths, n_steps) * sigma_j + mu_j
    jumps = jump_counts * jump_sizes

    log_prices = torch.log(torch.tensor(s0)) + (diffusion + jumps).cumsum(dim=-1)
    return log_prices.exp()


def regime_switching_process(
    n_steps: int,
    n_paths: int = 1,
    regimes: Optional[List[dict]] = None,
    transition_matrix: Optional[Tensor] = None,
    initial_regime: int = 0,
    s0: float = 100.0,
    dt: float = 1.0 / 252,
    seed: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Regime-switching GBM with a hidden Markov chain.

    Args:
        n_steps: Number of time steps.
        n_paths: Number of paths.
        regimes: List of dicts with 'mu' and 'sigma' for each regime.
            Defaults to two regimes (bull and bear).
        transition_matrix: (n_regimes, n_regimes) transition probabilities.
            Defaults to sticky regimes.
        initial_regime: Starting regime.
        s0: Initial price.
        dt: Time step.
        seed: Optional seed.

    Returns:
        Tuple of (prices, regime_labels):
            - prices: (n_paths, n_steps) price paths
            - regime_labels: (n_paths, n_steps) integer regime labels
    """
    if seed is not None:
        torch.manual_seed(seed)

    if regimes is None:
        regimes = [
            {"mu": 0.1, "sigma": 0.15},   # bull
            {"mu": -0.05, "sigma": 0.35}, # bear
        ]
    n_regimes = len(regimes)

    if transition_matrix is None:
        stay = 0.98
        leave = (1.0 - stay) / max(n_regimes - 1, 1)
        transition_matrix = torch.full((n_regimes, n_regimes), leave)
        for i in range(n_regimes):
            transition_matrix[i, i] = stay

    prices = torch.full((n_paths, n_steps), s0)
    regime_labels = torch.zeros(n_paths, n_steps, dtype=torch.long)

    current_regime = torch.full((n_paths,), initial_regime, dtype=torch.long)
    log_s = torch.full((n_paths,), math.log(s0))

    for t in range(n_steps):
        # Transition
        if t > 0:
            new_regime = torch.zeros_like(current_regime)
            for p in range(n_paths):
                probs = transition_matrix[current_regime[p]]
                new_regime[p] = torch.multinomial(probs, num_samples=1)
            current_regime = new_regime

        # Step each path according to its current regime
        for p in range(n_paths):
            r = current_regime[p].item()
            mu = regimes[r]["mu"]
            sigma = regimes[r]["sigma"]
            z = torch.randn(1).item()
            increment = (mu - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z
            log_s[p] = log_s[p] + increment

        prices[:, t] = log_s.exp()
        regime_labels[:, t] = current_regime

    return prices, regime_labels
