"""Overfitting diagnostics for trading models.

Overfitting is the dominant failure mode in algorithmic trading. This
module provides several diagnostics that can flag overfitting *before*
a strategy is deployed:

1. **Train-test gap**: simple difference between in-sample and OOS loss.
2. **Learning curve analysis**: does performance saturate?
3. **Capacity vs. sample ratio**: Are we training a 1M-param model on
   1000 examples?
4. **Noise injection test**: if adding noise to features doesn't hurt
   performance, the model is probably relying on lucky patterns.
5. **Probability of backtest overfitting (PBO)**: Bailey, Borwein,
   Lopez de Prado, Zhu (2014) - the probability that the best in-sample
   strategy performs below median out-of-sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class OverfittingReport:
    """Multi-metric overfitting report.

    Attributes:
        train_loss: In-sample loss.
        test_loss: Out-of-sample loss.
        generalization_gap: test_loss - train_loss.
        noise_robustness: 1 - (noisy_loss - clean_loss) / clean_loss.
        capacity_ratio: n_parameters / n_training_samples.
        pbo: Probability of Backtest Overfitting.
        warning_level: 'low', 'medium', or 'high'.
    """

    train_loss: float
    test_loss: float
    generalization_gap: float
    noise_robustness: float
    capacity_ratio: float
    pbo: Optional[float] = None
    warning_level: str = "low"


class OverfittingDetector:
    """Diagnose overfitting in a trading model.

    Args:
        model: The trained model.
        loss_fn: Loss function for evaluation.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn

    @torch.no_grad()
    def diagnose(
        self,
        x_train: Tensor,
        y_train: Tensor,
        x_test: Tensor,
        y_test: Tensor,
        noise_std: float = 0.05,
    ) -> OverfittingReport:
        """Run all overfitting diagnostics.

        Args:
            x_train: Training inputs.
            y_train: Training targets.
            x_test: Test inputs.
            y_test: Test targets.
            noise_std: Standard deviation of noise injection.

        Returns:
            OverfittingReport.
        """
        self.model.eval()

        # Losses
        train_pred = self.model(x_train)
        test_pred = self.model(x_test)
        train_loss = self.loss_fn(train_pred, y_train).item()
        test_loss = self.loss_fn(test_pred, y_test).item()
        gen_gap = test_loss - train_loss

        # Noise robustness
        noisy_x = x_test + noise_std * torch.randn_like(x_test)
        noisy_pred = self.model(noisy_x)
        noisy_loss = self.loss_fn(noisy_pred, y_test).item()
        robustness = 1.0 - max(noisy_loss - test_loss, 0.0) / max(test_loss, 1e-8)

        # Capacity ratio
        n_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        n_samples = x_train.size(0)
        capacity_ratio = n_params / max(n_samples, 1)

        # Warning level
        warning = "low"
        if gen_gap > 0.5 * train_loss or capacity_ratio > 10:
            warning = "high"
        elif gen_gap > 0.2 * train_loss or capacity_ratio > 1:
            warning = "medium"

        return OverfittingReport(
            train_loss=train_loss,
            test_loss=test_loss,
            generalization_gap=gen_gap,
            noise_robustness=robustness,
            capacity_ratio=capacity_ratio,
            warning_level=warning,
        )

    @torch.no_grad()
    def probability_backtest_overfitting(
        self,
        strategy_returns: Tensor,
        n_splits: int = 16,
    ) -> float:
        """Estimate the Probability of Backtest Overfitting.

        Given a matrix of strategy candidates x returns, estimates the
        probability that the best in-sample strategy performs below
        median out-of-sample. Lower is better; > 0.5 means the
        backtesting is unreliable.

        Args:
            strategy_returns: (n_strategies, n_periods) returns matrix.
            n_splits: Number of combinatorial splits.

        Returns:
            PBO estimate in [0, 1].
        """
        from itertools import combinations

        n_strategies, n_periods = strategy_returns.shape
        if n_periods < 4:
            return 0.0

        split_size = n_periods // 2
        chunks = [
            strategy_returns[:, i : i + 1].squeeze(-1)
            for i in range(n_periods)
        ]
        # Use combinations of half-chunks (approximate; full PBO is more
        # sophisticated but this captures the essence).
        all_indices = list(range(n_periods))
        ranks_below = 0
        total = 0
        for _ in range(n_splits):
            perm = torch.randperm(n_periods).tolist()
            is_idx = perm[:split_size]
            oos_idx = perm[split_size : 2 * split_size]

            is_sharpe = (
                strategy_returns[:, is_idx].mean(dim=-1)
                / (strategy_returns[:, is_idx].std(dim=-1) + 1e-8)
            )
            oos_sharpe = (
                strategy_returns[:, oos_idx].mean(dim=-1)
                / (strategy_returns[:, oos_idx].std(dim=-1) + 1e-8)
            )

            best_is = is_sharpe.argmax().item()
            best_oos_rank = (oos_sharpe <= oos_sharpe[best_is]).sum().item()
            # relative_rank is fraction of strategies the best-IS one beats OOS
            relative_rank = best_oos_rank / n_strategies
            if relative_rank < 0.5:
                ranks_below += 1
            total += 1

        return ranks_below / max(total, 1)
