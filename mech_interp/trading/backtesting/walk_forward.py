"""Walk-forward backtesting with rolling model refit.

Walk-forward is the gold standard for validating time-series models:
instead of a single train/test split, the model is re-trained on an
expanding (or rolling) window and evaluated on the next out-of-sample
block. This respects the arrow of time and avoids lookahead leakage.

Two modes:
- **Expanding window**: training window grows over time
- **Rolling window**: fixed-size training window that slides

Combined with purged k-fold CV (see purged_cv.py), walk-forward
provides the most rigorous evaluation available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class WalkForwardResult:
    """Result of a walk-forward backtest.

    Attributes:
        oos_returns: Concatenated out-of-sample returns.
        oos_predictions: Concatenated out-of-sample predictions.
        per_fold_sharpe: Sharpe ratio per fold.
        n_folds: Number of folds.
        train_sizes: Training window sizes used.
    """

    oos_returns: Tensor
    oos_predictions: Tensor
    per_fold_sharpe: List[float] = field(default_factory=list)
    n_folds: int = 0
    train_sizes: List[int] = field(default_factory=list)


class WalkForwardBacktester:
    """Walk-forward backtester with user-supplied train/predict hooks.

    Args:
        train_fn: (x_train, y_train) -> model.
        predict_fn: (model, x_test) -> (n_test,) predictions or
            returns.
        mode: 'expanding' or 'rolling'.
        n_folds: Number of walk-forward folds.
        initial_train_size: Size of the first training window.
        test_size: Size of each OOS test block.
    """

    def __init__(
        self,
        train_fn: Callable,
        predict_fn: Callable,
        mode: str = "expanding",
        n_folds: int = 5,
        initial_train_size: int = 500,
        test_size: int = 100,
    ) -> None:
        if mode not in ("expanding", "rolling"):
            raise ValueError("mode must be 'expanding' or 'rolling'")
        self.train_fn = train_fn
        self.predict_fn = predict_fn
        self.mode = mode
        self.n_folds = n_folds
        self.initial_train_size = initial_train_size
        self.test_size = test_size

    def run(
        self,
        x: Tensor,
        y: Tensor,
        returns: Optional[Tensor] = None,
    ) -> WalkForwardResult:
        """Run the walk-forward backtest.

        Args:
            x: (n, d) full-period features.
            y: (n,) or (n, k) full-period targets.
            returns: Optional (n,) actual returns for the strategy;
                defaults to `y` if None.

        Returns:
            WalkForwardResult.
        """
        if returns is None:
            returns = y.squeeze() if y.dim() > 1 else y

        n = x.size(0)
        all_oos_returns: List[Tensor] = []
        all_oos_predictions: List[Tensor] = []
        per_fold_sharpe: List[float] = []
        train_sizes: List[int] = []

        for fold in range(self.n_folds):
            train_end = self.initial_train_size + fold * self.test_size
            test_end = train_end + self.test_size

            if test_end > n:
                break

            if self.mode == "expanding":
                train_start = 0
            else:
                train_start = max(0, train_end - self.initial_train_size)

            x_train = x[train_start:train_end]
            y_train = y[train_start:train_end]
            x_test = x[train_end:test_end]
            y_test = y[train_end:test_end]
            r_test = returns[train_end:test_end]

            model = self.train_fn(x_train, y_train)
            predictions = self.predict_fn(model, x_test)
            if not torch.is_tensor(predictions):
                predictions = torch.tensor(predictions)

            all_oos_returns.append(r_test)
            all_oos_predictions.append(predictions)
            train_sizes.append(train_end - train_start)

            # Per-fold Sharpe of strategy returns (assume sign of prediction)
            signed = torch.sign(predictions.squeeze()) * r_test
            if signed.std() > 1e-8:
                sharpe = (signed.mean() / signed.std()).item() * (252 ** 0.5)
            else:
                sharpe = 0.0
            per_fold_sharpe.append(sharpe)

        if all_oos_returns:
            concat_returns = torch.cat(all_oos_returns)
            concat_preds = torch.cat(all_oos_predictions)
        else:
            concat_returns = torch.zeros(0)
            concat_preds = torch.zeros(0)

        return WalkForwardResult(
            oos_returns=concat_returns,
            oos_predictions=concat_preds,
            per_fold_sharpe=per_fold_sharpe,
            n_folds=len(per_fold_sharpe),
            train_sizes=train_sizes,
        )
