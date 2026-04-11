"""Example 33: KAN-based trading model on synthetic regime-switching data.

Demonstrates training a Kolmogorov-Arnold Network on a regime-switching
price series with:
- Quantile regression for distributional targets
- Purged K-Fold cross-validation
- Walk-forward backtesting
- Deflated Sharpe ratio evaluation

This example shows the recommended pipeline for a noise-robust trading
NN: use an interpretable architecture (KAN) + robust loss (quantile)
+ rigorous validation (purged CV, deflated SR).
"""

import torch

from mech_interp.trading.architectures import KAN, KANConfig
from mech_interp.trading.robustness import QuantileLoss
from mech_interp.trading.data import (
    generate_regime_environments,
)
from mech_interp.trading.backtesting import (
    PurgedKFoldCV,
    trading_metrics,
    deflated_sharpe_ratio,
)


def main() -> None:
    print("=" * 60)
    print("KAN-Based Trading Model with Robust Validation")
    print("=" * 60)

    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # 1. Generate regime-switching dataset
    # ------------------------------------------------------------------
    print("\n--- Generating Regime Data ---")
    dataset = generate_regime_environments(
        n_steps=300, n_paths=8, lookback=10, seed=0,
    )
    print(f"Dataset: {dataset.x.shape[0]} samples, "
          f"{dataset.n_regimes} regimes")

    x, y = dataset.x, dataset.y.squeeze(-1)

    # ------------------------------------------------------------------
    # 2. Purged K-Fold CV with KAN + quantile loss
    # ------------------------------------------------------------------
    print("\n--- Purged K-Fold Cross-Validation ---")
    cv = PurgedKFoldCV(n_splits=4, label_period=1, embargo_period=2)
    quantile_loss = QuantileLoss(quantiles=(0.25, 0.5, 0.75))

    oos_preds = []
    oos_targets = []

    for fold, (x_tr, y_tr, x_te, y_te) in enumerate(
        cv.split_tensor(x, y)
    ):
        model = KAN(KANConfig(layers=(10, 16, 3), grid_size=5, spline_order=3))
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)

        for epoch in range(40):
            opt.zero_grad()
            preds = model(x_tr)  # (n, 3 quantiles)
            loss = quantile_loss(preds, y_tr) + 1e-4 * model.regularization_loss(1.0, 0.1)
            loss.backward()
            opt.step()

        with torch.no_grad():
            test_preds = model(x_te)
            median_pred = test_preds[:, 1]
            # Simple strategy: sign of median prediction
            strat_returns = torch.sign(median_pred) * y_te
            sharpe_fold = (
                strat_returns.mean() / (strat_returns.std() + 1e-8)
            ).item() * (252 ** 0.5)

        print(f"  Fold {fold}: train={len(x_tr)}, test={len(x_te)}, "
              f"fold Sharpe={sharpe_fold:.3f}")
        oos_preds.append(median_pred.detach())
        oos_targets.append(y_te)

    # ------------------------------------------------------------------
    # 3. Aggregate OOS performance
    # ------------------------------------------------------------------
    print("\n--- Aggregate OOS Performance ---")
    all_preds = torch.cat(oos_preds)
    all_targets = torch.cat(oos_targets)
    strategy_returns = torch.sign(all_preds) * all_targets

    metrics = trading_metrics(strategy_returns, periods_per_year=252)
    print(f"Sharpe ratio:    {metrics.sharpe:+.3f}")
    print(f"Sortino ratio:   {metrics.sortino:+.3f}")
    print(f"Max drawdown:    {metrics.max_drawdown:.4f}")
    print(f"CAGR:            {metrics.cagr:+.4f}")
    print(f"Return skew:     {metrics.skew:+.3f}")
    print(f"Return kurt:     {metrics.kurt:+.3f}")

    # ------------------------------------------------------------------
    # 4. Deflated Sharpe: correct for multiple trials
    # ------------------------------------------------------------------
    print("\n--- Deflated Sharpe Ratio ---")
    dsr = deflated_sharpe_ratio(strategy_returns, n_trials=10)
    print(f"Observed Sharpe:      {dsr.observed_sharpe:+.4f}")
    print(f"Deflated Sharpe:      {dsr.deflated_sharpe:.4f}")
    print(f"Probabilistic Sharpe: {dsr.psr:.4f}")
    print(f"Skewness correction:  {dsr.skewness:+.3f}")
    print(f"Kurtosis correction:  {dsr.kurtosis:+.3f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
