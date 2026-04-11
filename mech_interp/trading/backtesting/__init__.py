"""Rigorous backtesting methodology for trading models.

Modules:
    metrics         - Sharpe, Calmar, Sortino, max drawdown, CAGR, etc.
    walk_forward    - Walk-forward cross-validation
    purged_cv       - Combinatorial Purged K-Fold CV (Lopez de Prado)
    deflated_sharpe - Deflated Sharpe Ratio, Probabilistic Sharpe
    bootstrap       - Stationary bootstrap for dependent returns
"""

from mech_interp.trading.backtesting.metrics import (
    sharpe_ratio,
    sortino_ratio,
    calmar_ratio,
    max_drawdown,
    cagr,
    trading_metrics,
    TradingMetrics,
)
from mech_interp.trading.backtesting.walk_forward import (
    WalkForwardBacktester,
    WalkForwardResult,
)
from mech_interp.trading.backtesting.purged_cv import (
    PurgedKFoldCV,
    purged_splits,
)
from mech_interp.trading.backtesting.deflated_sharpe import (
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    DeflatedSharpeReport,
)
from mech_interp.trading.backtesting.bootstrap import (
    stationary_bootstrap,
    block_bootstrap_ci,
)

__all__ = [
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown",
    "cagr",
    "trading_metrics",
    "TradingMetrics",
    "WalkForwardBacktester",
    "WalkForwardResult",
    "PurgedKFoldCV",
    "purged_splits",
    "deflated_sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "DeflatedSharpeReport",
    "stationary_bootstrap",
    "block_bootstrap_ci",
]
