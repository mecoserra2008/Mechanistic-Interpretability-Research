"""Synthetic financial data generators for reproducible experiments.

Modules:
    processes      - GBM, OU, Heston, jump-diffusion, regime-switching
    features       - Classical technical features and targets
    regime         - Regime-switching dataset generators
"""

from mech_interp.trading.data.processes import (
    geometric_brownian_motion,
    ornstein_uhlenbeck,
    heston_process,
    merton_jump_diffusion,
    regime_switching_process,
)
from mech_interp.trading.data.features import (
    compute_returns,
    compute_log_returns,
    rolling_features,
    create_supervised_dataset,
)
from mech_interp.trading.data.regime import (
    generate_regime_environments,
    RegimeDataset,
)

__all__ = [
    "geometric_brownian_motion",
    "ornstein_uhlenbeck",
    "heston_process",
    "merton_jump_diffusion",
    "regime_switching_process",
    "compute_returns",
    "compute_log_returns",
    "rolling_features",
    "create_supervised_dataset",
    "generate_regime_environments",
    "RegimeDataset",
]
