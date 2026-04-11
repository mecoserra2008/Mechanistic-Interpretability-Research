"""Causal representation learning for trading.

Modules:
    irm             - Invariant Risk Minimization
    neural_granger  - Neural Granger Causality
    feature_selection - Causal feature selection via interventions
"""

from mech_interp.trading.causal.irm import (
    InvariantRiskMinimization,
    IRMConfig,
    IRMEnvironment,
)
from mech_interp.trading.causal.neural_granger import (
    NeuralGrangerCausality,
    GrangerConfig,
    CausalGraph,
)
from mech_interp.trading.causal.feature_selection import (
    CausalFeatureSelector,
    FeatureImportanceReport,
)

__all__ = [
    "InvariantRiskMinimization",
    "IRMConfig",
    "IRMEnvironment",
    "NeuralGrangerCausality",
    "GrangerConfig",
    "CausalGraph",
    "CausalFeatureSelector",
    "FeatureImportanceReport",
]
