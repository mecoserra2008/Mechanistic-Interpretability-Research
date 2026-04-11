"""Mechanistic interpretability analysis specialized for trading.

Modules:
    alpha_decay          - Detect alpha decay via feature importance drift
    regime_detection     - Regime detection via circuit activation patterns
    policy_distillation  - Distill NN policies to soft decision trees
    feature_drift        - KL-based feature drift monitoring
    overfitting          - Overfitting diagnostics
"""

from mech_interp.trading.analysis.alpha_decay import (
    AlphaDecayDetector,
    AlphaDecayReport,
)
from mech_interp.trading.analysis.regime_detection import (
    RegimeDetector,
    RegimeReport,
)
from mech_interp.trading.analysis.policy_distillation import (
    SoftDecisionTree,
    PolicyDistiller,
)
from mech_interp.trading.analysis.feature_drift import (
    FeatureDriftMonitor,
    DriftReport,
)
from mech_interp.trading.analysis.overfitting import (
    OverfittingDetector,
    OverfittingReport,
)

__all__ = [
    "AlphaDecayDetector",
    "AlphaDecayReport",
    "RegimeDetector",
    "RegimeReport",
    "SoftDecisionTree",
    "PolicyDistiller",
    "FeatureDriftMonitor",
    "DriftReport",
    "OverfittingDetector",
    "OverfittingReport",
]
