"""Calibrated uncertainty quantification for trading decisions.

Modules:
    conformal    - Adaptive Conformal Inference (Gibbs & Candes 2021)
    evidential   - Deep Evidential Regression (Amini et al. 2020)
    ensembles    - Deep Ensembles for epistemic uncertainty
    calibration  - Calibration diagnostics (ECE, reliability)
"""

from mech_interp.trading.uncertainty.conformal import (
    AdaptiveConformalInference,
    ConformalPrediction,
    ConformalInterval,
)
from mech_interp.trading.uncertainty.evidential import (
    EvidentialRegression,
    EvidentialConfig,
    EvidentialOutput,
)
from mech_interp.trading.uncertainty.ensembles import (
    DeepEnsemble,
    EnsembleReport,
)
from mech_interp.trading.uncertainty.calibration import (
    expected_calibration_error,
    reliability_diagram,
    CalibrationReport,
)

__all__ = [
    "AdaptiveConformalInference",
    "ConformalPrediction",
    "ConformalInterval",
    "EvidentialRegression",
    "EvidentialConfig",
    "EvidentialOutput",
    "DeepEnsemble",
    "EnsembleReport",
    "expected_calibration_error",
    "reliability_diagram",
    "CalibrationReport",
]
