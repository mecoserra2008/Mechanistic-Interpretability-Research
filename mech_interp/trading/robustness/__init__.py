"""Robust training techniques for noisy financial data.

Modules:
    losses                 - Robust loss functions (Huber, quantile, IQN)
    information_bottleneck - Variational Information Bottleneck
    concrete_dropout       - Learnable dropout for calibrated uncertainty
    adversarial            - Adversarial training for distribution shift
    cpc                    - Contrastive Predictive Coding pretraining
"""

from mech_interp.trading.robustness.losses import (
    HuberLoss,
    QuantileLoss,
    ExpectileLoss,
    ImplicitQuantileNetwork,
    CRPSLoss,
)
from mech_interp.trading.robustness.information_bottleneck import (
    VariationalInformationBottleneck,
    VIBConfig,
)
from mech_interp.trading.robustness.concrete_dropout import (
    ConcreteDropout,
)
from mech_interp.trading.robustness.adversarial import (
    AdversarialTrainer,
    fgsm_perturbation,
    pgd_perturbation,
)
from mech_interp.trading.robustness.cpc import (
    ContrastivePredictiveCoding,
    CPCConfig,
)

__all__ = [
    "HuberLoss",
    "QuantileLoss",
    "ExpectileLoss",
    "ImplicitQuantileNetwork",
    "CRPSLoss",
    "VariationalInformationBottleneck",
    "VIBConfig",
    "ConcreteDropout",
    "AdversarialTrainer",
    "fgsm_perturbation",
    "pgd_perturbation",
    "ContrastivePredictiveCoding",
    "CPCConfig",
]
