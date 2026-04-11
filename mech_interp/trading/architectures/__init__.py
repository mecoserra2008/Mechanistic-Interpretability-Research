"""Noise-robust neural network architectures for trading.

Modules:
    kan              - Kolmogorov-Arnold Networks with B-spline edge activations
    liquid           - Liquid / Closed-form Continuous-time RNNs
    neural_sde       - Neural SDE for price dynamics
    neural_ode       - Neural ODE continuous-depth networks
    ssm              - Minimal State Space Model (Mamba-style)
    regime_moe       - Mixture of Experts with regime-detecting gates
    physics_informed - Physics-informed NN with no-arbitrage constraints
"""

from mech_interp.trading.architectures.kan import (
    KAN,
    KANLayer,
    KANConfig,
)
from mech_interp.trading.architectures.liquid import (
    LiquidNeuralNetwork,
    CfCCell,
    LiquidConfig,
)
from mech_interp.trading.architectures.neural_sde import (
    NeuralSDE,
    NeuralODE,
    SDEConfig,
)
from mech_interp.trading.architectures.ssm import (
    SelectiveSSM,
    SSMConfig,
)
from mech_interp.trading.architectures.regime_moe import (
    RegimeMoE,
    RegimeMoEConfig,
    RegimeExpertReport,
)
from mech_interp.trading.architectures.physics_informed import (
    NoArbitrageNN,
    PhysicsInformedConfig,
)

__all__ = [
    "KAN",
    "KANLayer",
    "KANConfig",
    "LiquidNeuralNetwork",
    "CfCCell",
    "LiquidConfig",
    "NeuralSDE",
    "NeuralODE",
    "SDEConfig",
    "SelectiveSSM",
    "SSMConfig",
    "RegimeMoE",
    "RegimeMoEConfig",
    "RegimeExpertReport",
    "NoArbitrageNN",
    "PhysicsInformedConfig",
]
