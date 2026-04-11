"""Mechanistic interpretability for algorithmic trading.

Provides noise-robust neural network architectures, robust training
techniques, calibrated uncertainty quantification, causal feature
learning, world models, and rigorous backtesting methodology --- all
designed around the pathological properties of financial data:
- Extreme noise-to-signal ratio
- Non-stationarity and regime shifts
- Adversarial / reflexive dynamics
- Limited training data
- Heavy tails and nonlinear dependencies

The framework is organized around a coherent methodology: use inductive
biases and uncertainty quantification to survive out-of-sample, use
mechanistic interpretability to detect alpha decay and regime shifts,
and use rigorous backtesting to avoid the multiple-testing trap.

Subpackages:
    architectures   - KAN, Liquid NN, Neural SDE/ODE, SSM, Regime-MoE
    robustness      - Robust losses, IB, adversarial training, drift
    uncertainty     - Conformal prediction, evidential regression, ensembles
    causal          - IRM, Neural Granger, causal feature discovery
    analysis        - Alpha decay, regime detection, policy distillation
    backtesting     - Walk-forward CV, deflated Sharpe, bootstrap
    data            - Synthetic data generators for testing

References:
    Liu et al., "KAN: Kolmogorov-Arnold Networks" (MIT, 2024)
    Hasani et al., "Closed-form continuous-time NNs" (Nature MI, 2022)
    Gu & Dao, "Mamba: Linear-Time Sequence Modeling" (2024)
    Kidger et al., "Neural SDEs as Infinite-Dimensional GANs" (ICML 2021)
    Lopez de Prado, "Advances in Financial Machine Learning" (2018)
    Bailey & Lopez de Prado, "The Deflated Sharpe Ratio" (2014)
    Amini et al., "Deep Evidential Regression" (NeurIPS 2020)
    Arjovsky et al., "Invariant Risk Minimization" (2019)
    Hafner et al., "Mastering Diverse Domains through World Models
    (DreamerV3)" (2023)
"""
