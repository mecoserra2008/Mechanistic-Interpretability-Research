# Mechanistic Interpretability for Algorithmic Trading

A guide to the `mech_interp.trading` and `mech_interp.world_models`
subpackages. This framework is designed around the pathological
properties of financial data:

- **Extreme noise-to-signal ratio**: daily equity returns have Sharpe
  ratios around 0.5; picking up a genuine predictive signal is like
  finding a 1% edge in mostly-random noise.
- **Non-stationarity**: market regimes shift constantly; a correlation
  that worked last month may reverse next month.
- **Adversarial dynamics**: other participants adapt to counter your
  strategy. Static models get arbitraged away.
- **Limited data**: unlike NLP (trillions of tokens), finance has
  decades of daily data at most. Overfitting is the dominant failure mode.
- **Heavy tails**: Gaussian assumptions fail; extreme moves dominate P&L.

## The recommended stack

```
  Raw price data
       v
  [Synthetic pretraining / CPC]  <-- contrastive self-supervision
       v
  Regime-invariant feature extractor (IRM, Neural Granger)
       v
  Noise-robust backbone (KAN / Liquid NN / Mamba / Regime-MoE)
       v
  Robust loss (Huber / Quantile / Expectile / Evidential)
       v
  Uncertainty quantification (Conformal / Evidential / Ensembles)
       v
  Position sizing proportional to confidence
       v
  Walk-forward backtest with Purged K-Fold CV
       v
  Deflated Sharpe / Probabilistic Sharpe evaluation
       v
  Alpha-decay monitoring in production
```

## Module overview

### `trading.architectures`

Noise-robust neural network backbones specifically chosen for low
data-to-parameter ratios and extrapolation stability:

- **KAN** (`kan.py`): Kolmogorov-Arnold Networks with learnable B-spline
  edge activations. Inherently interpretable (each edge is a
  univariate function you can plot and distill symbolically).
  Best when: you have under 10k samples and need extrapolation.
- **Liquid NN** (`liquid.py`): Continuous-time recurrent networks
  (CfC cells) with input-dependent time constants. ~10x fewer
  parameters than LSTMs. Handles irregular tick sampling natively.
  Best when: you have tick data or irregularly-sampled features.
- **Neural SDE / ODE** (`neural_sde.py`): Learns continuous-time price
  dynamics directly. Enforces Ito-process structure as an inductive
  bias. Natural for options and volatility modeling.
  Best when: you need distributional forecasts and continuous-time
  dynamics.
- **Selective SSM / Mamba** (`ssm.py`): Linear-time sequence modeling
  via selective state spaces. Scales to hundreds of thousands of
  steps where transformers become infeasible.
  Best when: you have long tick sequences (10k+ steps per day).
- **Regime MoE** (`regime_moe.py`): Mixture of experts with
  interpretable regime-detecting gates. Each expert specializes in
  a market regime, and the gate's entropy reveals transition states.
  Best when: you know markets have distinct regimes (bull/bear/
  low-vol/crisis).
- **Physics-Informed NN** (`physics_informed.py`): Differentiable
  enforcement of no-arbitrage constraints (monotonicity, convexity,
  boundary conditions) via gradient penalties. Dramatically reduces
  overfitting on options data.
  Best when: you have theoretical constraints (e.g., put-call parity).

### `trading.robustness`

Training techniques that help the model resist noise and distribution
shift:

- **Robust losses** (`losses.py`): Huber, Quantile, Expectile, Pinball,
  CRPS, Implicit Quantile Network. Use quantile losses to learn
  confidence intervals directly; use Huber to resist outlier days.
- **Variational Information Bottleneck** (`information_bottleneck.py`):
  Compresses features through a Gaussian bottleneck, forcing the
  model to discard noise. Controlled by a beta knob.
- **Concrete Dropout** (`concrete_dropout.py`): Learnable dropout rates
  that give calibrated MC-dropout uncertainty estimates at inference.
- **Adversarial Training** (`adversarial.py`): FGSM and PGD attacks for
  robustness against distribution shift. Small epsilon budgets (~0.01)
  are usually sufficient for financial data.
- **Contrastive Predictive Coding** (`cpc.py`): Self-supervised
  pretraining that learns representations by predicting future
  windows. Helps in low-label regimes.

### `trading.uncertainty`

Honest uncertainty estimates are essential for position sizing and
risk management:

- **Conformal Prediction** (`conformal.py`): Distribution-free
  prediction intervals with finite-sample coverage guarantees.
  Split CP for stationary data, Adaptive CP for drifting markets.
- **Evidential Regression** (`evidential.py`): Single-forward-pass
  separation of aleatoric (noise) and epistemic (model) uncertainty
  via a Normal-Inverse-Gamma output head.
- **Deep Ensembles** (`ensembles.py`): The simplest and still SOTA
  method for epistemic uncertainty. Use K=5-10 members.
- **Calibration** (`calibration.py`): ECE and reliability diagrams
  for checking whether your confidence estimates are honest.

### `trading.causal`

Tools for finding the features that cause returns, not just features
that correlate with them:

- **Invariant Risk Minimization** (`irm.py`): Finds features whose
  optimal classifier is invariant across environments (regimes).
  These are the causal features that survive distribution shift.
- **Neural Granger Causality** (`neural_granger.py`): Component-wise
  MLPs with group lasso to discover the causal graph of a
  multivariate time series.
- **Causal Feature Selection** (`feature_selection.py`): Ablation-
  based importance that tests *functional* necessity, not just
  correlational importance.

### `trading.data`

Synthetic data generators for reproducible experiments:

- **GBM**, **Ornstein-Uhlenbeck**, **Heston**, **Merton jump-diffusion**,
  **Regime-switching**: standard stochastic processes from quantitative
  finance.
- **Feature pipelines**: returns, log returns, rolling statistics,
  supervised dataset construction with sliding windows.

### `trading.analysis`

Mechanistic interpretability tools specialized for trading:

- **Alpha Decay Detector** (`alpha_decay.py`): KL-based monitoring of
  feature importance distributions. Early warning of strategy decay.
- **Regime Detector** (`regime_detection.py`): Probes internal
  activations to detect which regime the model thinks it's in.
- **Policy Distillation** (`policy_distillation.py`): Distill a trained
  NN into a soft decision tree for regulatory/auditability reasons.
- **Feature Drift Monitor** (`feature_drift.py`): PSI, KL, and MMD
  drift detectors on input feature distributions.
- **Overfitting Detector** (`overfitting.py`): Multi-metric
  overfitting diagnostics including noise robustness, capacity ratio,
  and Probability of Backtest Overfitting.

### `trading.backtesting`

Rigorous validation methodology:

- **Trading metrics** (`metrics.py`): Sharpe, Sortino, Calmar, max
  drawdown, CAGR, annualized volatility, skew, kurtosis.
- **Walk-forward backtester** (`walk_forward.py`): Expanding and
  rolling window validation.
- **Purged K-Fold CV** (`purged_cv.py`): Lopez de Prado's
  combinatorial purged CV with embargo periods.
- **Deflated Sharpe Ratio** (`deflated_sharpe.py`): Bailey/Lopez de
  Prado's correction for non-normality and multiple-testing bias.
- **Stationary Bootstrap** (`bootstrap.py`): Politis/Romano block
  resampling for dependent returns.

### `world_models`

Sample-efficient models that don't need massive training:

- **DreamerV3-style RSSM** (`dreamer_style.py`): Latent dynamics world
  model with recurrent deterministic + stochastic state. Train
  policies in imagination instead of on real data.
- **MAML / Reptile** (`meta_learning.py`): Meta-learning algorithms
  for few-shot adaptation to new regimes.
- **Structural Priors** (`structural_priors.py`): Monotonic NNs,
  symmetry constraints, and composable hard inductive biases.
- **Structural Causal Models** (`causal_world_model.py`): SCMs with
  learnable mechanisms, supporting do-interventions and counterfactual
  reasoning.

## Recommended recipes

### Recipe A: Intraday trend following
```python
from mech_interp.trading.architectures import LiquidNeuralNetwork, LiquidConfig
from mech_interp.trading.robustness import QuantileLoss
from mech_interp.trading.uncertainty import AdaptiveConformalInference
from mech_interp.trading.backtesting import PurgedKFoldCV

model = LiquidNeuralNetwork(LiquidConfig(input_size=8, hidden_size=16))
loss = QuantileLoss(quantiles=(0.1, 0.5, 0.9))
cp = AdaptiveConformalInference(target_alpha=0.1, gamma=0.05)
cv = PurgedKFoldCV(n_splits=5, label_period=5, embargo_period=10)
```

### Recipe B: Options/volatility surface
```python
from mech_interp.trading.architectures import NoArbitrageNN
from mech_interp.trading.uncertainty import EvidentialRegression

model = NoArbitrageNN(PhysicsInformedConfig(
    input_size=3,          # (strike, time, vol)
    monotonicity_weight=1.0,
    convexity_weight=1.0,
    boundary_weight=1.0,
))
```

### Recipe C: Regime-aware ensemble
```python
from mech_interp.trading.architectures import RegimeMoE
from mech_interp.trading.uncertainty import DeepEnsemble
from mech_interp.trading.causal import InvariantRiskMinimization

backbone = RegimeMoE(RegimeMoEConfig(n_experts=4))
ensemble = DeepEnsemble(lambda: RegimeMoE(...), n_members=5)
```

### Recipe D: Sparse-feature KAN + symbolic distillation
```python
from mech_interp.trading.architectures import KAN, KANConfig

model = KAN(KANConfig(layers=(10, 8, 1), grid_size=5, spline_order=3))
# Train with regularization to encourage sparse / simple edges
loss = mse + 1e-4 * model.regularization_loss(
    regularize_activation=1.0,
    regularize_entropy=0.1,
)
# After training, inspect each edge's learned function
for layer in model.layers:
    for i in range(layer.in_features):
        for j in range(layer.out_features):
            x_vals, y_vals = layer.get_edge_function(i, j)
            # Symbolic regression on (x_vals, y_vals) -> formula
```

## Key principles

1. **Overfitting is the enemy.** Use purged CV, deflated Sharpe, and
   noise-injection tests. Distrust any Sharpe > 3 in-sample.
2. **Uncertainty is as important as the prediction.** Size positions
   by confidence; widen intervals under drift.
3. **Favor causal over correlational features.** IRM, neural Granger,
   and interventional testing are the tools.
4. **Use interpretable architectures when possible.** KANs and soft
   decision trees are auditable; black-box models are not.
5. **Monitor in production.** Alpha decay and feature drift detectors
   should run continuously; halt the strategy when they fire.
6. **Build world models, not just predictors.** DreamerV3-style latent
   models enable imagination-based planning and few-shot regime
   adaptation.
7. **Always walk forward.** Never evaluate on the same distribution
   you trained on; the market is non-stationary.

## References

1. Liu et al., "KAN: Kolmogorov-Arnold Networks" (MIT, 2024)
2. Hasani et al., "Closed-form continuous-time neural networks" (Nature MI 2022)
3. Gu & Dao, "Mamba: Linear-Time Sequence Modeling" (2024)
4. Kidger et al., "Neural SDEs as Infinite-Dimensional GANs" (ICML 2021)
5. Alemi et al., "Deep Variational Information Bottleneck" (ICLR 2017)
6. Gibbs & Candes, "Adaptive Conformal Inference" (NeurIPS 2021)
7. Amini et al., "Deep Evidential Regression" (NeurIPS 2020)
8. Lakshminarayanan et al., "Deep Ensembles" (NeurIPS 2017)
9. Arjovsky et al., "Invariant Risk Minimization" (2019)
10. Tank et al., "Neural Granger Causality" (TPAMI 2022)
11. Lopez de Prado, "Advances in Financial Machine Learning" (Wiley 2018)
12. Bailey & Lopez de Prado, "The Deflated Sharpe Ratio" (2014)
13. Hafner et al., "Mastering Diverse Domains through World Models (DreamerV3)" (2023)
14. Finn et al., "Model-Agnostic Meta-Learning" (ICML 2017)
15. Scholkopf et al., "Toward Causal Representation Learning" (2021)
