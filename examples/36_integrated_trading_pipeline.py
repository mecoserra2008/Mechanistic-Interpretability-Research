"""Example 36: Integrated trading pipeline combining all components.

The recommended trading NN stack:

    Data --> Regime MoE (backbone)
          --> Quantile + VIB head
          --> Conformal prediction wrapper
          --> Walk-forward backtester
          --> Deflated Sharpe evaluation
          --> Alpha decay monitor

This example runs the full pipeline end-to-end on synthetic data and
reports all the key metrics and diagnostics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp.trading.architectures import (
    RegimeMoE, RegimeMoEConfig,
)
from mech_interp.trading.robustness import (
    HuberLoss,
    VariationalInformationBottleneck, VIBConfig,
)
from mech_interp.trading.uncertainty import (
    ConformalPrediction,
    expected_calibration_error,
)
from mech_interp.trading.data import generate_regime_environments
from mech_interp.trading.backtesting import (
    trading_metrics,
    deflated_sharpe_ratio,
)
from mech_interp.trading.analysis import (
    AlphaDecayDetector, OverfittingDetector,
)


def main() -> None:
    print("=" * 60)
    print("Integrated Trading Pipeline")
    print("=" * 60)

    torch.manual_seed(123)

    # ------------------------------------------------------------------
    # 1. Data: regime-switching with 3 regimes
    # ------------------------------------------------------------------
    dataset = generate_regime_environments(
        n_steps=500, n_paths=10, lookback=8, seed=7,
    )
    n = dataset.x.size(0)
    split = int(0.6 * n)
    cal_split = int(0.8 * n)

    x_tr = dataset.x[:split]
    y_tr = dataset.y[:split].squeeze(-1)
    x_cal = dataset.x[split:cal_split]
    y_cal = dataset.y[split:cal_split].squeeze(-1)
    x_te = dataset.x[cal_split:]
    y_te = dataset.y[cal_split:].squeeze(-1)

    print(f"Train: {split}, Cal: {cal_split - split}, Test: {n - cal_split}")

    # ------------------------------------------------------------------
    # 2. Model: Regime MoE backbone
    # ------------------------------------------------------------------
    print("\n--- Training Regime MoE ---")
    model = RegimeMoE(RegimeMoEConfig(
        input_size=8, hidden_size=16, output_size=1, n_experts=3,
    ))

    huber = HuberLoss(delta=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    for epoch in range(60):
        opt.zero_grad()
        out, gates = model(x_tr)
        loss = huber(out.squeeze(-1), y_tr) + model.compute_auxiliary_loss(gates)
        loss.backward()
        opt.step()

    print(f"Final train loss: {loss.item():.5f}")

    regime_report = model.analyze_regimes(x_tr)
    print(f"Regime usage: {regime_report.expert_usage.tolist()}")
    print(f"Gate entropy: {regime_report.gate_entropy:.4f}")
    print(f"Load balance: {regime_report.load_balance_score:.4f}")

    # ------------------------------------------------------------------
    # 3. Conformal calibration
    # ------------------------------------------------------------------
    print("\n--- Conformal Calibration ---")
    model.eval()
    with torch.no_grad():
        cal_out, _ = model(x_cal)
    cp = ConformalPrediction(alpha=0.1)
    cp.calibrate(cal_out.squeeze(-1), y_cal)
    print(f"Conformal quantile (90% target): {cp.quantile:.5f}")

    with torch.no_grad():
        test_out, _ = model(x_te)
    test_preds = test_out.squeeze(-1)
    interval = cp.predict_interval(test_preds)
    coverage = ((y_te >= interval.lower) & (y_te <= interval.upper)).float().mean().item()
    print(f"Empirical test coverage: {coverage:.4f}")

    # ------------------------------------------------------------------
    # 4. Strategy and metrics
    # ------------------------------------------------------------------
    print("\n--- Strategy Metrics ---")
    strategy = torch.sign(test_preds) * y_te
    metrics = trading_metrics(strategy)
    print(f"Sharpe:          {metrics.sharpe:+.3f}")
    print(f"Sortino:         {metrics.sortino:+.3f}")
    print(f"Max drawdown:    {metrics.max_drawdown:.4f}")

    dsr = deflated_sharpe_ratio(strategy, n_trials=5)
    print(f"Deflated Sharpe: {dsr.deflated_sharpe:.4f}")
    print(f"PSR:             {dsr.psr:.4f}")

    # ------------------------------------------------------------------
    # 5. Overfitting diagnostics
    # ------------------------------------------------------------------
    print("\n--- Overfitting Diagnostics ---")

    def loss_fn(p, t):
        if isinstance(p, tuple):
            p = p[0]
        return ((p.squeeze(-1) - t) ** 2).mean()

    class Wrapper(nn.Module):
        def __init__(self, moe):
            super().__init__()
            self.moe = moe

        def forward(self, x):
            return self.moe(x)[0]

    wrapped = Wrapper(model)
    overfit_detector = OverfittingDetector(wrapped, loss_fn)
    over_report = overfit_detector.diagnose(x_tr, y_tr, x_te, y_te)
    print(f"Train loss:          {over_report.train_loss:.5f}")
    print(f"Test loss:           {over_report.test_loss:.5f}")
    print(f"Generalization gap:  {over_report.generalization_gap:+.5f}")
    print(f"Noise robustness:    {over_report.noise_robustness:.4f}")
    print(f"Capacity ratio:      {over_report.capacity_ratio:.4f}")
    print(f"Warning level:       {over_report.warning_level}")

    # ------------------------------------------------------------------
    # 6. Alpha decay monitoring
    # ------------------------------------------------------------------
    print("\n--- Alpha Decay Monitor ---")

    def attribution_fn(m, x):
        # Use gate probabilities as proxy for feature importance
        _, gates = m(x)
        return gates.mean(dim=0)

    detector = AlphaDecayDetector(
        model, attribution_fn, drift_threshold=0.3,
    )
    detector.set_baseline(x_tr)

    # Check against test data
    decay_report = detector.monitor(x_te)
    print(f"KL divergence:       {decay_report.kl_divergence:.5f}")
    print(f"Drift detected:      {decay_report.drift_detected}")
    print(f"Baseline dist:       {[f'{x:.3f}' for x in decay_report.baseline_distribution.tolist()]}")
    print(f"Current dist:        {[f'{x:.3f}' for x in decay_report.current_distribution.tolist()]}")

    print("\nDone!")


if __name__ == "__main__":
    main()
