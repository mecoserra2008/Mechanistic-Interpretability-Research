"""Example 34: Conformal prediction for calibrated trading signals.

Demonstrates the key uncertainty-quantification pattern for trading:
1. Train a base model
2. Calibrate on a held-out set using split conformal prediction
3. At inference time, size positions based on interval width
4. Adapt online via Adaptive Conformal Inference as the distribution
   drifts
"""

import torch
import torch.nn as nn

from mech_interp.trading.architectures import LiquidNeuralNetwork, LiquidConfig
from mech_interp.trading.uncertainty import (
    ConformalPrediction,
    AdaptiveConformalInference,
)
from mech_interp.trading.data import (
    geometric_brownian_motion,
    create_supervised_dataset,
)


def main() -> None:
    print("=" * 60)
    print("Conformal Prediction for Trading Signals")
    print("=" * 60)

    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # 1. Generate price data
    # ------------------------------------------------------------------
    prices = geometric_brownian_motion(
        n_steps=800, n_paths=1, mu=0.08, sigma=0.2, seed=0,
    )[0]
    log_returns = torch.log(prices[1:] / prices[:-1])
    x, y = create_supervised_dataset(log_returns, lookback=10, horizon=1)
    n = x.size(0)
    n_train = int(0.5 * n)
    n_cal = int(0.25 * n)

    x_train, y_train = x[:n_train], y[:n_train]
    x_cal, y_cal = x[n_train : n_train + n_cal], y[n_train : n_train + n_cal]
    x_test, y_test = x[n_train + n_cal :], y[n_train + n_cal :]

    print(f"Train: {n_train}, Calibration: {n_cal}, Test: {len(x_test)}")

    # ------------------------------------------------------------------
    # 2. Train a simple model
    # ------------------------------------------------------------------
    print("\n--- Training Liquid Neural Network ---")
    model = LiquidNeuralNetwork(LiquidConfig(
        input_size=1, hidden_size=8, output_size=1, num_layers=1,
    ))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    x_tr_seq = x_train.unsqueeze(-1)
    for epoch in range(40):
        opt.zero_grad()
        out, _ = model(x_tr_seq)
        pred = out[:, -1, 0]
        loss = ((pred - y_train) ** 2).mean()
        loss.backward()
        opt.step()
    print(f"Final train MSE: {loss.item():.6f}")

    # ------------------------------------------------------------------
    # 3. Split conformal prediction
    # ------------------------------------------------------------------
    print("\n--- Split Conformal Prediction ---")
    with torch.no_grad():
        out_cal, _ = model(x_cal.unsqueeze(-1))
        cal_preds = out_cal[:, -1, 0]
    cp = ConformalPrediction(alpha=0.1)
    cp.calibrate(cal_preds, y_cal)
    print(f"Conformal quantile (90% coverage): {cp.quantile:.6f}")

    with torch.no_grad():
        out_test, _ = model(x_test.unsqueeze(-1))
        test_preds = out_test[:, -1, 0]
    interval = cp.predict_interval(test_preds)
    empirical_cov = (
        (y_test >= interval.lower) & (y_test <= interval.upper)
    ).float().mean().item()
    print(f"Empirical test coverage: {empirical_cov:.4f} (target: 0.9)")

    # ------------------------------------------------------------------
    # 4. Adaptive Conformal Inference (online)
    # ------------------------------------------------------------------
    print("\n--- Adaptive Conformal Inference (online) ---")
    aci = AdaptiveConformalInference(
        target_alpha=0.1, gamma=0.05, window_size=100,
    )

    # Seed the buffer from calibration residuals
    for p, t in zip(cal_preds.tolist(), y_cal.tolist()):
        aci.observe(p, t)

    n_steps = len(test_preds)
    inside_count = 0
    for i in range(n_steps):
        p = test_preds[i].item()
        t = y_test[i].item()
        lo, hi = aci.observe(p, t)
        if lo <= t <= hi:
            inside_count += 1

    online_cov = inside_count / n_steps
    print(f"ACI coverage on test:     {online_cov:.4f}")
    print(f"Final alpha_t:            {aci.alpha_t:.4f}")
    print(f"Rolling coverage (last 50): {aci.rolling_coverage(50):.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
