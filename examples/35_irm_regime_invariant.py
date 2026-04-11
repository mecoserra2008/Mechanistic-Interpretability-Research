"""Example 35: Invariant Risk Minimization across market regimes.

Demonstrates using IRM to find features that predict equally well
across multiple market regimes -- the causal features that should
survive out-of-sample distribution shifts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp.trading.causal import (
    InvariantRiskMinimization,
    IRMConfig,
    IRMEnvironment,
)
from mech_interp.trading.data import generate_regime_environments


def main() -> None:
    print("=" * 60)
    print("Invariant Risk Minimization Across Regimes")
    print("=" * 60)

    torch.manual_seed(0)

    # ------------------------------------------------------------------
    # 1. Generate data with multiple regimes
    # ------------------------------------------------------------------
    dataset = generate_regime_environments(
        n_steps=400, n_paths=8, lookback=8,
        regimes=[
            {"mu": 0.15, "sigma": 0.12},  # bull
            {"mu": -0.10, "sigma": 0.30},  # bear
            {"mu": 0.00, "sigma": 0.06},  # low-vol sideways
        ],
        seed=0,
    )
    n_regimes = dataset.n_regimes
    print(f"Dataset: {dataset.x.size(0)} samples, {n_regimes} regimes")

    # Split into IRM environments (one per regime)
    environments = []
    for r in range(n_regimes):
        x_r, y_r = dataset.filter_by_regime(r)
        if x_r.numel() == 0:
            continue
        environments.append(IRMEnvironment(
            name=f"regime_{r}", x=x_r, y=y_r,
        ))
    print(f"Built {len(environments)} training environments")
    for env in environments:
        print(f"  {env.name}: {env.x.size(0)} samples")

    # ------------------------------------------------------------------
    # 2. Train with IRM
    # ------------------------------------------------------------------
    print("\n--- Training with IRM ---")
    irm = InvariantRiskMinimization(IRMConfig(
        input_size=8, hidden_size=16, output_size=1,
        depth=2, lambda_irm=1.0, warmup_steps=50,
    ))
    opt = torch.optim.Adam(irm.parameters(), lr=5e-3)

    for step in range(200):
        total_loss, erm = irm.compute_loss(environments, step=step)
        opt.zero_grad()
        total_loss.backward()
        opt.step()
        if step % 40 == 0:
            phase = "IRM" if step >= irm.cfg.warmup_steps else "ERM warmup"
            print(f"  step={step:3d} [{phase}] total={total_loss.item():.5f} "
                  f"erm={erm:.5f}")

    # ------------------------------------------------------------------
    # 3. Evaluate per-regime performance
    # ------------------------------------------------------------------
    print("\n--- Per-Regime Evaluation ---")
    irm.eval()
    with torch.no_grad():
        for env in environments:
            pred = irm(env.x)
            mse = F.mse_loss(pred, env.y).item()
            # Hit rate
            hit = (torch.sign(pred) == torch.sign(env.y)).float().mean().item()
            print(f"  {env.name}: MSE={mse:.5f}, hit_rate={hit:.3f}")

    # ------------------------------------------------------------------
    # 4. Compare: plain ERM baseline
    # ------------------------------------------------------------------
    print("\n--- Baseline (Plain ERM) ---")
    erm_model = InvariantRiskMinimization(IRMConfig(
        input_size=8, hidden_size=16, output_size=1,
        lambda_irm=0.0, warmup_steps=10**9,  # never turn on IRM
    ))
    opt_erm = torch.optim.Adam(erm_model.parameters(), lr=5e-3)
    for step in range(200):
        loss, _ = erm_model.compute_loss(environments, step=step)
        opt_erm.zero_grad()
        loss.backward()
        opt_erm.step()

    erm_model.eval()
    with torch.no_grad():
        for env in environments:
            pred = erm_model(env.x)
            hit = (torch.sign(pred) == torch.sign(env.y)).float().mean().item()
            print(f"  {env.name}: ERM hit_rate={hit:.3f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
