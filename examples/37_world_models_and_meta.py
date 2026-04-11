"""Example 37: World models and meta-learning for few-shot adaptation.

Demonstrates two complementary approaches to sample-efficient learning:

1. **DreamerV3-style latent world model**: learns a compact representation
   of price dynamics that can be used for imagination-based planning.
2. **Reptile meta-learning**: trains a single base model that can be
   fine-tuned with a few gradient steps to adapt to a new market regime.
"""

import torch
import torch.nn as nn

from mech_interp.world_models import (
    LatentWorldModel, DreamerConfig,
    Reptile, MetaLearningConfig,
)
from mech_interp.trading.data import (
    geometric_brownian_motion, compute_log_returns,
    generate_regime_environments,
)


def main() -> None:
    print("=" * 60)
    print("World Models + Meta-Learning")
    print("=" * 60)

    torch.manual_seed(7)

    # ------------------------------------------------------------------
    # 1. DreamerV3-style latent world model on price series
    # ------------------------------------------------------------------
    print("\n--- DreamerV3 Latent World Model ---")
    # Generate a small dataset of price sequences
    n_seq = 32
    seq_len = 20
    prices = geometric_brownian_motion(
        n_steps=seq_len + 1, n_paths=n_seq, seed=0,
    )
    log_returns = compute_log_returns(prices).unsqueeze(-1)  # (n_seq, seq_len, 1)

    # Add some extra features
    features = torch.cat([
        log_returns,
        log_returns.pow(2),
        torch.cummax(log_returns, dim=1).values,
        torch.cummin(log_returns, dim=1).values,
    ], dim=-1)
    print(f"Data shape: {features.shape}")

    cfg = DreamerConfig(
        obs_size=4, deter_size=16, stoch_size=8, hidden_size=16,
    )
    world_model = LatentWorldModel(cfg)
    opt = torch.optim.Adam(world_model.parameters(), lr=5e-3)

    for epoch in range(60):
        opt.zero_grad()
        loss = world_model(features)
        loss.backward()
        opt.step()
        if epoch % 15 == 0:
            print(f"  epoch {epoch:3d}: loss={loss.item():.5f}")

    # Imagine future trajectories
    print("\n--- Imagining Future Trajectories ---")
    context = features[:4, :10, :]  # first 10 steps of 4 sequences
    with torch.no_grad():
        imagined = world_model.imagine_future(context, horizon=10)
    print(f"Imagined shape: {imagined.shape}")
    print(f"First imagined obs: {imagined[0, 0].tolist()}")

    # ------------------------------------------------------------------
    # 2. Reptile meta-learning across regimes
    # ------------------------------------------------------------------
    print("\n--- Reptile Meta-Learning Across Regimes ---")
    base_model = nn.Sequential(
        nn.Linear(8, 16),
        nn.GELU(),
        nn.Linear(16, 1),
    )

    reptile = Reptile(
        base_model,
        MetaLearningConfig(
            inner_lr=1e-2, meta_lr=1e-3,
            n_inner_steps=3, reptile_epsilon=0.2,
        ),
        lambda p, t: ((p - t) ** 2).mean(),
    )

    # Build one "task" per regime
    dataset = generate_regime_environments(
        n_steps=200, n_paths=4, lookback=8, seed=11,
    )
    regime_tasks = []
    for r in range(dataset.n_regimes):
        x_r, y_r = dataset.filter_by_regime(r)
        if x_r.size(0) > 0:
            regime_tasks.append((x_r, y_r))
    print(f"Meta-tasks: {len(regime_tasks)} regimes")

    # Meta-train for a few epochs
    for epoch in range(30):
        loss = reptile.meta_step(regime_tasks)
        if epoch % 10 == 0:
            print(f"  meta-epoch {epoch:3d}: avg task loss={loss:.5f}")

    # ------------------------------------------------------------------
    # 3. Few-shot adaptation to a "new" regime
    # ------------------------------------------------------------------
    print("\n--- Few-Shot Adaptation to New Regime ---")
    new_dataset = generate_regime_environments(
        n_steps=150, n_paths=2, lookback=8,
        regimes=[{"mu": 0.3, "sigma": 0.4}],  # extreme bull/high-vol
        seed=23,
    )
    x_new = new_dataset.x[:20]  # only 20 samples!
    y_new = new_dataset.y[:20]

    # Baseline: use meta-trained model directly
    with torch.no_grad():
        baseline_pred = base_model(x_new)
        baseline_mse = ((baseline_pred - y_new) ** 2).mean().item()

    # Fine-tune for 5 steps on the 20 samples
    tuned_model = nn.Sequential(
        nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1),
    )
    tuned_model.load_state_dict(base_model.state_dict())
    tune_opt = torch.optim.SGD(tuned_model.parameters(), lr=1e-2)
    for _ in range(5):
        tune_opt.zero_grad()
        loss = ((tuned_model(x_new) - y_new) ** 2).mean()
        loss.backward()
        tune_opt.step()

    with torch.no_grad():
        tuned_pred = tuned_model(x_new)
        tuned_mse = ((tuned_pred - y_new) ** 2).mean().item()

    print(f"Baseline MSE:       {baseline_mse:.6f}")
    print(f"Few-shot tuned MSE: {tuned_mse:.6f}")
    print(f"Improvement:        {(baseline_mse - tuned_mse) / baseline_mse * 100:.1f}%")

    print("\nDone!")


if __name__ == "__main__":
    main()
