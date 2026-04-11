"""Example 23: Advanced SAE architectures (Gated, Matryoshka, End-to-End).

Demonstrates three frontier SAE architectures:

1. Gated SAE: separates feature detection from magnitude, eliminating
   the shrinkage bias of L1-penalized SAEs.
2. Matryoshka SAE: nested feature hierarchy with natural importance
   ordering.
3. End-to-End SAE: trained with downstream KL loss instead of MSE.
"""

import torch

from mech_interp.sae import (
    SAEConfig, GatedSAE, MatryoshkaSAE, EndToEndSAE,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


def main() -> None:
    print("=" * 60)
    print("Advanced SAE Architectures")
    print("=" * 60)

    cfg = SAEConfig(d_model=32, d_sae=64, l1_coeff=1e-3, device="cpu")
    acts = torch.randn(200, 32)

    # ------------------------------------------------------------------
    # 1. Gated SAE
    # ------------------------------------------------------------------
    print("\n--- Gated SAE ---")
    gated = GatedSAE(cfg)
    optimizer = torch.optim.Adam(gated.parameters(), lr=1e-2)
    for step in range(100):
        _, _, loss = gated(acts)
        optimizer.zero_grad()
        loss["total_loss"].backward()
        optimizer.step()
    print(f"MSE:      {loss['mse_loss'].item():.4f}")
    print(f"Aux loss: {loss['aux_loss'].item():.4f}")
    print(f"L1:       {loss['l1_loss'].item():.4f}")
    print(f"L0:       {loss['l0'].item():.2f}")

    # ------------------------------------------------------------------
    # 2. Matryoshka SAE
    # ------------------------------------------------------------------
    print("\n--- Matryoshka SAE ---")
    matryoshka = MatryoshkaSAE(cfg, nested_sizes=[8, 16, 32, 64])
    optimizer = torch.optim.Adam(matryoshka.parameters(), lr=1e-2)
    for step in range(100):
        _, _, loss = matryoshka(acts)
        optimizer.zero_grad()
        loss["total_loss"].backward()
        optimizer.step()
    print(f"Nested sizes: {matryoshka.nested_sizes}")
    print("Per-level MSE:")
    for size in matryoshka.nested_sizes:
        print(f"  m={size:3d}: {loss[f'mse_m{size}'].item():.4f}")
    importance = matryoshka.get_feature_importance()
    print(f"Feature importance rank (lower = more important): {importance[:5].tolist()}")

    # ------------------------------------------------------------------
    # 3. End-to-End SAE
    # ------------------------------------------------------------------
    print("\n--- End-to-End SAE ---")
    model_cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(model_cfg)
    e2e = EndToEndSAE(cfg, model, hook_point="blocks.0.hook_resid_post")
    tokens = torch.randint(0, 100, (4, 12))
    e2e_loss = e2e.compute_e2e_loss(tokens)
    print(f"KL loss:    {e2e_loss['kl_loss'].item():.6f}")
    print(f"Proxy MSE:  {e2e_loss['mse_loss'].item():.6f}")
    print(f"L1:         {e2e_loss['l1_loss'].item():.4f}")
    print(f"L0:         {e2e_loss['l0'].item():.2f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
