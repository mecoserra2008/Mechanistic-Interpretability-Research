"""Example 18: Crosscoders for Model Diffing.

Trains a sparse crosscoder to jointly reconstruct activations from two
different models (e.g., base vs fine-tuned). The per-feature decoder
norms at each site reveal which features are shared between models and
which are specific to one model.

This is the key tool for model diffing: understanding what changed during
fine-tuning without being confused by the normal variation between runs.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import Crosscoder, CrosscoderConfig, CrosscoderTrainer


def main() -> None:
    print("=" * 60)
    print("Crosscoders for Model Diffing")
    print("=" * 60)

    # Create two "models" (simulating base vs fine-tuned)
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    base_model = HookedTransformer(cfg)
    ft_model = HookedTransformer(cfg)

    # Slightly perturb ft_model to simulate fine-tuning
    with torch.no_grad():
        for p in ft_model.parameters():
            p.add_(torch.randn_like(p) * 0.1)

    # ------------------------------------------------------------------
    # 1. Collect paired activations from both models
    # ------------------------------------------------------------------
    print("\n--- Collecting Paired Activations ---")
    hook_name = "blocks.1.hook_resid_post"
    batches = []
    for _ in range(30):
        tokens = torch.randint(0, 100, (8, 12))
        _, base_cache = base_model.run_with_cache(tokens)
        _, ft_cache = ft_model.run_with_cache(tokens)
        base_act = base_cache[hook_name].reshape(-1, 32)
        ft_act = ft_cache[hook_name].reshape(-1, 32)
        batches.append([base_act, ft_act])
    print(f"Collected {len(batches)} batches of paired activations")

    # ------------------------------------------------------------------
    # 2. Train the crosscoder
    # ------------------------------------------------------------------
    print("\n--- Training Crosscoder ---")
    cc_cfg = CrosscoderConfig(
        d_model=32,
        d_sae=64,
        n_sites=2,
        l1_coeff=1e-3,
        lr=1e-2,
        site_names=["base", "fine_tuned"],
    )
    crosscoder = Crosscoder(cc_cfg)
    trainer = CrosscoderTrainer(crosscoder)

    losses = trainer.train(batches, verbose=False)
    print(f"Initial loss: {losses[0]['total_loss']:.4f}")
    print(f"Final loss:   {losses[-1]['total_loss']:.4f}")
    print(f"Final L0:     {losses[-1]['l0']:.2f}")
    print(f"MSE site 0:   {losses[-1]['mse_site_0']:.4f}")
    print(f"MSE site 1:   {losses[-1]['mse_site_1']:.4f}")

    # ------------------------------------------------------------------
    # 3. Analyze model diff
    # ------------------------------------------------------------------
    print("\n--- Model Diff Analysis ---")
    report = crosscoder.analyze_model_diff(
        shared_threshold=0.15,
        specific_threshold=0.65,
    )
    print(f"Shared features:       {report.n_shared}")
    print(f"Base-only features:    {report.n_site_specific[0]}")
    print(f"Fine-tuned-only feats: {report.n_site_specific[1]}")

    # ------------------------------------------------------------------
    # 4. Diff score distribution
    # ------------------------------------------------------------------
    print("\n--- Per-Feature Diff Scores ---")
    print("(diff score: 0 = perfectly shared, 1 = fully site-specific)")
    print(f"Mean diff score:  {report.diff_scores.mean().item():.4f}")
    print(f"Max diff score:   {report.diff_scores.max().item():.4f}")

    top_specific = report.diff_scores.argsort(descending=True)[:5].tolist()
    print("\nTop 5 most site-specific features:")
    for feat_idx in top_specific:
        norms = crosscoder.site_decoder_norms(feat_idx)
        rel = report.relative_norms[:, feat_idx]
        print(
            f"  Feature {feat_idx:3d}: diff={report.diff_scores[feat_idx]:.3f}, "
            f"norms=[{norms[0]:.3f}, {norms[1]:.3f}], "
            f"rel=[{rel[0]:.3f}, {rel[1]:.3f}]"
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
