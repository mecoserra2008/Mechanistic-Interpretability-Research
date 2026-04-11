"""Example 17: Feature Steering & Intervention

Demonstrates using SAE features for targeted model behavior modification:
1. Activation steering: add/subtract feature directions in the residual stream
2. Feature clamping: force specific features to target activation levels
3. Compositionality testing: do steering effects combine linearly?
4. Optimal coefficient search: find the best intervention strength

Key hypothesis: SAE-based steering is more precise than raw activation
addition because SAE features correspond to monosemantic concepts.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.steering import (
    ActivationSteerer,
    SteeringConfig,
    FeatureClamper,
)
from mech_interp.steering.feature_clamping import ClampSpec


def main():
    print("=" * 60)
    print("Feature Steering & Intervention")
    print("=" * 60)

    # Setup
    cfg = TransformerConfig(
        d_model=64, n_layers=2, n_heads=2,
        d_vocab=200, n_ctx=32, device="cpu",
    )
    model = HookedTransformer(cfg)

    sae_cfg = SAEConfig(d_model=64, d_sae=128, device="cpu")
    sae = StandardSAE(sae_cfg)

    tokens = torch.randint(0, 200, (2, 16))
    metric_fn = lambda logits: logits[:, -1, :20].sum()

    # ------------------------------------------------------------------
    # 1. Activation Steering
    # ------------------------------------------------------------------
    print("\n--- Activation Steering ---")
    steerer = ActivationSteerer(model, sae, metric_fn)

    # Steer feature 0 with increasing coefficients
    print(f"{'Coeff':>8} {'Metric':>10} {'Change':>10} {'KL Div':>10}")
    print("-" * 42)
    for coeff in [-5.0, -2.0, 0.0, 2.0, 5.0]:
        config = SteeringConfig(
            feature_indices=[0],
            coefficients=[coeff],
            hook_point="blocks.0.hook_resid_post",
        )
        result = steerer.evaluate_steering(tokens, config)
        print(
            f"{coeff:8.1f} {result.steered_metric:10.2f} "
            f"{result.metric_change:10.2f} {result.kl_divergence:10.4f}"
        )

    # ------------------------------------------------------------------
    # 2. Side Effects Analysis
    # ------------------------------------------------------------------
    print("\n--- Side Effects of Steering ---")
    config = SteeringConfig(
        feature_indices=[0],
        coefficients=[5.0],
        hook_point="blocks.0.hook_resid_post",
    )
    result = steerer.evaluate_steering(tokens, config)
    print(f"Steering vector norm: {result.steering_vector_norm:.4f}")
    for key, val in result.side_effects.items():
        print(f"  {key}: {val:.6f}")

    # ------------------------------------------------------------------
    # 3. Compositionality Test
    # ------------------------------------------------------------------
    print("\n--- Compositionality Test ---")
    configs = [
        SteeringConfig(
            feature_indices=[i],
            coefficients=[3.0],
            hook_point="blocks.0.hook_resid_post",
        )
        for i in range(3)
    ]
    comp_result = steerer.test_compositionality(tokens, configs)
    print(f"Sum of individual effects: {comp_result['individual_effects']:.4f}")
    print(f"Combined effect:           {comp_result['combined_effect']:.4f}")
    print(f"Linearity score:           {comp_result['linearity_score']:.4f}")
    if abs(comp_result['linearity_score'] - 1.0) < 0.2:
        print("  -> Effects are approximately linear (features are independent)")
    else:
        print("  -> Effects are non-linear (features interact)")

    # ------------------------------------------------------------------
    # 4. Feature Clamping
    # ------------------------------------------------------------------
    print("\n--- Feature Clamping ---")
    clamper = FeatureClamper(
        model, sae,
        hook_point="blocks.0.hook_resid_post",
        metric_fn=metric_fn,
    )

    # Clamp feature 0 to different values
    print(f"{'Value':>8} {'Metric':>10} {'Change':>10} {'KL Div':>10}")
    print("-" * 42)
    for val in [0.0, 1.0, 5.0, 10.0]:
        specs = [ClampSpec(feature_idx=0, value=val, mode="set")]
        result = clamper.evaluate_clamping(tokens, specs)
        print(
            f"{val:8.1f} {result.clamped_metric:10.2f} "
            f"{result.metric_change:10.2f} {result.kl_divergence:10.4f}"
        )

    # ------------------------------------------------------------------
    # 5. Feature Importance Scan
    # ------------------------------------------------------------------
    print("\n--- Feature Importance Scan (via clamping to 0) ---")
    impacts = clamper.scan_features(tokens, list(range(10)))
    sorted_impacts = sorted(impacts.items(), key=lambda x: x[1], reverse=True)
    for idx, impact in sorted_impacts[:10]:
        bar = "*" * int(impact * 10)
        print(f"  Feature {idx:3d}: impact={impact:.4f} {bar}")

    # ------------------------------------------------------------------
    # 6. Optimal Coefficient Search
    # ------------------------------------------------------------------
    print("\n--- Optimal Coefficient Search ---")
    target = 0.0
    optimal = steerer.find_optimal_coefficient(
        tokens,
        feature_idx=0,
        hook_point="blocks.0.hook_resid_post",
        target_metric=target,
        coeff_range=(-10.0, 10.0),
        n_steps=20,
    )
    print(f"Target metric: {target}")
    print(f"Optimal coefficient: {optimal:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
