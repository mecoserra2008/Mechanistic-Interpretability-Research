"""Example 15: Automated Interpretability Pipeline

Demonstrates programmatic scoring and validation of SAE features
without requiring human evaluation. Tests whether features are:
1. Sharp (bimodal activation distribution)
2. Specific (concentrated decoder weights)
3. Consistent (fire on similar inputs)
4. Monosemantic (not polysemantic)

Also detects structural activation patterns: positional, frequency,
contextual, compositional, and inhibitory features.
"""

import torch

from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.auto_interp import (
    InterpretabilityScorer,
    PatternDetector,
)


def main():
    print("=" * 60)
    print("Automated Interpretability Pipeline")
    print("=" * 60)

    # Create SAE and generate test data
    cfg = SAEConfig(d_model=32, d_sae=64, l1_coeff=1e-3, device="cpu")
    sae = StandardSAE(cfg)

    # Generate structured activations (batch x seq x d_model)
    activations_2d = torch.randn(200, 32)
    activations_3d = torch.randn(20, 10, 32)

    # ------------------------------------------------------------------
    # 1. Score all features
    # ------------------------------------------------------------------
    print("\n--- Feature Interpretability Scores ---")
    scorer = InterpretabilityScorer(sae)
    reports = scorer.score_all_features(activations_2d, top_k=10)

    print(f"{'Idx':>4} {'Sharp':>6} {'Spec':>6} {'Cons':>6} {'Recon':>6} "
          f"{'Poly':>6} {'Score':>6} {'Rate':>6}")
    print("-" * 52)
    for r in reports[:10]:
        print(
            f"{r.feature_idx:4d} {r.sharpness_score:6.3f} "
            f"{r.specificity_score:6.3f} {r.consistency_score:6.3f} "
            f"{r.reconstruction_score:6.3f} {r.polysemanticity_score:6.3f} "
            f"{r.composite_score:6.3f} {r.firing_rate:6.3f}"
        )

    # ------------------------------------------------------------------
    # 2. Score a single feature in detail
    # ------------------------------------------------------------------
    print("\n--- Detailed Feature Analysis ---")
    if reports:
        best = reports[0]
        print(f"Best feature: {best.feature_idx}")
        print(f"  Sharpness:       {best.sharpness_score:.4f} (bimodal activation)")
        print(f"  Specificity:     {best.specificity_score:.4f} (concentrated weights)")
        print(f"  Consistency:     {best.consistency_score:.4f} (similar activating inputs)")
        print(f"  Reconstruction:  {best.reconstruction_score:.4f} (meaningful contribution)")
        print(f"  Polysemanticity: {best.polysemanticity_score:.4f} (lower = better)")
        print(f"  Composite:       {best.composite_score:.4f}")
        print(f"  Firing rate:     {best.firing_rate:.4f}")
        print(f"  Mean activation: {best.mean_activation:.4f}")

    # ------------------------------------------------------------------
    # 3. Pattern detection
    # ------------------------------------------------------------------
    print("\n--- Structural Pattern Detection ---")
    detector = PatternDetector(sae)
    patterns = detector.detect_all_patterns(activations_3d)

    # Count pattern types
    pattern_counts: dict = {}
    for p in patterns:
        pattern_counts[p.pattern_type] = pattern_counts.get(p.pattern_type, 0) + 1

    print("Pattern type distribution:")
    for ptype, count in sorted(pattern_counts.items()):
        print(f"  {ptype}: {count}")

    # Show top patterns by confidence
    patterns.sort(key=lambda p: p.confidence, reverse=True)
    print("\nTop patterns by confidence:")
    for p in patterns[:8]:
        details = ", ".join(f"{k}={v:.2f}" for k, v in p.details.items())
        print(f"  Feature {p.feature_idx}: {p.pattern_type} "
              f"(conf={p.confidence:.3f}) [{details}]")

    print("\nDone!")


if __name__ == "__main__":
    main()
