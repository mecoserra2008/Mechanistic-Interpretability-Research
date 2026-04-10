"""Example 13: SAE Feature Absorption & Splitting Detection

Demonstrates detection of two key failure modes in trained SAEs:
1. Feature absorption: one feature subsumes another's function
2. Feature splitting: a single concept fractures across many features

These phenomena compromise SAE interpretability because:
- Absorbed features appear monosemantic but carry hidden information
- Split features require tracking a constellation of features for one concept
"""

import torch

from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.sae.absorption import AbsorptionDetector


def main():
    print("=" * 60)
    print("SAE Feature Absorption & Splitting Detection")
    print("=" * 60)

    # Create and manipulate an SAE to simulate absorption/splitting
    cfg = SAEConfig(d_model=32, d_sae=64, l1_coeff=1e-3, device="cpu")
    sae = StandardSAE(cfg)

    with torch.no_grad():
        # Simulate absorption: make features 0 and 1 very similar
        sae.W_dec.data[1] = sae.W_dec.data[0] * 0.95 + torch.randn(32) * 0.02

        # Simulate splitting: make features 10,11,12 all similar
        base_dir = torch.randn(32)
        base_dir = base_dir / base_dir.norm()
        sae.W_dec.data[10] = base_dir + torch.randn(32) * 0.05
        sae.W_dec.data[11] = base_dir + torch.randn(32) * 0.05
        sae.W_dec.data[12] = base_dir + torch.randn(32) * 0.05

    # Generate test activations
    activations = torch.randn(500, 32)

    # ------------------------------------------------------------------
    # 1. Run absorption detection
    # ------------------------------------------------------------------
    print("\n--- Running Absorption Detection ---")
    detector = AbsorptionDetector(
        sae,
        similarity_threshold=0.5,
        firing_rate_ratio=2.0,
    )
    report = detector.detect(activations)

    print(f"Dead features: {report.n_dead_features}")
    print(f"Rare features: {report.n_rare_features}")
    print(f"Absorption rate: {report.absorption_rate:.3f}")
    print(f"Splitting rate: {report.splitting_rate:.3f}")

    # ------------------------------------------------------------------
    # 2. Examine absorption candidates
    # ------------------------------------------------------------------
    print(f"\n--- Absorption Candidates ({len(report.absorption_candidates)}) ---")
    for i, candidate in enumerate(report.absorption_candidates[:5]):
        print(f"  Pair {i}: feature {candidate.absorber_idx} absorbed {candidate.absorbed_idx}")
        print(f"    Weight similarity: {candidate.weight_similarity:.4f}")
        print(f"    Activation overlap: {candidate.activation_overlap:.4f}")
        print(f"    Absorption score: {candidate.absorption_score:.4f}")
        print(f"    Absorber firing rate: {candidate.absorber_firing_rate:.4f}")
        print(f"    Absorbed firing rate: {candidate.absorbed_firing_rate:.4f}")

    # ------------------------------------------------------------------
    # 3. Examine split clusters
    # ------------------------------------------------------------------
    print(f"\n--- Split Clusters ({len(report.split_clusters)}) ---")
    for i, cluster in enumerate(report.split_clusters[:5]):
        print(f"  Cluster {i}: features {cluster.feature_indices}")
        print(f"    Mean pairwise similarity: {cluster.mean_pairwise_similarity:.4f}")
        print(f"    Joint firing rate: {cluster.joint_firing_rate:.4f}")
        print(f"    Individual firing rates: {[f'{r:.3f}' for r in cluster.individual_firing_rates]}")
        print(f"    Reconstruction improvement: {cluster.reconstruction_improvement:.2f}x")

    print("\nDone!")


if __name__ == "__main__":
    main()
