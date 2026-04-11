"""Example 11: Feature Universality Testing

Tests whether independently trained models learn the same features.
Demonstrates CKA, mutual nearest neighbor matching, and comprehensive
feature correspondence analysis.

Open hypothesis: The "Platonic Representation Hypothesis" proposes that
different neural networks converge on similar representations. We test
this by comparing SAE features across independent training runs.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.universality import (
    CKA,
    linear_cka,
    kernel_cka,
    FeatureMatcher,
    MutualNearestNeighbors,
)


def main():
    print("=" * 60)
    print("Feature Universality Testing")
    print("=" * 60)

    # Create two small models (simulating independent training runs)
    cfg = TransformerConfig(
        d_model=64, n_layers=2, n_heads=2,
        d_vocab=200, n_ctx=32, device="cpu",
    )
    model_a = HookedTransformer(cfg)
    model_b = HookedTransformer(cfg)

    # Shared evaluation data
    tokens = torch.randint(0, 200, (20, 16))

    # ------------------------------------------------------------------
    # 1. CKA: Compare layer-wise representations
    # ------------------------------------------------------------------
    print("\n--- CKA Layer Comparison ---")
    _, cache_a = model_a.run_with_cache(tokens)
    _, cache_b = model_b.run_with_cache(tokens)

    # Select residual stream activations
    layer_acts_a = {
        f"layer_{i}": cache_a[f"blocks.{i}.hook_resid_post"]
        for i in range(cfg.n_layers)
    }
    layer_acts_b = {
        f"layer_{i}": cache_b[f"blocks.{i}.hook_resid_post"]
        for i in range(cfg.n_layers)
    }

    cka = CKA(kernel="linear")
    matrix, names_a, names_b = cka.similarity_matrix(layer_acts_a, layer_acts_b)

    print("CKA similarity matrix (layers x layers):")
    for i, na in enumerate(names_a):
        row = " ".join(f"{matrix[i, j]:.3f}" for j in range(len(names_b)))
        print(f"  {na}: [{row}]")

    # ------------------------------------------------------------------
    # 2. Linear vs Kernel CKA
    # ------------------------------------------------------------------
    print("\n--- Linear vs Kernel CKA ---")
    acts_a = cache_a["blocks.0.hook_resid_post"].reshape(-1, cfg.d_model)
    acts_b = cache_b["blocks.0.hook_resid_post"].reshape(-1, cfg.d_model)

    lin_result = linear_cka(acts_a, acts_b)
    kern_result = kernel_cka(acts_a, acts_b)
    print(f"Linear CKA: {lin_result.score:.4f}")
    print(f"Kernel CKA: {kern_result.score:.4f}")

    # ------------------------------------------------------------------
    # 3. SAE Feature Matching with MNN
    # ------------------------------------------------------------------
    print("\n--- Mutual Nearest Neighbor Feature Matching ---")
    sae_cfg = SAEConfig(d_model=64, d_sae=128, device="cpu")
    sae_a = StandardSAE(sae_cfg)
    sae_b = StandardSAE(sae_cfg)

    mnn = MutualNearestNeighbors(threshold=0.3)
    result = mnn.find_pairs(sae_a.W_dec.data, sae_b.W_dec.data)

    print(f"MNN pairs found: {len(result.pairs)}")
    print(f"Fraction matched: {result.fraction_matched:.3f}")
    print(f"Mean similarity: {result.mean_similarity:.4f}")
    print(f"Unmatched in A: {len(result.unmatched_a)}")
    print(f"Unmatched in B: {len(result.unmatched_b)}")

    # ------------------------------------------------------------------
    # 4. Stability Across Seeds
    # ------------------------------------------------------------------
    print("\n--- Feature Stability Across Seeds ---")
    feature_sets = [StandardSAE(sae_cfg).W_dec.data for _ in range(3)]
    stability = mnn.stability_across_seeds(feature_sets)
    print(f"Mean fraction matched: {stability['mean_fraction_matched']:.3f}")
    print(f"Mean similarity: {stability['mean_similarity']:.4f}")
    print(f"Universal features (matched in all pairs): {stability['n_universal']}")

    # ------------------------------------------------------------------
    # 5. Comprehensive Feature Matching
    # ------------------------------------------------------------------
    print("\n--- Comprehensive Feature Matcher ---")
    matcher = FeatureMatcher(cka_kernel="linear", mnn_threshold=0.3)
    correspondence = matcher.compare_sae_features(
        sae_a.W_dec.data, sae_b.W_dec.data
    )
    print(f"Universality score: {correspondence.universality_score:.4f}")
    print(f"Mean CKA: {correspondence.mean_cka:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
