"""Example 21: Sparse Feature Circuits + SHIFT Ablation.

Discovers feature-level causal circuits where nodes are SAE features
(not attention heads or MLPs). Then demonstrates SHIFT (Spurious
Human-Interpretable Feature Trimming) - ablating features that encode
spurious correlations to debias the model without retraining.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.circuit_discovery import (
    SparseFeatureCircuitFinder,
    SHIFTAblator,
)


def main() -> None:
    print("=" * 60)
    print("Sparse Feature Circuits + SHIFT Ablation")
    print("=" * 60)

    # Setup
    cfg = TransformerConfig(
        d_model=32, n_layers=3, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    # Attach SAEs at every residual stream site
    sae_cfg = SAEConfig(d_model=32, d_sae=64, device="cpu")
    feature_extractors = {
        f"blocks.{i}.hook_resid_post": StandardSAE(sae_cfg)
        for i in range(cfg.n_layers)
    }

    tokens = torch.randint(0, 100, (4, 10))
    metric_fn = lambda logits: logits[:, -1, :5].sum()

    # ------------------------------------------------------------------
    # 1. Discover the feature circuit
    # ------------------------------------------------------------------
    print("\n--- Discovering Sparse Feature Circuit ---")
    finder = SparseFeatureCircuitFinder(model, feature_extractors)
    circuit = finder.find_circuit(
        tokens, metric_fn,
        threshold=0.02,
        include_error_nodes=True,
    )
    print(f"Circuit: {circuit}")

    # ------------------------------------------------------------------
    # 2. Inspect nodes by layer
    # ------------------------------------------------------------------
    print("\n--- Nodes by Layer ---")
    for layer in range(cfg.n_layers):
        layer_nodes = circuit.get_features_at_layer(layer)
        feat_nodes = [n for n in layer_nodes if not n.is_error_node]
        err_nodes = [n for n in layer_nodes if n.is_error_node]
        print(
            f"  Layer {layer}: {len(feat_nodes)} feature nodes, "
            f"{len(err_nodes)} error nodes"
        )

    # ------------------------------------------------------------------
    # 3. Top features by attribution
    # ------------------------------------------------------------------
    print("\n--- Top Features by Attribution ---")
    top = circuit.get_top_features(k=8)
    for node in top:
        tag = "[ERROR]" if node.is_error_node else "[FEAT] "
        print(
            f"  {tag} {node.node_id}: layer={node.layer}, "
            f"feature={node.feature_idx}, attribution={node.attribution:.4f}"
        )

    # ------------------------------------------------------------------
    # 4. Edge analysis
    # ------------------------------------------------------------------
    print(f"\n--- Edge Analysis ({len(circuit.edges)} edges) ---")
    if circuit.edges:
        sorted_edges = sorted(
            circuit.edges, key=lambda e: abs(e.score), reverse=True,
        )
        print("Top 5 edges by absolute score:")
        for edge in sorted_edges[:5]:
            print(f"  {edge.source} -> {edge.target}: {edge.score:+.4f}")

    # ------------------------------------------------------------------
    # 5. SHIFT ablation - zero out "spurious" features
    # ------------------------------------------------------------------
    print("\n--- SHIFT Ablation ---")
    ablator = SHIFTAblator(model, feature_extractors)

    # Simulate identifying spurious features (in practice these come
    # from human inspection of feature dashboards)
    spurious = {
        "blocks.0.hook_resid_post": [0, 1, 2, 3],
        "blocks.1.hook_resid_post": [10, 11, 12],
    }
    print(f"Ablating {sum(len(v) for v in spurious.values())} spurious features")

    report = ablator.evaluate_shift(tokens, spurious, metric_fn)
    print(f"Baseline metric: {report['baseline_metric']:.4f}")
    print(f"After SHIFT:     {report['shift_metric']:.4f}")
    print(f"Absolute change: {report['absolute_change']:+.4f}")
    print(f"Relative change: {report['relative_change']:+.4f}")

    # ------------------------------------------------------------------
    # 6. Compare SHIFT vs no ablation
    # ------------------------------------------------------------------
    print("\n--- SHIFT Output Comparison ---")
    baseline_logits = model(tokens)
    shifted_logits = ablator.run_with_shift(tokens, spurious)
    diff_norm = (baseline_logits - shifted_logits).norm().item()
    print(f"Logit difference norm: {diff_norm:.4f}")
    print(f"Max per-token diff: {(baseline_logits - shifted_logits).abs().max().item():.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
