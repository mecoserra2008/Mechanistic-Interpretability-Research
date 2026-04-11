"""Example 19: Feature-Level Attribution Graphs (Circuit Tracing).

Builds a feature-level computational graph that traces how active
transcoder/SAE features at each layer contributed to the target output.
This is the 'circuit tracing' technique Anthropic used on Claude 3.5
Haiku to explain multi-step behaviors.

The result is a DAG whose nodes are active dictionary features at
specific (layer, position) coordinates and whose edges carry linearized
attribution scores.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.circuit_discovery import AttributionGraphBuilder


def main() -> None:
    print("=" * 60)
    print("Feature-Level Attribution Graphs (Circuit Tracing)")
    print("=" * 60)

    # Setup
    cfg = TransformerConfig(
        d_model=32, n_layers=3, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    model = HookedTransformer(cfg)

    # Attach SAEs at residual stream after every layer
    sae_cfg = SAEConfig(d_model=32, d_sae=64, device="cpu")
    feature_extractors = {
        f"blocks.{i}.hook_resid_post": StandardSAE(sae_cfg)
        for i in range(cfg.n_layers)
    }
    print(f"Attached SAEs at {len(feature_extractors)} sites")

    # ------------------------------------------------------------------
    # 1. Build the attribution graph
    # ------------------------------------------------------------------
    print("\n--- Building Attribution Graph ---")
    builder = AttributionGraphBuilder(
        model, feature_extractors, activation_threshold=0.01,
    )

    tokens = torch.randint(0, 100, (1, 10))
    metric_fn = lambda logits: logits[0, -1, :5].sum()

    graph = builder.build(
        tokens,
        metric_fn,
        max_features_per_site=10,
        edge_threshold=0.001,
    )
    print(f"Graph: {graph}")
    print(f"Active features per layer:")
    for layer in range(cfg.n_layers):
        count = sum(1 for n in graph.nodes.values() if n.layer == layer)
        print(f"  Layer {layer}: {count} features")

    # ------------------------------------------------------------------
    # 2. Examine the highest-attribution nodes
    # ------------------------------------------------------------------
    print("\n--- Top Feature Nodes by Activation ---")
    top_nodes = sorted(
        graph.nodes.values(),
        key=lambda n: abs(n.activation),
        reverse=True,
    )[:10]
    for node in top_nodes:
        print(
            f"  {node.node_id}: layer={node.layer}, "
            f"pos={node.position}, act={node.activation:.3f}"
        )

    # ------------------------------------------------------------------
    # 3. Prune to interpretable graph
    # ------------------------------------------------------------------
    print("\n--- Pruned Graph (threshold=0.01) ---")
    pruned = graph.prune_by_score(threshold=0.01)
    print(f"Before pruning: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
    print(f"After pruning:  {len(pruned.nodes)} nodes, {len(pruned.edges)} edges")

    # ------------------------------------------------------------------
    # 4. Top paths to targets
    # ------------------------------------------------------------------
    print("\n--- Top Attribution Paths ---")
    if pruned.target_node_ids:
        target_id = pruned.target_node_ids[0]
        paths = pruned.top_k_paths(target_id, k=3)
        print(f"Paths to target {target_id}:")
        for i, path in enumerate(paths):
            chain = " -> ".join([e.source for e in path] + [path[-1].target])
            scores = [f"{e.score:.3f}" for e in path]
            print(f"  Path {i}: {chain}")
            print(f"    Edge scores: {scores}")
    else:
        print("(no targets detected; try increasing max_features_per_site)")

    # ------------------------------------------------------------------
    # 5. Convert to component-level circuit
    # ------------------------------------------------------------------
    print("\n--- Component-Level Projection ---")
    circuit = graph.to_circuit()
    print(f"Derived circuit: {circuit}")
    print(f"Component nodes: {list(circuit.nodes)[:5]}...")

    print("\nDone!")


if __name__ == "__main__":
    main()
