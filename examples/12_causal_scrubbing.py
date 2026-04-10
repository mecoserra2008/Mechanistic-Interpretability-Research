"""Example 12: Causal Scrubbing for Circuit Hypothesis Testing

Demonstrates how to use causal scrubbing to rigorously test whether
a proposed circuit hypothesis accurately describes how a model computes
a specific behavior.

Key insight: Unlike standard activation patching (which only tests
component importance), causal scrubbing tests the *compositional
structure* of the computation by resampling according to equivalence
classes.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.causal_scrubbing import (
    ComputationNode,
    ComputationGraph,
    CausalScrubber,
)


def main():
    print("=" * 60)
    print("Causal Scrubbing: Circuit Hypothesis Testing")
    print("=" * 60)

    # Create a small model
    cfg = TransformerConfig(
        d_model=64, n_layers=2, n_heads=2,
        d_vocab=200, n_ctx=32, device="cpu",
    )
    model = HookedTransformer(cfg)

    # ------------------------------------------------------------------
    # 1. Define a circuit hypothesis
    # ------------------------------------------------------------------
    print("\n--- Building Circuit Hypothesis ---")

    hypothesis = ComputationGraph()

    # Hypothesis: attention heads at layer 0 and the MLP at layer 1
    # are the key components for our target behavior
    hypothesis.add_node(ComputationNode(
        name="blocks.0.attn.hook_result",
        correspondence_fn=lambda x: "same_class",
    ))
    hypothesis.add_node(ComputationNode(
        name="blocks.1.mlp.hook_post",
        correspondence_fn=lambda x: "same_class",
        parents=["blocks.0.attn.hook_result"],
    ))
    hypothesis.set_output_node("blocks.1.mlp.hook_post")

    # Validate the hypothesis
    issues = hypothesis.validate()
    if issues:
        print(f"Hypothesis issues: {issues}")
    else:
        print("Hypothesis validated successfully")

    print(f"Hypothesis: {hypothesis}")
    print(f"Nodes: {list(hypothesis.nodes.keys())}")

    # ------------------------------------------------------------------
    # 2. Run causal scrubbing
    # ------------------------------------------------------------------
    print("\n--- Running Causal Scrubbing ---")

    # Metric: sum of logits at last position for first 10 vocab items
    metric_fn = lambda logits: logits[:, -1, :10].sum()

    scrubber = CausalScrubber(model, hypothesis, metric_fn)

    reference_tokens = torch.randint(0, 200, (2, 16))
    scrub_dataset = torch.randint(0, 200, (8, 16))

    result = scrubber.scrub(
        reference_tokens, scrub_dataset,
        threshold=0.5, n_samples=4,
    )

    print(f"Reference metric: {result.reference_metric:.4f}")
    print(f"Scrubbed metric:  {result.scrubbed_metric:.4f}")
    print(f"Random scrub:     {result.random_scrub_metric:.4f}")
    print(f"Loss recovered:   {result.loss_recovered:.4f}")
    print(f"Hypothesis passes (>0.5): {result.hypothesis_passes}")

    # ------------------------------------------------------------------
    # 3. Per-node importance
    # ------------------------------------------------------------------
    print("\n--- Per-Node Importance ---")
    for node_name, importance in sorted(
        result.per_node_importance.items(),
        key=lambda x: x[1], reverse=True,
    ):
        print(f"  {node_name}: {importance:.4f}")

    # ------------------------------------------------------------------
    # 4. Topological analysis
    # ------------------------------------------------------------------
    print("\n--- Topological Order ---")
    order = hypothesis.topological_sort()
    for i, name in enumerate(order):
        node = hypothesis.get_node(name)
        parents = ", ".join(node.parents) if node.parents else "none"
        print(f"  {i}. {name} (parents: {parents})")

    print("\nDone!")


if __name__ == "__main__":
    main()
