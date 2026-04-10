"""Example 05: Circuit Discovery with ACDC
============================================

This example demonstrates:
1. Building a Circuit manually (add_node, add_edge)
2. Using ACDCCircuitFinder to discover a circuit automatically
3. Verifying circuit minimality
4. Using EdgeAttribution for gradient-based edge scoring
5. Extracting attention and MLP sub-circuits

Reference: "Towards Automated Circuit Discovery" (Conmy et al., 2023)
"""

import torch
from mech_interp.models import TransformerConfig, HookedTransformer
from mech_interp.circuit_discovery import (
    ACDCCircuitFinder,
    EdgeAttribution,
    Circuit,
    CircuitSubgraph,
    verify_minimality,
)

# -------------------------------------------------------------------------
# 1. Manual circuit construction
# -------------------------------------------------------------------------
print("=== Manual Circuit Construction ===\n")

circuit = Circuit()

# Add nodes (representing hook points)
circuit.add_node("hook_embed", score=1.0)
circuit.add_node("blocks.0.attn.hook_result", score=0.8)
circuit.add_node("blocks.0.hook_resid_post", score=0.7)
circuit.add_node("blocks.1.attn.hook_result", score=0.9)
circuit.add_node("blocks.1.hook_resid_post", score=0.6)

# Add edges (connections between components)
circuit.add_edge("hook_embed", "blocks.0.attn.hook_result", score=0.5)
circuit.add_edge("blocks.0.attn.hook_result", "blocks.0.hook_resid_post", score=0.7)
circuit.add_edge("blocks.0.hook_resid_post", "blocks.1.attn.hook_result", score=0.8)
circuit.add_edge("blocks.1.attn.hook_result", "blocks.1.hook_resid_post", score=0.6)

print(f"Circuit: {circuit}")
print(f"  Nodes: {sorted(circuit.nodes)}")
print(f"  Edges: {sorted(circuit.edges)}")

# Query the graph
downstream = circuit.get_downstream("blocks.0.attn.hook_result")
upstream = circuit.get_upstream("blocks.1.attn.hook_result")
print(f"\n  Downstream of L0 attn: {downstream}")
print(f"  Upstream of L1 attn: {upstream}")

# Remove an edge and prune isolated nodes
circuit.remove_edge("blocks.1.attn.hook_result", "blocks.1.hook_resid_post")
print(f"\nAfter removing L1 attn -> L1 resid_post: {circuit}")
circuit.prune_isolated_nodes()
print(f"After pruning isolated nodes: {circuit}")

# -------------------------------------------------------------------------
# 2. ACDC Circuit Discovery
# -------------------------------------------------------------------------
print("\n=== ACDC Circuit Discovery ===\n")

cfg = TransformerConfig(
    d_model=64, n_layers=2, n_heads=2, d_vocab=100, n_ctx=32, device="cpu"
)
model = HookedTransformer(cfg)

# Create clean and corrupt token sequences
clean_tokens = torch.randint(0, cfg.d_vocab, (1, 16))
corrupt_tokens = torch.randint(0, cfg.d_vocab, (1, 16))

# Define a simple metric: logit at a specific position for a specific token
target_token = 42


def metric_fn(logits):
    """Return the logit for target_token at the last position."""
    return logits[0, -1, target_token]


# Run ACDC with a relatively high threshold for speed
# (In practice you'd use a lower threshold for more precise circuits)
finder = ACDCCircuitFinder(model, metric_fn=metric_fn, threshold=0.1)

print("Running ACDC circuit discovery...")
discovered_circuit = finder.find_circuit(clean_tokens, corrupt_tokens)
print(f"Discovered circuit: {discovered_circuit}")
print(f"  Nodes ({len(discovered_circuit.nodes)}):")
for node in sorted(discovered_circuit.nodes):
    score = discovered_circuit.node_scores.get(node, 0)
    print(f"    {node} (score={score:.4f})")

print(f"\n  Edges ({len(discovered_circuit.edges)}):")
for src, dst in sorted(discovered_circuit.edges):
    score = discovered_circuit.edge_scores.get((src, dst), 0)
    print(f"    {src} -> {dst} (score={score:.4f})")

# -------------------------------------------------------------------------
# 3. Verify circuit minimality
# -------------------------------------------------------------------------
print("\n=== Minimality Verification ===\n")

# Build a small circuit to verify
test_circuit = Circuit()
# Add a few key components
for node in list(discovered_circuit.nodes)[:6]:
    test_circuit.add_node(node)
for edge in list(discovered_circuit.edges)[:8]:
    test_circuit.add_edge(*edge)

if len(test_circuit.nodes) > 0:
    minimality_result = verify_minimality(
        test_circuit, model, clean_tokens, metric_fn, threshold=0.05
    )
    print(f"Is minimal: {minimality_result['is_minimal']}")
    print(f"Removable nodes: {minimality_result['removable_nodes']}")
    print(f"Removable edges: {minimality_result['removable_edges']}")

    # Show node importance
    print("\nNode importance scores:")
    for node, importance in sorted(minimality_result['node_importance'].items(),
                                     key=lambda x: -x[1]):
        print(f"  {node}: {importance:.4f}")

# -------------------------------------------------------------------------
# 4. Edge Attribution (gradient-based)
# -------------------------------------------------------------------------
print("\n=== Edge Attribution ===\n")

attr = EdgeAttribution()

# Gradient-based scoring (fast, approximate)
grad_scores = attr.score_edges_gradient(model, clean_tokens, metric_fn)
print(f"Gradient attribution scored {len(grad_scores)} edges")

# Show top 10 most important edges
top_edges = sorted(grad_scores.items(), key=lambda x: -x[1])[:10]
print("Top 10 edges by gradient attribution:")
for (src, dst), score in top_edges:
    print(f"  {src} -> {dst}: {score:.4f}")

# Patching-based scoring (slower, more exact)
patch_scores = attr.score_edges_patching(model, clean_tokens, corrupt_tokens, metric_fn)
print(f"\nPatching attribution scored {len(patch_scores)} edges")

top_edges_patch = sorted(patch_scores.items(), key=lambda x: -x[1])[:10]
print("Top 10 edges by patching attribution:")
for (src, dst), score in top_edges_patch:
    print(f"  {src} -> {dst}: {score:.4f}")

# -------------------------------------------------------------------------
# 5. Extract sub-circuits
# -------------------------------------------------------------------------
print("\n=== Sub-circuit Extraction ===\n")

if len(discovered_circuit.nodes) > 0:
    # Extract attention-only sub-circuit
    attn_circuit = CircuitSubgraph.extract_attention_circuit(discovered_circuit)
    print(f"Attention sub-circuit: {attn_circuit}")

    # Extract MLP-only sub-circuit
    mlp_circuit = CircuitSubgraph.extract_mlp_circuit(discovered_circuit)
    print(f"MLP sub-circuit: {mlp_circuit}")

    # Merge circuits
    merged = CircuitSubgraph.merge_circuits(attn_circuit, mlp_circuit)
    print(f"Merged (attn + MLP): {merged}")

    # Layer-specific extraction
    layer0_attn = CircuitSubgraph.extract_attention_circuit(discovered_circuit, layers=[0])
    print(f"Layer 0 attention: {layer0_attn}")

# -------------------------------------------------------------------------
# 6. Circuit faithfulness
# -------------------------------------------------------------------------
print("\n=== Circuit Faithfulness ===\n")

if len(discovered_circuit.nodes) > 0:
    faithfulness = discovered_circuit.verify_faithfulness(
        model, clean_tokens, metric_fn
    )
    print(f"Circuit faithfulness: {faithfulness:.4f}")
    print(f"  (1.0 = perfectly reproduces full model, 0.0 = no reproduction)")

print("\nDone! Circuit discovery and analysis complete.")
