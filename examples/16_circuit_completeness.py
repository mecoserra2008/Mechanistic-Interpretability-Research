"""Example 16: Circuit Completeness Verification

Goes beyond faithfulness testing to assess whether a discovered circuit
captures the *full* computation. Tests for:
1. Residual information (what's NOT in the circuit?)
2. Knockout degradation (graceful vs catastrophic failure)
3. Redundancy (overlapping pathways)
4. Missing components (important nodes outside the circuit)
5. Complementary faithfulness (can the residual do the task?)

Key insight: A circuit with 95% faithfulness might still be fundamentally
incomplete, missing components that matter for edge cases or robustness.
"""

import torch

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.circuit_discovery import Circuit, CompletenessVerifier


def main():
    print("=" * 60)
    print("Circuit Completeness Verification")
    print("=" * 60)

    # Create a small model
    cfg = TransformerConfig(
        d_model=64, n_layers=2, n_heads=2,
        d_vocab=200, n_ctx=32, device="cpu",
    )
    model = HookedTransformer(cfg)
    tokens = torch.randint(0, 200, (4, 16))

    # Define metric
    metric_fn = lambda logits: logits[:, -1, :20].sum()

    # ------------------------------------------------------------------
    # 1. Build a partial circuit (attention-only)
    # ------------------------------------------------------------------
    print("\n--- Building Partial Circuit ---")
    circuit = Circuit()
    hook_names = model.hook_point_names()

    # Add only attention-related hooks
    for name in hook_names:
        if "attn" in name:
            circuit.add_node(name, score=0.5)

    # Add edges between layers
    attn_nodes = sorted(circuit.nodes)
    for i in range(len(attn_nodes) - 1):
        circuit.add_edge(attn_nodes[i], attn_nodes[i + 1])

    print(f"Circuit: {circuit}")
    print(f"Nodes: {len(circuit.nodes)}")
    print(f"Edges: {len(circuit.edges)}")

    # ------------------------------------------------------------------
    # 2. Run completeness verification
    # ------------------------------------------------------------------
    print("\n--- Completeness Analysis ---")
    verifier = CompletenessVerifier(model, metric_fn)
    report = verifier.verify(circuit, tokens)

    print(f"Faithfulness:               {report.faithfulness:.4f}")
    print(f"Residual information:       {report.residual_information:.4f}")
    print(f"Complementary faithfulness: {report.complementary_faithfulness:.4f}")
    print(f"Redundancy score:           {report.redundancy_score:.4f}")
    print(f"Completeness score:         {report.completeness_score:.4f}")

    # ------------------------------------------------------------------
    # 3. Knockout degradation analysis
    # ------------------------------------------------------------------
    print(f"\n--- Knockout Degradation ({len(report.knockout_degradation)} nodes) ---")
    sorted_knockouts = sorted(
        report.knockout_degradation.items(),
        key=lambda x: x[1], reverse=True,
    )
    for name, impact in sorted_knockouts[:10]:
        bar = "*" * int(impact * 50)
        print(f"  {name[:40]:40s} {impact:.4f} {bar}")

    # ------------------------------------------------------------------
    # 4. Missing components
    # ------------------------------------------------------------------
    print(f"\n--- Potentially Missing Components ({len(report.missing_components)}) ---")
    for name in report.missing_components[:10]:
        print(f"  {name}")

    # ------------------------------------------------------------------
    # 5. Compare partial vs full circuit
    # ------------------------------------------------------------------
    print("\n--- Partial vs Full Circuit ---")
    full_circuit = Circuit()
    for name in hook_names:
        full_circuit.add_node(name)

    full_report = verifier.verify(full_circuit, tokens)
    print(f"Partial circuit completeness: {report.completeness_score:.4f}")
    print(f"Full circuit completeness:    {full_report.completeness_score:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
