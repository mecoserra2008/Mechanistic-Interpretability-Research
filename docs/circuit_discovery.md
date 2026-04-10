# Circuit Discovery

## Overview

**Circuits** are computational subgraphs of neural networks that implement specific behaviors. Circuit discovery identifies the minimal set of components (attention heads, MLP layers, residual connections) responsible for a given task.

## ACDC (Automated Circuit Discovery and Compilation)

ACDC iteratively prunes edges from the full computation graph based on their contribution to the model's performance on a target task.

### Algorithm:
1. Start with the full computation graph
2. Cache clean activations
3. For each edge (in reverse topological order):
   - Remove the edge by patching with corrupted activations
   - If metric changes by less than threshold: prune the edge
   - Otherwise: keep the edge in the circuit
4. Return the remaining circuit

```python
from mech_interp.circuit_discovery import ACDCCircuitFinder

finder = ACDCCircuitFinder(model, metric_fn=metric, threshold=0.01)
circuit = finder.find_circuit(clean_tokens, corrupt_tokens)

print(f"Circuit has {len(circuit.nodes)} nodes and {len(circuit.edges)} edges")
```

## Edge Attribution

Score edges by their importance to the output:

```python
from mech_interp.circuit_discovery import EdgeAttribution

attr = EdgeAttribution()
scores = attr.score_edges_patching(model, clean, corrupt, metric_fn)
```

## Circuit Verification

### Faithfulness
Does the circuit reproduce the full model's behavior?

```python
faithfulness = circuit.verify_faithfulness(model, tokens, metric_fn, threshold=0.95)
```

### Minimality
Can any component be removed without degrading performance?

```python
from mech_interp.circuit_discovery import verify_minimality

result = verify_minimality(circuit, model, tokens, metric_fn)
print(f"Circuit is minimal: {result['is_minimal']}")
```

## Circuit Dataclass

```python
from mech_interp.circuit_discovery import Circuit

circuit = Circuit()
circuit.add_node("blocks.0.attn", score=0.9)
circuit.add_edge("blocks.0.attn", "blocks.1.mlp", score=0.7)
graph = circuit.to_networkx()  # For visualization
```

## References

- Conmy et al., "Towards Automated Circuit Discovery for Mechanistic Interpretability" (2023)
- "Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees" (2026)
- Wang et al., "Interpretability in the Wild" (2022) - IOI circuit
