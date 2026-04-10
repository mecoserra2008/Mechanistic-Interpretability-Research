"""Circuit minimality verification.

After a circuit has been discovered, it is important to verify that it is
truly *minimal* -- that no node or edge can be removed without degrading
the model's performance on the target task beyond an acceptable threshold.

This module provides:
    - :func:`verify_minimality` -- exhaustive leave-one-out test for every
      node and edge in a circuit.
    - :func:`compute_circuit_faithfulness` -- measure how well a circuit
      reproduces the full model's behaviour.

Key references:
    - Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
      Interpretability" (2023) - https://arxiv.org/abs/2304.14997
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Callable, Dict, List, Set, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.circuit_discovery.subgraph import Circuit

logger = logging.getLogger(__name__)

# Type alias for metric functions: logits -> scalar
MetricFn = Callable[[Tensor], Tensor]


def verify_minimality(
    circuit: Circuit,
    model: HookedTransformer,
    tokens: Tensor,
    metric_fn: MetricFn,
    threshold: float = 0.01,
) -> Dict:
    """Verify that no node or edge can be removed without degrading performance.

    For each node and each edge in the circuit, temporarily remove it and
    check whether the metric changes by more than *threshold*. A truly
    minimal circuit has **no** removable components.

    The verification ablates non-circuit components with zero activations
    and measures the metric change when an additional node/edge is removed.

    Args:
        circuit: A :class:`Circuit` to verify.
        model: A :class:`HookedTransformer` instance.
        tokens: Input token IDs of shape ``(batch, seq_len)``.
        metric_fn: Callable that takes logits of shape
            ``(batch, seq_len, d_vocab)`` and returns a scalar metric.
        threshold: Minimum absolute metric change required for a component
            to be considered essential. Components whose removal causes a
            change smaller than this are flagged as removable.

    Returns:
        Dictionary with the following keys:

        - ``is_minimal`` (*bool*): ``True`` if no component can be removed.
        - ``removable_nodes`` (*List[str]*): Nodes whose removal does not
          degrade performance beyond the threshold.
        - ``removable_edges`` (*List[Tuple[str, str]]*): Edges whose removal
          does not degrade performance beyond the threshold.
        - ``node_importance`` (*Dict[str, float]*): Absolute metric change
          caused by removing each node.
        - ``edge_importance`` (*Dict[Tuple[str, str], float]*): Absolute
          metric change caused by removing each edge.

    Reference:
        Minimality verification as described in "Towards Automated Circuit
        Discovery for Mechanistic Interpretability" (Conmy et al., 2023).
    """
    logger.info(
        "Verifying minimality of circuit with %d nodes and %d edges",
        len(circuit.nodes),
        len(circuit.edges),
    )

    # Baseline: run the model with the full circuit active
    baseline_metric = _run_with_circuit(model, tokens, circuit, metric_fn)
    logger.info("Baseline circuit metric: %.6f", baseline_metric)

    removable_nodes: List[str] = []
    removable_edges: List[Tuple[str, str]] = []
    node_importance: Dict[str, float] = {}
    edge_importance: Dict[Tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # Test each node
    # ------------------------------------------------------------------
    for node in sorted(circuit.nodes):
        reduced = deepcopy(circuit)
        reduced.remove_node(node)

        reduced_metric = _run_with_circuit(model, tokens, reduced, metric_fn)
        change = abs(baseline_metric - reduced_metric)
        node_importance[node] = change

        if change < threshold:
            removable_nodes.append(node)
            logger.debug(
                "Node %s is removable (metric change=%.6f)", node, change
            )
        else:
            logger.debug(
                "Node %s is essential (metric change=%.6f)", node, change
            )

    # ------------------------------------------------------------------
    # Test each edge
    # ------------------------------------------------------------------
    for edge in sorted(circuit.edges):
        reduced = deepcopy(circuit)
        reduced.remove_edge(*edge)

        reduced_metric = _run_with_circuit(model, tokens, reduced, metric_fn)
        change = abs(baseline_metric - reduced_metric)
        edge_importance[edge] = change

        if change < threshold:
            removable_edges.append(edge)
            logger.debug(
                "Edge %s -> %s is removable (metric change=%.6f)",
                edge[0],
                edge[1],
                change,
            )
        else:
            logger.debug(
                "Edge %s -> %s is essential (metric change=%.6f)",
                edge[0],
                edge[1],
                change,
            )

    is_minimal = len(removable_nodes) == 0 and len(removable_edges) == 0

    logger.info(
        "Minimality verification complete: is_minimal=%s, "
        "removable_nodes=%d, removable_edges=%d",
        is_minimal,
        len(removable_nodes),
        len(removable_edges),
    )

    return {
        "is_minimal": is_minimal,
        "removable_nodes": removable_nodes,
        "removable_edges": removable_edges,
        "node_importance": node_importance,
        "edge_importance": edge_importance,
    }


def compute_circuit_faithfulness(
    circuit: Circuit,
    model: HookedTransformer,
    clean_tokens: Tensor,
    metric_fn: MetricFn,
) -> float:
    """Compute how faithfully the circuit reproduces the full model behaviour.

    Runs the full model and the circuit-restricted model (with all
    non-circuit components ablated to zero) and returns the ratio of
    the circuit metric to the full-model metric.

    A value of 1.0 means the circuit perfectly reproduces the full model's
    behaviour on the given input; values below 1.0 indicate information
    loss.

    Args:
        circuit: A :class:`Circuit` to evaluate.
        model: A :class:`HookedTransformer` instance.
        clean_tokens: Input token IDs of shape ``(batch, seq_len)``.
        metric_fn: Callable that takes logits of shape
            ``(batch, seq_len, d_vocab)`` and returns a scalar metric.

    Returns:
        Fraction of the full-model metric preserved by the circuit.
    """
    # Full-model metric
    with torch.no_grad():
        full_logits = model(clean_tokens)
    full_metric = metric_fn(full_logits).item()

    if abs(full_metric) < 1e-12:
        return 1.0  # Degenerate case

    circuit_metric = _run_with_circuit(model, clean_tokens, circuit, metric_fn)

    faithfulness = circuit_metric / full_metric
    logger.info(
        "Circuit faithfulness: %.4f (circuit=%.6f, full=%.6f)",
        faithfulness,
        circuit_metric,
        full_metric,
    )
    return faithfulness


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _run_with_circuit(
    model: HookedTransformer,
    tokens: Tensor,
    circuit: Circuit,
    metric_fn: MetricFn,
) -> float:
    """Run the model with only the given circuit's components active.

    All hook points **not** in the circuit are ablated (replaced with
    zero tensors).

    Args:
        model: A :class:`HookedTransformer` instance.
        tokens: Input token IDs.
        circuit: The circuit defining which components remain active.
        metric_fn: Metric function applied to the output logits.

    Returns:
        The scalar metric value.
    """
    all_hook_names = set(model.hook_point_names())
    ablated_names = all_hook_names - circuit.nodes

    def make_zero_hook(hook_name: str):
        """Return a hook that zeros the activation at this hook point."""
        def hook_fn(activation: Tensor, hook_point: HookPoint) -> Tensor:
            return torch.zeros_like(activation)
        return hook_fn

    fwd_hooks = [(name, make_zero_hook(name)) for name in sorted(ablated_names)]

    with torch.no_grad():
        logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

    return metric_fn(logits).item()
