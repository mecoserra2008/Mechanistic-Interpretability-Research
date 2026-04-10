"""ACDC: Automated Circuit Discovery and Compilation.

Implements the ACDC algorithm for iteratively pruning edges in the
computation graph based on their contribution to a target metric.
Starting from the full computation graph, edges are systematically
removed in reverse topological order; an edge is pruned when its removal
does not significantly affect the model's performance on the target task.

Reference:
    Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
    Interpretability" (2023) - https://arxiv.org/abs/2304.14997
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.utils.activations import ActivationCache
from mech_interp.circuit_discovery.subgraph import Circuit

logger = logging.getLogger(__name__)

# Type alias for metric functions: logits -> scalar
MetricFn = Callable[[Tensor], Tensor]


class ACDCCircuitFinder:
    """ACDC: Iteratively prune edges in the computation graph based on metric contribution.

    Starting with the full computation graph, systematically removes edges whose
    removal does not significantly affect the model's performance on the target task.

    The algorithm proceeds in reverse topological order (from output toward input).
    For each edge, the upstream component's activation is replaced with the corrupt
    (baseline) activation and the metric change is measured. If the change is below
    the threshold the edge is pruned from the circuit.

    Reference:
        Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
        Interpretability" (2023) - https://arxiv.org/abs/2304.14997

    Example::

        model = HookedTransformer(cfg)
        finder = ACDCCircuitFinder(model, metric_fn=logit_diff, threshold=0.01)
        circuit = finder.find_circuit(clean_tokens, corrupt_tokens)
        print(circuit)  # Circuit(nodes=12, edges=18)
    """

    def __init__(
        self,
        model: HookedTransformer,
        metric_fn: MetricFn,
        threshold: float = 0.01,
    ) -> None:
        """Initialize the ACDC circuit finder.

        Args:
            model: A :class:`HookedTransformer` instance whose computation graph
                will be pruned.
            metric_fn: Callable that takes logits of shape
                ``(batch, seq_len, d_vocab)`` and returns a scalar performance
                metric (e.g., logit difference, cross-entropy loss).
            threshold: Minimum absolute change in the metric required to keep
                an edge. Edges whose removal changes the metric by less than
                this value are pruned.
        """
        self.model = model
        self.metric_fn = metric_fn
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Computation graph construction
    # ------------------------------------------------------------------

    def _build_computation_graph(self) -> Dict[str, List[str]]:
        """Build the full computation graph from model hook points.

        Nodes are hook points; edges connect upstream components to their
        downstream consumers following the transformer's data-flow:

        * ``hook_embed`` / ``hook_pos_embed`` feed into ``blocks.0.hook_resid_pre``
        * Within each block the residual stream feeds through attention and MLP
          sub-components, producing the residual for the next block.
        * The final block's ``hook_resid_post`` feeds the output logits.

        Returns:
            Dictionary mapping each node name to a list of its direct
            downstream node names.
        """
        n_layers = self.model.cfg.n_layers
        graph: Dict[str, List[str]] = defaultdict(list)

        # Embedding -> first residual stream
        graph["hook_embed"].append("blocks.0.hook_resid_pre")
        graph["hook_pos_embed"].append("blocks.0.hook_resid_pre")

        for layer in range(n_layers):
            prefix = f"blocks.{layer}"

            # resid_pre -> attention hooks
            graph[f"{prefix}.hook_resid_pre"].append(f"{prefix}.attn.hook_q")
            graph[f"{prefix}.hook_resid_pre"].append(f"{prefix}.attn.hook_k")
            graph[f"{prefix}.hook_resid_pre"].append(f"{prefix}.attn.hook_v")

            # Q, K -> attn scores -> pattern
            graph[f"{prefix}.attn.hook_q"].append(f"{prefix}.attn.hook_attn_scores")
            graph[f"{prefix}.attn.hook_k"].append(f"{prefix}.attn.hook_attn_scores")
            graph[f"{prefix}.attn.hook_attn_scores"].append(f"{prefix}.attn.hook_pattern")

            # pattern + V -> result
            graph[f"{prefix}.attn.hook_pattern"].append(f"{prefix}.attn.hook_result")
            graph[f"{prefix}.attn.hook_v"].append(f"{prefix}.attn.hook_result")

            # attention result -> resid_mid
            graph[f"{prefix}.attn.hook_result"].append(f"{prefix}.hook_resid_mid")
            graph[f"{prefix}.hook_resid_pre"].append(f"{prefix}.hook_resid_mid")

            # resid_mid -> MLP hooks (if MLP exists)
            if not self.model.cfg.attn_only:
                graph[f"{prefix}.hook_resid_mid"].append(f"{prefix}.mlp.hook_pre")
                graph[f"{prefix}.mlp.hook_pre"].append(f"{prefix}.mlp.hook_post")
                graph[f"{prefix}.mlp.hook_post"].append(f"{prefix}.hook_resid_post")
                graph[f"{prefix}.hook_resid_mid"].append(f"{prefix}.hook_resid_post")
            else:
                graph[f"{prefix}.hook_resid_mid"].append(f"{prefix}.hook_resid_post")

            # Connect to next layer
            if layer < n_layers - 1:
                next_prefix = f"blocks.{layer + 1}"
                graph[f"{prefix}.hook_resid_post"].append(
                    f"{next_prefix}.hook_resid_pre"
                )

        return dict(graph)

    def _topological_sort(self, graph: Dict[str, List[str]]) -> List[str]:
        """Return nodes in topological order (BFS from sources).

        Args:
            graph: Adjacency list produced by :meth:`_build_computation_graph`.

        Returns:
            List of node names in topological (forward) order.
        """
        # Compute in-degrees
        in_degree: Dict[str, int] = defaultdict(int)
        all_nodes: Set[str] = set()
        for src, dsts in graph.items():
            all_nodes.add(src)
            for dst in dsts:
                all_nodes.add(dst)
                in_degree[dst] += 1

        queue = deque(node for node in all_nodes if in_degree[node] == 0)
        order: List[str] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            for dst in graph.get(node, []):
                in_degree[dst] -= 1
                if in_degree[dst] == 0:
                    queue.append(dst)

        return order

    # ------------------------------------------------------------------
    # Edge importance testing
    # ------------------------------------------------------------------

    def _test_edge_importance(
        self,
        clean_tokens: Tensor,
        corrupt_tokens: Tensor,
        edge: Tuple[str, str],
        clean_cache: ActivationCache,
        corrupt_cache: ActivationCache,
        current_circuit: Circuit,
    ) -> float:
        """Test whether removing *edge* significantly changes the metric.

        The test replaces the upstream node's contribution along this edge
        with its corrupt-run activation and measures the resulting metric
        change relative to the circuit's current behaviour.

        Args:
            clean_tokens: Token IDs for the clean (target behaviour) input.
            corrupt_tokens: Token IDs for the corrupt (baseline) input.
            edge: ``(upstream_node, downstream_node)`` tuple.
            clean_cache: Cached clean activations for all hook points.
            corrupt_cache: Cached corrupt activations for all hook points.
            current_circuit: The circuit as it currently stands (with prior
                pruning decisions applied).

        Returns:
            Absolute change in the metric caused by removing this edge.
        """
        src, dst = edge

        # Compute the metric with the current circuit (all surviving edges)
        # by patching the upstream node's activation to its corrupt value
        # only along this edge.
        def make_corrupt_patch_hook(hook_name: str):
            """Return a hook that replaces this activation with the corrupt version."""
            def hook_fn(activation: Tensor, hook_point: HookPoint) -> Tensor:
                if hook_name in corrupt_cache:
                    return corrupt_cache[hook_name]
                return activation
            return hook_fn

        # Baseline metric: run with the circuit as-is (clean activations at
        # circuit nodes, corrupt activations at ablated nodes).
        ablated_hooks_base = self._build_ablation_hooks(
            current_circuit, clean_cache, corrupt_cache
        )
        base_logits = self.model.run_with_hooks(
            clean_tokens, fwd_hooks=ablated_hooks_base
        )
        base_metric = self.metric_fn(base_logits).item()

        # Test metric: additionally corrupt the upstream node of this edge.
        test_circuit = Circuit(
            nodes=current_circuit.nodes.copy(),
            edges=current_circuit.edges.copy(),
            node_scores=dict(current_circuit.node_scores),
            edge_scores=dict(current_circuit.edge_scores),
        )
        test_circuit.remove_edge(src, dst)

        ablated_hooks_test = self._build_ablation_hooks(
            test_circuit, clean_cache, corrupt_cache
        )
        test_logits = self.model.run_with_hooks(
            clean_tokens, fwd_hooks=ablated_hooks_test
        )
        test_metric = self.metric_fn(test_logits).item()

        return abs(base_metric - test_metric)

    def _build_ablation_hooks(
        self,
        circuit: Circuit,
        clean_cache: ActivationCache,
        corrupt_cache: ActivationCache,
    ) -> List[Tuple[str, Callable]]:
        """Build forward hooks that enforce the circuit by ablating non-circuit nodes.

        Nodes inside the circuit receive their clean-cached activations; nodes
        outside the circuit receive their corrupt-cached activations (mean
        ablation with the corrupt baseline).

        Args:
            circuit: The current circuit defining which nodes are active.
            clean_cache: Cached activations from the clean forward pass.
            corrupt_cache: Cached activations from the corrupt forward pass.

        Returns:
            List of ``(hook_name, hook_fn)`` tuples suitable for
            :meth:`HookedTransformer.run_with_hooks`.
        """
        all_hook_names = set(self.model.hook_point_names())
        ablated_names = all_hook_names - circuit.nodes

        hooks: List[Tuple[str, Callable]] = []
        for name in ablated_names:
            if name in corrupt_cache:
                cached_corrupt = corrupt_cache[name]

                def make_hook(cached: Tensor):
                    def hook_fn(activation: Tensor, hook_point: HookPoint) -> Tensor:
                        return cached
                    return hook_fn

                hooks.append((name, make_hook(cached_corrupt)))

        return hooks

    # ------------------------------------------------------------------
    # Main algorithm
    # ------------------------------------------------------------------

    def find_circuit(
        self,
        clean_tokens: Tensor,
        corrupt_tokens: Tensor,
    ) -> Circuit:
        """Run ACDC to find the minimal circuit.

        Algorithm:
            1. Cache clean and corrupt activations.
            2. Initialise a :class:`Circuit` with the full computation graph.
            3. Iterate over edges in **reverse** topological order.
            4. For each edge, test whether its removal changes the metric by
               more than :attr:`threshold`.
            5. If not, prune the edge.
            6. Return the remaining circuit.

        Args:
            clean_tokens: Token IDs for the clean (target behaviour) input.
                Shape ``(batch, seq_len)``.
            corrupt_tokens: Token IDs for the corrupt (baseline) input.
                Shape ``(batch, seq_len)``.

        Returns:
            A :class:`Circuit` containing the surviving nodes and edges,
            annotated with importance scores.
        """
        logger.info("Starting ACDC circuit discovery")

        # Step 1: Cache activations for both clean and corrupt inputs
        with torch.no_grad():
            _clean_logits, clean_cache = self.model.run_with_cache(clean_tokens)
            _corrupt_logits, corrupt_cache = self.model.run_with_cache(corrupt_tokens)

        # Compute baseline metric on clean input
        clean_metric = self.metric_fn(_clean_logits).item()
        logger.info("Clean baseline metric: %.6f", clean_metric)

        # Step 2: Build the full computation graph and initialise the circuit
        graph = self._build_computation_graph()
        topo_order = self._topological_sort(graph)

        circuit = Circuit()
        for src, dsts in graph.items():
            for dst in dsts:
                circuit.add_edge(src, dst)

        total_edges = len(circuit.edges)
        logger.info(
            "Full graph: %d nodes, %d edges", len(circuit.nodes), total_edges
        )

        # Step 3: Iterate in reverse topological order
        reversed_order = list(reversed(topo_order))

        # Collect all edges grouped by downstream node so we process them in
        # the correct (reverse topo) order.
        edges_by_dst: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for src, dst in list(circuit.edges):
            edges_by_dst[dst].append((src, dst))

        pruned_count = 0
        for node in reversed_order:
            edges_to_test = edges_by_dst.get(node, [])
            for edge in edges_to_test:
                if edge not in circuit.edges:
                    continue  # Already pruned

                # Step 4: Test edge importance
                importance = self._test_edge_importance(
                    clean_tokens,
                    corrupt_tokens,
                    edge,
                    clean_cache,
                    corrupt_cache,
                    circuit,
                )

                # Step 5: Prune if below threshold
                if importance < self.threshold:
                    circuit.remove_edge(*edge)
                    pruned_count += 1
                    logger.debug(
                        "Pruned edge %s -> %s (importance=%.6f)",
                        edge[0],
                        edge[1],
                        importance,
                    )
                else:
                    circuit.edge_scores[edge] = importance
                    logger.debug(
                        "Kept edge %s -> %s (importance=%.6f)",
                        edge[0],
                        edge[1],
                        importance,
                    )

        # Remove isolated nodes (no remaining edges)
        circuit.prune_isolated_nodes()

        logger.info(
            "ACDC complete: %d/%d edges pruned, circuit has %d nodes and %d edges",
            pruned_count,
            total_edges,
            len(circuit.nodes),
            len(circuit.edges),
        )

        return circuit
