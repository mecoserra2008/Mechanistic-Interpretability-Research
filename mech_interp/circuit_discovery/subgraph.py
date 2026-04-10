"""Circuit subgraph representation and extraction.

A circuit is a subgraph of the full computation graph that captures the
minimal set of components and connections responsible for a specific model
behavior. This module provides data structures for representing circuits
and utilities for extracting and manipulating circuit subgraphs.

The Circuit class stores nodes (hook points / components) and edges
(connections between components) along with optional attribution scores.
CircuitSubgraph provides static methods for filtering and combining
circuits.

Key references:
    - Elhage et al., "A Mathematical Framework for Transformer Circuits" (2021)
    - Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
      Interpretability" (2023) - https://arxiv.org/abs/2304.14997
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.utils.activations import ActivationCache


@dataclass
class Circuit:
    """Represents a discovered computational circuit.

    A circuit is a subgraph of the full computation graph consisting of
    specific nodes (components) and edges (connections). Each node corresponds
    to a hook point in the HookedTransformer (e.g., ``blocks.0.attn.hook_result``),
    and each edge is a directed connection from an upstream component to a
    downstream component.

    Nodes and edges may carry attribution scores indicating their importance
    to the circuit's behavior.

    Attributes:
        nodes: Set of hook point names belonging to the circuit.
        edges: Set of (src, dst) tuples representing directed connections.
        node_scores: Mapping from node name to its attribution score.
        edge_scores: Mapping from (src, dst) edge to its attribution score.
    """

    nodes: Set[str] = field(default_factory=set)
    edges: Set[Tuple[str, str]] = field(default_factory=set)
    node_scores: Dict[str, float] = field(default_factory=dict)
    edge_scores: Dict[Tuple[str, str], float] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def add_node(self, name: str, score: float = 0.0) -> None:
        """Add a node to the circuit.

        Args:
            name: Hook point name identifying the component.
            score: Optional attribution score for this node.
        """
        self.nodes.add(name)
        self.node_scores[name] = score

    def add_edge(self, src: str, dst: str, score: float = 0.0) -> None:
        """Add a directed edge from *src* to *dst*.

        Both endpoints are automatically added as nodes if not already
        present.

        Args:
            src: Upstream hook point name.
            dst: Downstream hook point name.
            score: Optional attribution score for this edge.
        """
        self.edges.add((src, dst))
        self.edge_scores[(src, dst)] = score
        # Ensure both endpoints are registered as nodes
        if src not in self.nodes:
            self.nodes.add(src)
        if dst not in self.nodes:
            self.nodes.add(dst)

    def remove_edge(self, src: str, dst: str) -> None:
        """Remove the edge from *src* to *dst* if it exists.

        Nodes are **not** removed even if they become disconnected; call
        :meth:`prune_isolated_nodes` afterwards if desired.

        Args:
            src: Upstream hook point name.
            dst: Downstream hook point name.
        """
        self.edges.discard((src, dst))
        self.edge_scores.pop((src, dst), None)

    def remove_node(self, name: str) -> None:
        """Remove a node and all edges incident to it.

        Args:
            name: Hook point name to remove.
        """
        self.nodes.discard(name)
        self.node_scores.pop(name, None)
        edges_to_remove = {(s, d) for s, d in self.edges if s == name or d == name}
        for edge in edges_to_remove:
            self.edges.discard(edge)
            self.edge_scores.pop(edge, None)

    # ------------------------------------------------------------------
    # Graph queries
    # ------------------------------------------------------------------

    def get_downstream(self, node: str) -> Set[str]:
        """Return all nodes directly downstream of *node*.

        Args:
            node: Hook point name.

        Returns:
            Set of hook point names that *node* feeds into.
        """
        return {dst for src, dst in self.edges if src == node}

    def get_upstream(self, node: str) -> Set[str]:
        """Return all nodes directly upstream of *node*.

        Args:
            node: Hook point name.

        Returns:
            Set of hook point names that feed into *node*.
        """
        return {src for src, dst in self.edges if dst == node}

    def prune_isolated_nodes(self) -> None:
        """Remove any nodes that have no incoming or outgoing edges."""
        connected = set()
        for src, dst in self.edges:
            connected.add(src)
            connected.add(dst)
        isolated = self.nodes - connected
        for name in isolated:
            self.nodes.discard(name)
            self.node_scores.pop(name, None)

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def to_networkx(self):
        """Convert the circuit to a ``networkx.DiGraph``.

        Node and edge attributes include their scores where available.

        Returns:
            A ``networkx.DiGraph`` instance.

        Raises:
            ImportError: If *networkx* is not installed.
        """
        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError(
                "networkx is required for to_networkx(). "
                "Install it with: pip install networkx"
            ) from exc

        graph = nx.DiGraph()
        for name in self.nodes:
            graph.add_node(name, score=self.node_scores.get(name, 0.0))
        for src, dst in self.edges:
            graph.add_edge(src, dst, score=self.edge_scores.get((src, dst), 0.0))
        return graph

    # ------------------------------------------------------------------
    # Faithfulness evaluation
    # ------------------------------------------------------------------

    def verify_faithfulness(
        self,
        model: HookedTransformer,
        tokens: Tensor,
        metric_fn: Callable[[Tensor], Tensor],
        threshold: float = 0.95,
    ) -> float:
        """Test if the circuit faithfully reproduces the full model behavior.

        Runs the model with only the circuit's components active by ablating
        (zeroing) activations at every hook point that is **not** part of the
        circuit. The metric produced by the ablated model is compared against
        the metric from the full model.

        Args:
            model: A :class:`HookedTransformer` instance.
            tokens: Input token IDs of shape ``(batch, seq_len)``.
            metric_fn: Callable that takes logits of shape
                ``(batch, seq_len, d_vocab)`` and returns a scalar metric.
            threshold: The fraction of the original metric that the circuit
                must preserve to be considered faithful (used only as a
                reference; the raw ratio is always returned).

        Returns:
            The fraction of the original metric preserved by the circuit.
            A value >= *threshold* indicates a faithful circuit.
        """
        # Full-model metric (no ablation)
        full_logits = model(tokens)
        full_metric = metric_fn(full_logits).item()

        if abs(full_metric) < 1e-12:
            return 1.0  # Degenerate case: metric is essentially zero

        # Build ablation hooks for every hook point NOT in the circuit
        all_hook_names = set(model.hook_point_names())
        ablated_hooks = all_hook_names - self.nodes

        def make_zero_ablation_hook(hook_name: str):
            """Return a hook function that zeros the activation."""
            def zero_hook(activation: Tensor, hook_point: HookPoint) -> Tensor:
                return torch.zeros_like(activation)
            return zero_hook

        fwd_hooks = [
            (name, make_zero_ablation_hook(name))
            for name in ablated_hooks
        ]

        ablated_logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
        ablated_metric = metric_fn(ablated_logits).item()

        faithfulness = ablated_metric / full_metric
        return faithfulness

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of edges in the circuit."""
        return len(self.edges)

    def __repr__(self) -> str:
        return (
            f"Circuit(nodes={len(self.nodes)}, edges={len(self.edges)})"
        )


class CircuitSubgraph:
    """Extract and manipulate circuit subgraphs.

    Provides static utility methods for filtering circuits to specific
    component types (attention, MLP) and for merging multiple circuits
    into a single combined circuit.
    """

    @staticmethod
    def extract_attention_circuit(
        circuit: Circuit,
        layers: Optional[List[int]] = None,
    ) -> Circuit:
        """Extract only attention-related components from a circuit.

        Attention components are identified by the presence of ``attn`` in
        the hook point name (e.g., ``blocks.0.attn.hook_pattern``).

        Args:
            circuit: Source circuit to filter.
            layers: If provided, restrict to these layer indices. If *None*,
                all layers are included.

        Returns:
            A new :class:`Circuit` containing only the attention nodes and
            their interconnecting edges.
        """
        def _is_attn_node(name: str) -> bool:
            if "attn" not in name:
                return False
            if layers is not None:
                return _extract_layer(name) in layers
            return True

        return CircuitSubgraph._filter_circuit(circuit, _is_attn_node)

    @staticmethod
    def extract_mlp_circuit(
        circuit: Circuit,
        layers: Optional[List[int]] = None,
    ) -> Circuit:
        """Extract only MLP-related components from a circuit.

        MLP components are identified by the presence of ``mlp`` in the
        hook point name (e.g., ``blocks.0.mlp.hook_post``).

        Args:
            circuit: Source circuit to filter.
            layers: If provided, restrict to these layer indices. If *None*,
                all layers are included.

        Returns:
            A new :class:`Circuit` containing only the MLP nodes and their
            interconnecting edges.
        """
        def _is_mlp_node(name: str) -> bool:
            if "mlp" not in name:
                return False
            if layers is not None:
                return _extract_layer(name) in layers
            return True

        return CircuitSubgraph._filter_circuit(circuit, _is_mlp_node)

    @staticmethod
    def merge_circuits(*circuits: Circuit) -> Circuit:
        """Merge multiple circuits into one combined circuit.

        All nodes, edges, and scores from every input circuit are unioned
        together. When the same node or edge appears in multiple circuits,
        the **maximum** score is kept.

        Args:
            *circuits: One or more :class:`Circuit` instances to merge.

        Returns:
            A new :class:`Circuit` containing all nodes and edges.
        """
        merged = Circuit()
        for circ in circuits:
            for name in circ.nodes:
                existing_score = merged.node_scores.get(name, float("-inf"))
                new_score = circ.node_scores.get(name, 0.0)
                merged.nodes.add(name)
                merged.node_scores[name] = max(existing_score, new_score)

            for edge in circ.edges:
                existing_score = merged.edge_scores.get(edge, float("-inf"))
                new_score = circ.edge_scores.get(edge, 0.0)
                merged.edges.add(edge)
                merged.edge_scores[edge] = max(existing_score, new_score)

        return merged

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _filter_circuit(
        circuit: Circuit,
        node_predicate: Callable[[str], bool],
    ) -> Circuit:
        """Return a new circuit containing only nodes that satisfy *node_predicate*.

        Edges are kept only if both endpoints satisfy the predicate.

        Args:
            circuit: Source circuit.
            node_predicate: Function returning True for nodes to keep.

        Returns:
            Filtered :class:`Circuit`.
        """
        filtered = Circuit()
        for name in circuit.nodes:
            if node_predicate(name):
                filtered.add_node(name, circuit.node_scores.get(name, 0.0))

        for src, dst in circuit.edges:
            if node_predicate(src) and node_predicate(dst):
                filtered.add_edge(src, dst, circuit.edge_scores.get((src, dst), 0.0))

        return filtered


def _extract_layer(hook_name: str) -> Optional[int]:
    """Extract the layer index from a hook point name like ``blocks.3.attn.hook_q``.

    Returns:
        The integer layer index, or *None* if the name does not contain a
        recognizable layer prefix.
    """
    parts = hook_name.split(".")
    for i, part in enumerate(parts):
        if part == "blocks" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                pass
    return None
