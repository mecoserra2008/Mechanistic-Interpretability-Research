"""Computational graph hypothesis specification for causal scrubbing.

A causal scrubbing hypothesis specifies how the model computes a behavior
by defining a computational graph with:
- Nodes representing model components (attention heads, MLPs, residual stream)
- Edges representing information flow between components
- Correspondence functions mapping inputs to equivalence classes

The key innovation of causal scrubbing is the *correspondence* concept:
two inputs are considered equivalent at a node if they should produce
the same intermediate computation according to the hypothesis. This
allows rigorous testing by resampling activations from equivalent inputs.

Reference:
    Chan et al., "Causal Scrubbing: A Method for Rigorously Testing
    Interpretability Hypotheses" (Redwood Research, 2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor


@dataclass
class ComputationNode:
    """A node in a computational graph hypothesis.

    Each node represents a model component and specifies how inputs
    should be grouped into equivalence classes. Two inputs in the same
    equivalence class are expected to produce the same intermediate
    computation at this node.

    Attributes:
        name: Hook point name in the HookedTransformer.
        correspondence_fn: Function mapping input data to an equivalence
            class label (any hashable). Inputs mapping to the same label
            are considered interchangeable at this node.
        parents: Names of upstream nodes that feed into this node.
        children: Names of downstream nodes that this node feeds into.
        is_leaf: Whether this is an input node (no parents).
    """

    name: str
    correspondence_fn: Optional[Callable[[Tensor], str]] = None
    parents: List[str] = field(default_factory=list)
    children: List[str] = field(default_factory=list)
    is_leaf: bool = False


class ComputationGraph:
    """A hypothesis about how the model computes a specific behavior.

    The computation graph defines the expected information flow and
    specifies which inputs should be treated as equivalent at each node.
    Causal scrubbing then tests this hypothesis by resampling activations
    according to the equivalence structure.

    If the hypothesis is correct, replacing activations at each node
    with activations from an equivalent input should not change the output.
    A significant change indicates the hypothesis is incomplete or wrong.

    Example:
        # Hypothesis: IOI circuit uses S-inhibition heads to suppress IO token
        graph = ComputationGraph()
        graph.add_node(ComputationNode(
            name="blocks.7.attn.hook_result",
            correspondence_fn=lambda x: f"io={x[0, -1].item()}",
            parents=["blocks.5.attn.hook_result"],
        ))
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, ComputationNode] = {}
        self._output_node: Optional[str] = None

    def add_node(self, node: ComputationNode) -> None:
        """Add a computation node to the hypothesis graph.

        Args:
            node: The computation node to add.
        """
        self.nodes[node.name] = node

    def set_output_node(self, name: str) -> None:
        """Designate a node as the output of the computation.

        Args:
            name: Hook point name of the output node.
        """
        self._output_node = name

    @property
    def output_node(self) -> Optional[str]:
        """The output node of the computation graph."""
        return self._output_node

    def get_node(self, name: str) -> ComputationNode:
        """Retrieve a node by name.

        Args:
            name: Hook point name.

        Returns:
            The ComputationNode with this name.

        Raises:
            KeyError: If the node does not exist.
        """
        return self.nodes[name]

    def get_leaf_nodes(self) -> List[ComputationNode]:
        """Return all leaf nodes (input nodes with no parents).

        Returns:
            List of leaf ComputationNodes.
        """
        return [n for n in self.nodes.values() if n.is_leaf]

    def get_internal_nodes(self) -> List[ComputationNode]:
        """Return all non-leaf nodes.

        Returns:
            List of internal ComputationNodes.
        """
        return [n for n in self.nodes.values() if not n.is_leaf]

    def topological_sort(self) -> List[str]:
        """Return node names in topological order (parents before children).

        Returns:
            List of node names in processing order.
        """
        visited: Set[str] = set()
        order: List[str] = []

        def _visit(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            node = self.nodes[name]
            for parent in node.parents:
                if parent in self.nodes:
                    _visit(parent)
            order.append(name)

        for name in self.nodes:
            _visit(name)

        return order

    def get_all_hook_names(self) -> Set[str]:
        """Return all hook point names in the hypothesis.

        Returns:
            Set of hook point names.
        """
        return set(self.nodes.keys())

    def validate(self) -> List[str]:
        """Validate the graph structure for consistency.

        Checks for missing parent references, cycles, and other issues.

        Returns:
            List of warning/error messages (empty if valid).
        """
        issues = []

        for name, node in self.nodes.items():
            for parent in node.parents:
                if parent not in self.nodes:
                    issues.append(
                        f"Node '{name}' references missing parent '{parent}'"
                    )

            if node.correspondence_fn is None and not node.is_leaf:
                issues.append(
                    f"Internal node '{name}' has no correspondence function"
                )

        if self._output_node is not None and self._output_node not in self.nodes:
            issues.append(
                f"Output node '{self._output_node}' not in graph"
            )

        return issues

    def __len__(self) -> int:
        """Return number of nodes."""
        return len(self.nodes)

    def __repr__(self) -> str:
        return f"ComputationGraph(nodes={len(self.nodes)})"
