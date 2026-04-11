"""Automated circuit discovery for mechanistic interpretability.

This module provides tools for discovering minimal computational circuits
within transformer models -- subgraphs of the full computation graph that
are responsible for specific model behaviors.

Core components:
    ACDCCircuitFinder  - ACDC algorithm for iterative edge pruning
    EdgeAttribution    - Gradient- and patching-based edge scoring
    Circuit            - Dataclass representing a discovered circuit
    CircuitSubgraph    - Utilities for extracting and combining circuit subgraphs
    verify_minimality  - Post-hoc minimality verification of discovered circuits

Key references:
    - Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
      Interpretability" (2023) - https://arxiv.org/abs/2304.14997
    - Elhage et al., "A Mathematical Framework for Transformer Circuits" (2021)
"""

from mech_interp.circuit_discovery.acdc import ACDCCircuitFinder
from mech_interp.circuit_discovery.edge_attribution import EdgeAttribution
from mech_interp.circuit_discovery.subgraph import Circuit, CircuitSubgraph
from mech_interp.circuit_discovery.minimality import verify_minimality
from mech_interp.circuit_discovery.completeness import (
    CompletenessVerifier,
    CompletenessReport,
)
from mech_interp.circuit_discovery.attribution_graph import (
    AttributionGraph,
    AttributionGraphBuilder,
    AttributionEdge,
    FeatureNode,
)
from mech_interp.circuit_discovery.sparse_feature_circuits import (
    SparseFeatureCircuit,
    SparseFeatureCircuitFinder,
    FeatureCircuitNode,
    FeatureCircuitEdge,
    SHIFTAblator,
)

__all__ = [
    "ACDCCircuitFinder",
    "EdgeAttribution",
    "Circuit",
    "CircuitSubgraph",
    "verify_minimality",
    "CompletenessVerifier",
    "CompletenessReport",
    "AttributionGraph",
    "AttributionGraphBuilder",
    "AttributionEdge",
    "FeatureNode",
    "SparseFeatureCircuit",
    "SparseFeatureCircuitFinder",
    "FeatureCircuitNode",
    "FeatureCircuitEdge",
    "SHIFTAblator",
]
