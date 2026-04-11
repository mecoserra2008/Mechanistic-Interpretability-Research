"""Tests for feature-level attribution graph construction."""

import torch
import pytest

from mech_interp.circuit_discovery.attribution_graph import (
    AttributionGraph,
    AttributionGraphBuilder,
    AttributionEdge,
    FeatureNode,
)
from mech_interp.circuit_discovery.subgraph import Circuit
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=100, n_ctx=16, device="cpu"
    )
    return HookedTransformer(cfg)


@pytest.fixture
def feature_extractors():
    sae_cfg = SAEConfig(d_model=32, d_sae=48, device="cpu")
    return {
        "blocks.0.hook_resid_post": StandardSAE(sae_cfg),
        "blocks.1.hook_resid_post": StandardSAE(sae_cfg),
    }


@pytest.fixture
def sample_tokens():
    return torch.randint(0, 100, (1, 8))


class TestFeatureNode:
    """Test feature node dataclass."""

    def test_creation(self):
        node = FeatureNode(
            layer=1, feature_idx=5, position=3,
            activation=0.8, hook_point="blocks.1.hook_resid_post",
        )
        assert node.layer == 1
        assert node.feature_idx == 5
        assert node.node_id == "L1F5P3"

    def test_custom_node_id(self):
        node = FeatureNode(
            layer=0, feature_idx=0, position=0,
            activation=0.1, hook_point="x", node_id="custom",
        )
        assert node.node_id == "custom"


class TestAttributionEdge:
    """Test attribution edge dataclass."""

    def test_creation(self):
        edge = AttributionEdge(source="L0F1P2", target="L1F3P2", score=0.5)
        assert edge.source == "L0F1P2"
        assert edge.target == "L1F3P2"
        assert edge.edge_type == "direct"


class TestAttributionGraph:
    """Test the attribution graph data structure."""

    def test_creation(self):
        graph = AttributionGraph()
        assert len(graph) == 0
        assert len(graph.edges) == 0

    def test_add_node(self):
        graph = AttributionGraph()
        node = FeatureNode(
            layer=0, feature_idx=1, position=0,
            activation=0.5, hook_point="test",
        )
        graph.add_node(node)
        assert len(graph) == 1
        assert graph.nodes["L0F1P0"] is node

    def test_add_edge(self):
        graph = AttributionGraph()
        edge = AttributionEdge(source="a", target="b", score=0.5)
        graph.add_edge(edge)
        assert len(graph.edges) == 1

    def test_prune_by_score(self):
        graph = AttributionGraph()
        n1 = FeatureNode(layer=0, feature_idx=1, position=0, activation=1.0, hook_point="x")
        n2 = FeatureNode(layer=1, feature_idx=2, position=0, activation=1.0, hook_point="y")
        n3 = FeatureNode(layer=0, feature_idx=3, position=0, activation=1.0, hook_point="x")
        graph.add_node(n1)
        graph.add_node(n2)
        graph.add_node(n3)
        graph.add_edge(AttributionEdge(source=n1.node_id, target=n2.node_id, score=0.5))
        graph.add_edge(AttributionEdge(source=n3.node_id, target=n2.node_id, score=0.01))
        graph.target_node_ids = [n2.node_id]

        pruned = graph.prune_by_score(threshold=0.1)
        assert len(pruned.edges) == 1
        assert n3.node_id not in pruned.nodes  # disconnected -> dropped

    def test_top_k_paths(self):
        graph = AttributionGraph()
        for i in range(3):
            graph.add_node(FeatureNode(
                layer=i, feature_idx=0, position=0,
                activation=1.0, hook_point=f"layer_{i}",
            ))
        graph.add_edge(AttributionEdge(source="L0F0P0", target="L1F0P0", score=0.9))
        graph.add_edge(AttributionEdge(source="L1F0P0", target="L2F0P0", score=0.8))
        graph.target_node_ids = ["L2F0P0"]

        paths = graph.top_k_paths("L2F0P0", k=5)
        assert len(paths) >= 1
        assert len(paths[0]) == 2

    def test_to_circuit(self):
        graph = AttributionGraph()
        n1 = FeatureNode(layer=0, feature_idx=1, position=0, activation=0.8, hook_point="hp0")
        n2 = FeatureNode(layer=1, feature_idx=2, position=0, activation=0.6, hook_point="hp1")
        graph.add_node(n1)
        graph.add_node(n2)
        graph.add_edge(AttributionEdge(source=n1.node_id, target=n2.node_id, score=0.3))

        circuit = graph.to_circuit()
        assert isinstance(circuit, Circuit)
        assert "hp0" in circuit.nodes
        assert "hp1" in circuit.nodes

    def test_repr(self):
        graph = AttributionGraph()
        assert "0" in repr(graph)


class TestAttributionGraphBuilder:
    """Test attribution graph construction."""

    def test_creation(self, tiny_model, feature_extractors):
        builder = AttributionGraphBuilder(tiny_model, feature_extractors)
        assert builder.model is tiny_model

    def test_build_returns_graph(self, tiny_model, feature_extractors, sample_tokens):
        builder = AttributionGraphBuilder(
            tiny_model, feature_extractors, activation_threshold=0.0,
        )
        metric_fn = lambda logits: logits[0, -1, :5].sum()
        graph = builder.build(
            sample_tokens, metric_fn,
            max_features_per_site=5, edge_threshold=0.0,
        )
        assert isinstance(graph, AttributionGraph)

    def test_build_requires_single_sequence(self, tiny_model, feature_extractors):
        builder = AttributionGraphBuilder(tiny_model, feature_extractors)
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        with pytest.raises(ValueError):
            builder.build(
                torch.randint(0, 100, (2, 8)), metric_fn,
            )

    def test_nodes_have_correct_layer(
        self, tiny_model, feature_extractors, sample_tokens,
    ):
        builder = AttributionGraphBuilder(
            tiny_model, feature_extractors, activation_threshold=0.0,
        )
        metric_fn = lambda logits: logits[0, -1, :5].sum()
        graph = builder.build(
            sample_tokens, metric_fn, max_features_per_site=3,
        )
        for node in graph.nodes.values():
            assert node.layer in (0, 1)

    def test_extract_layer_index(self, tiny_model, feature_extractors):
        builder = AttributionGraphBuilder(tiny_model, feature_extractors)
        assert builder._extract_layer_index("blocks.3.hook_resid_post") == 3
        assert builder._extract_layer_index("no_layer_here") == -1
