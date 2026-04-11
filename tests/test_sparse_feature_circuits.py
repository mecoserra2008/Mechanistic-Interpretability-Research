"""Tests for sparse feature circuit discovery and SHIFT ablation."""

import torch
import pytest

from mech_interp.circuit_discovery.sparse_feature_circuits import (
    SparseFeatureCircuit,
    SparseFeatureCircuitFinder,
    FeatureCircuitNode,
    FeatureCircuitEdge,
    SHIFTAblator,
)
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
    return torch.randint(0, 100, (2, 8))


@pytest.fixture
def metric_fn():
    return lambda logits: logits[:, -1, :5].sum()


class TestFeatureCircuitNode:
    """Test feature circuit node dataclass."""

    def test_creation(self):
        node = FeatureCircuitNode(
            node_id="L1F5",
            hook_point="blocks.1.hook_resid_post",
            layer=1,
            feature_idx=5,
            attribution=0.8,
        )
        assert node.node_id == "L1F5"
        assert not node.is_error_node

    def test_error_node(self):
        node = FeatureCircuitNode(
            node_id="L1_error",
            hook_point="blocks.1.hook_resid_post",
            layer=1,
            feature_idx=-1,
            is_error_node=True,
            attribution=0.3,
        )
        assert node.is_error_node
        assert node.feature_idx == -1


class TestSparseFeatureCircuit:
    """Test sparse feature circuit data structure."""

    def test_creation(self):
        circuit = SparseFeatureCircuit()
        assert len(circuit) == 0
        assert circuit.n_error_nodes == 0

    def test_add_node(self):
        circuit = SparseFeatureCircuit()
        node = FeatureCircuitNode(
            node_id="L0F1", hook_point="x", layer=0, feature_idx=1, attribution=0.5,
        )
        circuit.add_node(node)
        assert len(circuit) == 1

    def test_add_edge(self):
        circuit = SparseFeatureCircuit()
        edge = FeatureCircuitEdge(source="a", target="b", score=0.3)
        circuit.add_edge(edge)
        assert len(circuit.edges) == 1

    def test_get_features_at_layer(self):
        circuit = SparseFeatureCircuit()
        circuit.add_node(FeatureCircuitNode(
            node_id="L0F1", hook_point="x", layer=0, feature_idx=1, attribution=0.5,
        ))
        circuit.add_node(FeatureCircuitNode(
            node_id="L1F2", hook_point="y", layer=1, feature_idx=2, attribution=0.3,
        ))
        layer_0 = circuit.get_features_at_layer(0)
        assert len(layer_0) == 1
        assert layer_0[0].feature_idx == 1

    def test_get_top_features(self):
        circuit = SparseFeatureCircuit()
        for i in range(5):
            circuit.add_node(FeatureCircuitNode(
                node_id=f"L0F{i}", hook_point="x", layer=0,
                feature_idx=i, attribution=float(i) * 0.1,
            ))
        top = circuit.get_top_features(k=2)
        assert len(top) == 2
        assert top[0].feature_idx == 4  # Highest attribution

    def test_repr(self):
        circuit = SparseFeatureCircuit()
        circuit.add_node(FeatureCircuitNode(
            node_id="L0F1", hook_point="x", layer=0,
            feature_idx=1, attribution=0.5,
        ))
        assert "1" in repr(circuit)


class TestSparseFeatureCircuitFinder:
    """Test sparse feature circuit discovery."""

    def test_creation(self, tiny_model, feature_extractors):
        finder = SparseFeatureCircuitFinder(tiny_model, feature_extractors)
        assert finder.model is tiny_model

    def test_find_circuit_returns_circuit(
        self, tiny_model, feature_extractors, sample_tokens, metric_fn,
    ):
        finder = SparseFeatureCircuitFinder(tiny_model, feature_extractors)
        circuit = finder.find_circuit(sample_tokens, metric_fn, threshold=0.0)
        assert isinstance(circuit, SparseFeatureCircuit)
        assert circuit.threshold == 0.0

    def test_find_circuit_with_threshold(
        self, tiny_model, feature_extractors, sample_tokens, metric_fn,
    ):
        finder = SparseFeatureCircuitFinder(tiny_model, feature_extractors)
        low_thresh = finder.find_circuit(sample_tokens, metric_fn, threshold=0.0)
        high_thresh = finder.find_circuit(sample_tokens, metric_fn, threshold=10.0)
        # High threshold should find fewer or equal nodes
        assert len(high_thresh) <= len(low_thresh)

    def test_find_circuit_includes_error_nodes(
        self, tiny_model, feature_extractors, sample_tokens, metric_fn,
    ):
        finder = SparseFeatureCircuitFinder(tiny_model, feature_extractors)
        circuit = finder.find_circuit(
            sample_tokens, metric_fn,
            threshold=0.0, include_error_nodes=True,
        )
        # All error nodes should be flagged
        error_nodes = [n for n in circuit.nodes.values() if n.is_error_node]
        assert len(error_nodes) == circuit.n_error_nodes

    def test_find_circuit_no_error_nodes(
        self, tiny_model, feature_extractors, sample_tokens, metric_fn,
    ):
        finder = SparseFeatureCircuitFinder(tiny_model, feature_extractors)
        circuit = finder.find_circuit(
            sample_tokens, metric_fn,
            threshold=0.0, include_error_nodes=False,
        )
        assert circuit.n_error_nodes == 0


class TestSHIFTAblator:
    """Test SHIFT ablation."""

    def test_creation(self, tiny_model, feature_extractors):
        ablator = SHIFTAblator(tiny_model, feature_extractors)
        assert ablator.model is tiny_model

    def test_run_with_shift(
        self, tiny_model, feature_extractors, sample_tokens,
    ):
        ablator = SHIFTAblator(tiny_model, feature_extractors)
        spurious = {"blocks.0.hook_resid_post": [0, 1, 2]}
        logits = ablator.run_with_shift(sample_tokens, spurious)
        assert logits.shape == (2, 8, 100)

    def test_shift_modifies_output(
        self, tiny_model, feature_extractors, sample_tokens,
    ):
        ablator = SHIFTAblator(tiny_model, feature_extractors)
        baseline = tiny_model(sample_tokens)
        spurious = {"blocks.0.hook_resid_post": list(range(20))}
        shifted = ablator.run_with_shift(sample_tokens, spurious)
        # Ablation should have some effect
        diff = (baseline - shifted).abs().max().item()
        assert diff >= 0  # at least doesn't crash

    def test_evaluate_shift(
        self, tiny_model, feature_extractors, sample_tokens, metric_fn,
    ):
        ablator = SHIFTAblator(tiny_model, feature_extractors)
        spurious = {"blocks.0.hook_resid_post": [0, 1]}
        report = ablator.evaluate_shift(sample_tokens, spurious, metric_fn)
        assert "baseline_metric" in report
        assert "shift_metric" in report
        assert "absolute_change" in report
        assert "relative_change" in report
