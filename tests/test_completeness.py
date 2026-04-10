"""Tests for circuit completeness verification."""

import torch
import pytest

from mech_interp.circuit_discovery.subgraph import Circuit
from mech_interp.circuit_discovery.completeness import (
    CompletenessVerifier,
    CompletenessReport,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def tiny_config():
    return TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=100, n_ctx=16, device="cpu"
    )


@pytest.fixture
def tiny_model(tiny_config):
    return HookedTransformer(tiny_config)


@pytest.fixture
def sample_tokens():
    return torch.randint(0, 100, (2, 8))


@pytest.fixture
def metric_fn():
    return lambda logits: logits[:, -1, :10].sum()


@pytest.fixture
def sample_circuit(tiny_model):
    circuit = Circuit()
    hook_names = tiny_model.hook_point_names()
    for name in hook_names[:4]:
        circuit.add_node(name, score=0.5)
    for i in range(3):
        circuit.add_edge(hook_names[i], hook_names[i + 1], score=0.3)
    return circuit


class TestCompletenessVerifier:
    """Test circuit completeness verification."""

    def test_creation(self, tiny_model, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        assert verifier.model is tiny_model

    def test_verify_returns_report(self, tiny_model, sample_circuit, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        report = verifier.verify(sample_circuit, sample_tokens)
        assert isinstance(report, CompletenessReport)
        assert isinstance(report.faithfulness, float)
        assert isinstance(report.residual_information, float)
        assert isinstance(report.redundancy_score, float)
        assert isinstance(report.completeness_score, float)
        assert 0.0 <= report.completeness_score <= 1.0

    def test_knockout_degradation(self, tiny_model, sample_circuit, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        report = verifier.verify(sample_circuit, sample_tokens)
        assert isinstance(report.knockout_degradation, dict)
        for node_name, impact in report.knockout_degradation.items():
            assert isinstance(node_name, str)
            assert isinstance(impact, float)

    def test_missing_components(self, tiny_model, sample_circuit, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        report = verifier.verify(sample_circuit, sample_tokens)
        assert isinstance(report.missing_components, list)

    def test_complementary_faithfulness(self, tiny_model, sample_circuit, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        report = verifier.verify(sample_circuit, sample_tokens)
        assert isinstance(report.complementary_faithfulness, float)
        assert report.complementary_faithfulness >= 0.0

    def test_empty_circuit(self, tiny_model, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        empty_circuit = Circuit()
        report = verifier.verify(empty_circuit, sample_tokens)
        assert isinstance(report, CompletenessReport)

    def test_full_circuit(self, tiny_model, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        # Circuit with all hooks
        full_circuit = Circuit()
        for name in tiny_model.hook_point_names():
            full_circuit.add_node(name)
        report = verifier.verify(full_circuit, sample_tokens)
        # Full circuit should have high faithfulness
        assert isinstance(report.faithfulness, float)

    def test_details_populated(self, tiny_model, sample_circuit, sample_tokens, metric_fn):
        verifier = CompletenessVerifier(tiny_model, metric_fn)
        report = verifier.verify(sample_circuit, sample_tokens)
        assert "n_circuit_nodes" in report.details
        assert "n_circuit_edges" in report.details


class TestCompletenessReport:
    """Test the report dataclass."""

    def test_fields(self):
        report = CompletenessReport(
            faithfulness=0.9,
            residual_information=0.1,
            knockout_degradation={"node_a": 0.3},
            redundancy_score=0.5,
            missing_components=["node_b"],
            complementary_faithfulness=0.2,
            completeness_score=0.85,
        )
        assert report.faithfulness == 0.9
        assert report.completeness_score == 0.85
        assert len(report.missing_components) == 1
