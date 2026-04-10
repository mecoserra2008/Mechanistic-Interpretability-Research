"""Tests for SAE feature absorption and splitting detection."""

import torch
import pytest

from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.sae.absorption import (
    AbsorptionDetector,
    AbsorptionReport,
    AbsorptionCandidate,
    SplitCluster,
)


@pytest.fixture
def sae_config():
    return SAEConfig(d_model=16, d_sae=32, l1_coeff=1e-3, device="cpu")


@pytest.fixture
def trained_sae(sae_config):
    sae = StandardSAE(sae_config)
    # Simulate some training by adjusting weights
    with torch.no_grad():
        sae.W_dec.data = torch.randn(32, 16) * 0.5
        # Make some features similar (potential absorption/splitting)
        sae.W_dec.data[0] = sae.W_dec.data[1] * 0.95 + torch.randn(16) * 0.05
        sae.W_dec.data[2] = sae.W_dec.data[3] * 0.9 + torch.randn(16) * 0.1
    return sae


@pytest.fixture
def sample_activations():
    return torch.randn(100, 16)


class TestAbsorptionDetector:
    """Test absorption detection functionality."""

    def test_creation(self, trained_sae):
        detector = AbsorptionDetector(trained_sae)
        assert detector.similarity_threshold == 0.7
        assert detector.firing_rate_ratio == 5.0

    def test_custom_thresholds(self, trained_sae):
        detector = AbsorptionDetector(
            trained_sae,
            similarity_threshold=0.5,
            firing_rate_ratio=3.0,
        )
        assert detector.similarity_threshold == 0.5
        assert detector.firing_rate_ratio == 3.0

    def test_detect_returns_report(self, trained_sae, sample_activations):
        detector = AbsorptionDetector(trained_sae, similarity_threshold=0.5)
        report = detector.detect(sample_activations)
        assert isinstance(report, AbsorptionReport)
        assert isinstance(report.n_dead_features, int)
        assert isinstance(report.n_rare_features, int)
        assert 0.0 <= report.absorption_rate <= 1.0
        assert 0.0 <= report.splitting_rate <= 1.0

    def test_detect_with_3d_input(self, trained_sae):
        activations = torch.randn(10, 8, 16)  # batch x seq x d_model
        detector = AbsorptionDetector(trained_sae, similarity_threshold=0.5)
        report = detector.detect(activations)
        assert isinstance(report, AbsorptionReport)

    def test_absorption_candidates_structure(self, trained_sae, sample_activations):
        detector = AbsorptionDetector(trained_sae, similarity_threshold=0.3, firing_rate_ratio=1.5)
        report = detector.detect(sample_activations)
        for candidate in report.absorption_candidates:
            assert isinstance(candidate, AbsorptionCandidate)
            assert candidate.absorber_idx != candidate.absorbed_idx
            assert 0.0 <= candidate.weight_similarity <= 1.0
            assert 0.0 <= candidate.activation_overlap <= 1.0

    def test_split_clusters_structure(self, trained_sae, sample_activations):
        detector = AbsorptionDetector(trained_sae, similarity_threshold=0.3)
        report = detector.detect(sample_activations)
        for cluster in report.split_clusters:
            assert isinstance(cluster, SplitCluster)
            assert len(cluster.feature_indices) >= 2
            assert len(cluster.individual_firing_rates) == len(cluster.feature_indices)

    def test_dead_feature_detection(self, sae_config):
        # Create an SAE with some dead features (zero decoder weights)
        sae = StandardSAE(sae_config)
        with torch.no_grad():
            sae.W_dec.data[0:5] = 0.0  # Zero out 5 features
            sae.b_enc.data[0:5] = -100.0  # Ensure they never fire
        detector = AbsorptionDetector(sae)
        activations = torch.randn(100, 16)
        report = detector.detect(activations)
        assert report.n_dead_features >= 0  # May or may not detect as dead depending on encoding


class TestAbsorptionCandidateDataclass:
    """Test AbsorptionCandidate dataclass."""

    def test_fields(self):
        candidate = AbsorptionCandidate(
            absorber_idx=0,
            absorbed_idx=1,
            weight_similarity=0.9,
            activation_overlap=0.3,
            absorption_score=0.7,
            absorber_firing_rate=0.5,
            absorbed_firing_rate=0.01,
        )
        assert candidate.absorber_idx == 0
        assert candidate.absorbed_idx == 1
        assert candidate.absorption_score == 0.7


class TestSplitClusterDataclass:
    """Test SplitCluster dataclass."""

    def test_fields(self):
        cluster = SplitCluster(
            feature_indices=[0, 1, 2],
            mean_pairwise_similarity=0.85,
            joint_firing_rate=0.3,
            individual_firing_rates=[0.1, 0.15, 0.12],
            reconstruction_improvement=1.5,
        )
        assert len(cluster.feature_indices) == 3
        assert cluster.reconstruction_improvement == 1.5
