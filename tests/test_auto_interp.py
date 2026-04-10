"""Tests for automated interpretability scoring and pattern detection."""

import torch
import pytest

from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.auto_interp.scorer import (
    InterpretabilityScorer,
    FeatureInterpretabilityReport,
)
from mech_interp.auto_interp.detector import (
    PatternDetector,
    DetectedPattern,
)


@pytest.fixture
def sae_config():
    return SAEConfig(d_model=16, d_sae=32, l1_coeff=1e-3, device="cpu")


@pytest.fixture
def trained_sae(sae_config):
    sae = StandardSAE(sae_config)
    return sae


@pytest.fixture
def sample_activations():
    return torch.randn(50, 16)


@pytest.fixture
def seq_activations():
    return torch.randn(10, 8, 16)  # batch, seq_len, d_model


class TestInterpretabilityScorer:
    """Test automated interpretability scoring."""

    def test_creation(self, trained_sae):
        scorer = InterpretabilityScorer(trained_sae)
        assert scorer.sae is trained_sae

    def test_score_all_features(self, trained_sae, sample_activations):
        scorer = InterpretabilityScorer(trained_sae)
        reports = scorer.score_all_features(sample_activations)
        assert len(reports) == 32  # d_sae
        for report in reports:
            assert isinstance(report, FeatureInterpretabilityReport)
            assert 0.0 <= report.sharpness_score <= 1.0
            assert 0.0 <= report.specificity_score <= 1.0
            assert 0.0 <= report.polysemanticity_score <= 1.0
            assert 0.0 <= report.composite_score <= 1.0 + 1e-5

    def test_score_top_k_features(self, trained_sae, sample_activations):
        scorer = InterpretabilityScorer(trained_sae)
        reports = scorer.score_all_features(sample_activations, top_k=5)
        assert len(reports) == 5

    def test_score_single_feature(self, trained_sae, sample_activations):
        scorer = InterpretabilityScorer(trained_sae)
        report = scorer.score_feature(0, sample_activations)
        assert isinstance(report, FeatureInterpretabilityReport)
        assert report.feature_idx == 0

    def test_reports_sorted_by_composite(self, trained_sae, sample_activations):
        scorer = InterpretabilityScorer(trained_sae)
        reports = scorer.score_all_features(sample_activations)
        scores = [r.composite_score for r in reports]
        assert scores == sorted(scores, reverse=True)

    def test_3d_input(self, trained_sae, seq_activations):
        scorer = InterpretabilityScorer(trained_sae)
        reports = scorer.score_all_features(seq_activations)
        assert len(reports) == 32

    def test_custom_weights(self, trained_sae, sample_activations):
        scorer = InterpretabilityScorer(
            trained_sae,
            sharpness_weight=0.5,
            specificity_weight=0.1,
            consistency_weight=0.1,
            reconstruction_weight=0.1,
            polysemanticity_weight=0.2,
        )
        reports = scorer.score_all_features(sample_activations)
        assert len(reports) > 0


class TestFeatureInterpretabilityReport:
    """Test the report dataclass."""

    def test_fields(self):
        report = FeatureInterpretabilityReport(
            feature_idx=5,
            sharpness_score=0.8,
            specificity_score=0.7,
            consistency_score=0.6,
            reconstruction_score=0.5,
            polysemanticity_score=0.2,
            composite_score=0.68,
            firing_rate=0.1,
            mean_activation=1.5,
        )
        assert report.feature_idx == 5
        assert report.firing_rate == 0.1


class TestPatternDetector:
    """Test automated pattern detection."""

    def test_creation(self, trained_sae):
        detector = PatternDetector(trained_sae)
        assert detector.sae is trained_sae

    def test_detect_all_patterns(self, trained_sae, seq_activations):
        detector = PatternDetector(trained_sae)
        patterns = detector.detect_all_patterns(seq_activations)
        assert isinstance(patterns, list)
        for pattern in patterns:
            assert isinstance(pattern, DetectedPattern)
            assert pattern.pattern_type in (
                "positional", "frequency", "contextual",
                "compositional", "inhibitory",
            )
            assert 0.0 <= pattern.confidence <= 1.0

    def test_detect_with_2d_input(self, trained_sae, sample_activations):
        detector = PatternDetector(trained_sae)
        patterns = detector.detect_all_patterns(sample_activations)
        assert isinstance(patterns, list)

    def test_detected_pattern_details(self):
        pattern = DetectedPattern(
            feature_idx=3,
            pattern_type="positional",
            confidence=0.85,
            details={"peak_position": 2.0, "entropy": 0.3},
        )
        assert pattern.details["peak_position"] == 2.0
