"""Tests for safety interpretability (CCS, backdoor detection, sycophancy)."""

import torch
import pytest

from mech_interp.safety import (
    CCS, CCSResult,
    BackdoorDetector, BackdoorReport,
    SycophancyAnalyzer, SycophancyReport,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    return HookedTransformer(cfg)


class TestCCS:
    """Test Contrast-Consistent Search."""

    def test_creation(self):
        ccs = CCS(d_model=16, n_steps=10, n_restarts=2)
        assert ccs.d_model == 16

    def test_train_returns_result(self):
        ccs = CCS(d_model=16, n_steps=10, n_restarts=2)
        pos = torch.randn(30, 16)
        neg = torch.randn(30, 16) + 0.5  # slight shift
        result = ccs.train(pos, neg)
        assert isinstance(result, CCSResult)
        assert result.direction.shape == (16,)
        assert 0 <= result.consistency <= 1.0

    def test_train_with_labels(self):
        ccs = CCS(d_model=16, n_steps=20, n_restarts=2)
        pos = torch.randn(30, 16)
        neg = torch.randn(30, 16)
        labels = torch.randint(0, 2, (30,))
        result = ccs.train(pos, neg, labels=labels)
        assert result.accuracy is not None
        assert 0 <= result.accuracy <= 1.0

    def test_direction_is_unit_norm(self):
        ccs = CCS(d_model=16, n_steps=5, n_restarts=1)
        pos = torch.randn(20, 16)
        neg = torch.randn(20, 16)
        result = ccs.train(pos, neg)
        assert abs(result.direction.norm().item() - 1.0) < 1e-4


class TestBackdoorDetector:
    """Test backdoor detection."""

    def test_creation(self, tiny_model):
        detector = BackdoorDetector(tiny_model)
        assert detector.anomaly_threshold > 0

    def test_detect_via_anomaly(self, tiny_model):
        detector = BackdoorDetector(tiny_model, anomaly_threshold=2.0)
        clean = torch.randint(0, 100, (4, 8))
        suspicious = torch.randint(0, 100, (4, 8))
        report = detector.detect_via_anomaly(clean, suspicious)
        assert isinstance(report, BackdoorReport)
        assert 0 <= report.p_value <= 2.0

    def test_detect_via_sae_features(self, tiny_model):
        from mech_interp.sae import SAEConfig, StandardSAE
        detector = BackdoorDetector(tiny_model)
        sae = StandardSAE(SAEConfig(d_model=32, d_sae=16, device="cpu"))
        clean = torch.randint(0, 100, (4, 8))
        suspicious = torch.randint(0, 100, (4, 8))
        trigger_features = detector.detect_via_sae_features(
            clean, suspicious, sae, "blocks.0.hook_resid_post",
        )
        assert isinstance(trigger_features, dict)


class TestSycophancyAnalyzer:
    """Test sycophancy analysis."""

    def test_creation(self, tiny_model):
        analyzer = SycophancyAnalyzer(tiny_model)
        assert "hook_resid_post" in analyzer.hook_point

    def test_extract_direction(self, tiny_model):
        analyzer = SycophancyAnalyzer(tiny_model)
        agreeing = torch.randint(0, 50, (4, 8))
        disagreeing = torch.randint(50, 100, (4, 8))
        direction = analyzer.extract_direction(agreeing, disagreeing)
        assert direction.shape == (32,)
        assert abs(direction.norm().item() - 1.0) < 1e-4

    def test_evaluate_and_neutralize(self, tiny_model):
        analyzer = SycophancyAnalyzer(tiny_model)
        agreeing = torch.randint(0, 50, (4, 8))
        disagreeing = torch.randint(50, 100, (4, 8))
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        report = analyzer.evaluate_and_neutralize(
            agreeing, disagreeing, metric_fn,
        )
        assert isinstance(report, SycophancyReport)
        assert report.direction.shape == (32,)

    def test_anti_sycophancy_steering(self, tiny_model):
        analyzer = SycophancyAnalyzer(tiny_model)
        agreeing = torch.randint(0, 50, (4, 8))
        disagreeing = torch.randint(50, 100, (4, 8))
        direction = analyzer.extract_direction(agreeing, disagreeing)
        tokens = torch.randint(0, 100, (2, 8))
        logits = analyzer.apply_anti_sycophancy_steering(tokens, direction)
        assert logits.shape == (2, 8, 100)
