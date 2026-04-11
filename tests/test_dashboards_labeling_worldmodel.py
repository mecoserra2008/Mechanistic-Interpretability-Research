"""Tests for feature dashboards, automated labeling, and world model probing."""

import torch
import pytest

from mech_interp.auto_interp import (
    FeatureDashboardBuilder, FeatureDashboard,
    AutomatedLabeler, FeatureLabel,
)
from mech_interp.probing import WorldModelProbe, WorldModelReport
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.sae import SAEConfig, StandardSAE


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=16, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    return HookedTransformer(cfg)


@pytest.fixture
def trained_sae():
    return StandardSAE(SAEConfig(d_model=16, d_sae=16, device="cpu"))


class TestFeatureDashboardBuilder:
    """Test feature dashboard construction."""

    def test_creation(self, trained_sae):
        builder = FeatureDashboardBuilder(trained_sae)
        assert builder.sae is trained_sae

    def test_build_basic(self, trained_sae):
        builder = FeatureDashboardBuilder(trained_sae)
        acts = torch.randn(30, 16)
        dashboards = builder.build(acts)
        assert len(dashboards) == 16
        for d in dashboards:
            assert isinstance(d, FeatureDashboard)
            assert 0 <= d.firing_rate <= 1

    def test_build_with_tokens(self, trained_sae):
        builder = FeatureDashboardBuilder(trained_sae)
        acts = torch.randn(5, 8, 16)
        tokens = torch.randint(0, 100, (5, 8))
        dashboards = builder.build(acts, tokens=tokens)
        assert len(dashboards) == 16

    def test_build_with_model_logit_attribution(self, trained_sae, tiny_model):
        builder = FeatureDashboardBuilder(trained_sae, model=tiny_model)
        acts = torch.randn(20, 16)
        dashboards = builder.build(acts, top_k_logits=3)
        for d in dashboards:
            # May or may not have logit attribution depending on whether
            # tiny_model has unembed.W_U
            assert isinstance(d.top_positive_logits, list)

    def test_build_specific_features(self, trained_sae):
        builder = FeatureDashboardBuilder(trained_sae)
        acts = torch.randn(20, 16)
        dashboards = builder.build(acts, feature_indices=[0, 5, 10])
        assert len(dashboards) == 3
        idxs = [d.feature_idx for d in dashboards]
        assert idxs == [0, 5, 10]

    def test_histogram_has_bins(self, trained_sae):
        builder = FeatureDashboardBuilder(trained_sae)
        acts = torch.randn(50, 16)
        dashboards = builder.build(acts, n_hist_bins=10)
        for d in dashboards:
            assert len(d.activation_histogram) == 10


class TestAutomatedLabeler:
    """Test automated feature labeling."""

    def test_creation(self, trained_sae):
        labeler = AutomatedLabeler(trained_sae)
        assert labeler.sae is trained_sae

    def test_label_all(self, trained_sae):
        labeler = AutomatedLabeler(trained_sae)
        acts = torch.randn(5, 8, 16)
        tokens = torch.randint(0, 100, (5, 8))
        labels = labeler.label_all(acts, tokens=tokens)
        assert len(labels) == 16
        for label in labels:
            assert isinstance(label, FeatureLabel)
            assert isinstance(label.label, str)
            assert 0 <= label.confidence <= 1.0

    def test_label_with_categories(self, trained_sae):
        labeler = AutomatedLabeler(trained_sae)
        acts = torch.randn(5, 8, 16)
        tokens = torch.randint(0, 100, (5, 8))
        categories = {"low": list(range(0, 20)), "high": list(range(80, 100))}
        labels = labeler.label_all(
            acts, tokens=tokens, token_categories=categories,
        )
        assert len(labels) == 16

    def test_dead_feature_detection(self):
        sae = StandardSAE(SAEConfig(d_model=16, d_sae=8, device="cpu"))
        with torch.no_grad():
            sae.W_enc.data = torch.zeros_like(sae.W_enc.data)
            sae.b_enc.data = torch.full_like(sae.b_enc.data, -100.0)
        labeler = AutomatedLabeler(sae)
        acts = torch.randn(50, 16)
        labels = labeler.label_all(acts)
        # All features should be marked dead
        assert all("dead" in l.label for l in labels)


class TestWorldModelProbe:
    """Test world model probing."""

    def test_creation(self, tiny_model):
        probe = WorldModelProbe(tiny_model)
        assert probe.model is tiny_model

    def test_train_layer_probes(self, tiny_model):
        probe = WorldModelProbe(tiny_model)
        tokens = torch.randint(0, 100, (4, 8))
        labels = torch.randint(0, 3, (4, 8))
        report = probe.train_layer_probes(
            tokens, labels, n_classes=3, epochs=5,
        )
        assert isinstance(report, WorldModelReport)
        assert len(report.layer_accuracies) > 0
        assert report.best_layer >= 0

    def test_causal_intervention(self, tiny_model):
        probe = WorldModelProbe(tiny_model)
        tokens = torch.randint(0, 100, (4, 8))
        labels = torch.randint(0, 3, (4, 8))
        report = probe.train_layer_probes(
            tokens, labels, n_classes=3, epochs=5,
        )
        target_state = torch.zeros(3)
        target_state[0] = 1.0
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        effect = probe.causal_intervention(
            tokens, report.best_layer, target_state, metric_fn,
        )
        assert isinstance(effect, float)
        assert effect >= 0

    def test_causal_intervention_without_probe_raises(self, tiny_model):
        probe = WorldModelProbe(tiny_model)
        tokens = torch.randint(0, 100, (2, 8))
        target_state = torch.zeros(3)
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        with pytest.raises(ValueError):
            probe.causal_intervention(tokens, 0, target_state, metric_fn)
