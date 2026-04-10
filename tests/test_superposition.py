"""Tests for ToyModelSuperposition training and FeatureGeometry computation."""

import torch
import pytest

from mech_interp.superposition import ToyModelSuperposition, FeatureGeometry, InterferenceMeasurer


class TestToyModelSuperposition:
    """Test toy model of superposition."""

    def test_creation(self):
        model = ToyModelSuperposition(n_features=10, d_hidden=5, feature_probability=0.1)
        assert model.n_features == 10
        assert model.d_hidden == 5
        assert model.W.shape == (5, 10)

    def test_forward_shape(self):
        model = ToyModelSuperposition(n_features=10, d_hidden=5)
        x = torch.randn(8, 10).clamp(min=0)
        out = model(x)
        assert out.shape == (8, 10)

    def test_importance_weights(self):
        model = ToyModelSuperposition(n_features=10, d_hidden=5)
        assert model.importance.shape == (10,)
        # Importance should be exponentially decaying
        assert model.importance[0] > model.importance[-1]

    def test_custom_importance(self):
        imp = torch.ones(10)
        model = ToyModelSuperposition(n_features=10, d_hidden=5, importance=imp)
        assert torch.allclose(model.importance, imp)

    def test_compute_loss(self):
        model = ToyModelSuperposition(n_features=10, d_hidden=5)
        x = torch.randn(16, 10).clamp(min=0)
        loss = model.compute_loss(x)
        assert loss.dim() == 0  # scalar
        assert loss.item() >= 0

    def test_training_decreases_loss(self):
        model = ToyModelSuperposition(n_features=8, d_hidden=4, feature_probability=0.1)
        losses = model.train_model(n_steps=200, verbose=False)
        assert losses[-1] < losses[0]

    def test_training_returns_loss_list(self):
        model = ToyModelSuperposition(n_features=8, d_hidden=4)
        losses = model.train_model(n_steps=50, verbose=False)
        assert len(losses) == 50
        assert all(isinstance(l, float) for l in losses)

    def test_analyze_returns_metrics(self):
        model = ToyModelSuperposition(n_features=8, d_hidden=4, feature_probability=0.1)
        model.train_model(n_steps=50, verbose=False)
        metrics = model.analyze()
        assert metrics.n_features == 8
        assert metrics.d_hidden == 4
        assert metrics.feature_norms.shape == (8,)
        assert metrics.interference_matrix.shape == (8, 8)
        assert metrics.dimensionality.shape == (8,)
        assert isinstance(metrics.n_represented, int)
        assert isinstance(metrics.final_loss, float)

    def test_feature_norms_nonnegative(self):
        model = ToyModelSuperposition(n_features=8, d_hidden=4)
        model.train_model(n_steps=50, verbose=False)
        metrics = model.analyze()
        assert (metrics.feature_norms >= 0).all()

    def test_interference_diagonal_zero(self):
        model = ToyModelSuperposition(n_features=8, d_hidden=4)
        model.train_model(n_steps=50, verbose=False)
        metrics = model.analyze()
        assert torch.allclose(metrics.interference_matrix.diag(), torch.zeros(8))


class TestFeatureGeometry:
    """Test FeatureGeometry static methods."""

    def test_compute_dimensionality_shape(self):
        W = torch.randn(5, 10)
        dim = FeatureGeometry.compute_dimensionality(W)
        assert dim.shape == (10,)

    def test_compute_dimensionality_nonnegative(self):
        W = torch.randn(5, 10)
        dim = FeatureGeometry.compute_dimensionality(W)
        assert (dim >= 0).all()

    def test_compute_interference_shape(self):
        W = torch.randn(5, 10)
        interference = FeatureGeometry.compute_interference(W)
        assert interference.shape == (10, 10)

    def test_compute_interference_diagonal_zero(self):
        W = torch.randn(5, 10)
        interference = FeatureGeometry.compute_interference(W)
        assert torch.allclose(interference.diag(), torch.zeros(10))

    def test_compute_interference_nonnegative(self):
        W = torch.randn(5, 10)
        interference = FeatureGeometry.compute_interference(W)
        assert (interference >= 0).all()

    def test_compute_feature_benefit_shape(self):
        W = torch.randn(5, 10)
        importance = torch.ones(10)
        benefit = FeatureGeometry.compute_feature_benefit(W, importance, sparsity=0.05)
        assert benefit.shape == (10,)

    def test_analyze_returns_geometry(self):
        W = torch.randn(5, 10)
        result = FeatureGeometry.analyze(W)
        assert result.effective_dimensions.shape == (10,)
        assert result.pairwise_cosines.shape == (10, 10)
        assert isinstance(result.mean_interference, float)
        assert isinstance(result.max_interference, float)
        assert result.feature_benefit.shape == (10,)

    def test_orthogonal_features_low_interference(self):
        """Orthogonal features should have zero interference."""
        # Create orthogonal feature directions
        W = torch.eye(5, 5)  # 5 features in 5 dimensions (orthogonal)
        interference = FeatureGeometry.compute_interference(W)
        assert torch.allclose(interference, torch.zeros(5, 5), atol=1e-5)

    def test_analyze_with_custom_importance(self):
        W = torch.randn(5, 10)
        importance = torch.arange(10, dtype=torch.float)
        result = FeatureGeometry.analyze(W, importance=importance, sparsity=0.1)
        assert result.feature_benefit.shape == (10,)


class TestInterferenceMeasurer:
    """Test InterferenceMeasurer methods."""

    def test_measure_pairwise_shape(self):
        W = torch.randn(5, 10)
        interference = InterferenceMeasurer.measure_pairwise(W)
        assert interference.shape == (10, 10)

    def test_measure_pairwise_subset(self):
        W = torch.randn(5, 10)
        interference = InterferenceMeasurer.measure_pairwise(W, feature_indices=[0, 1, 2])
        assert interference.shape == (3, 3)

    def test_superposition_score_nonnegative(self):
        W = torch.randn(5, 10)
        score = InterferenceMeasurer.compute_superposition_score(W)
        assert isinstance(score, float)
        assert score >= 0

    def test_find_interfering_pairs(self):
        W = torch.randn(5, 10)
        pairs = InterferenceMeasurer.find_interfering_pairs(W, threshold=0.01)
        assert isinstance(pairs, list)
        for feat_i, feat_j, val in pairs:
            assert feat_i < feat_j  # Upper triangle
            assert val >= 0.01

    def test_find_interfering_pairs_sorted(self):
        W = torch.randn(5, 10)
        pairs = InterferenceMeasurer.find_interfering_pairs(W, threshold=0.0)
        values = [val for _, _, val in pairs]
        assert values == sorted(values, reverse=True)

    def test_neuron_polysemanticity_shape(self):
        W = torch.randn(5, 10)
        poly = InterferenceMeasurer.measure_neuron_polysemanticity(W, threshold=0.1)
        assert poly.shape == (5,)

    def test_neuron_polysemanticity_nonnegative(self):
        W = torch.randn(5, 10)
        poly = InterferenceMeasurer.measure_neuron_polysemanticity(W)
        assert (poly >= 0).all()

    def test_orthogonal_low_superposition_score(self):
        """Orthogonal features should have near-zero superposition score."""
        W = torch.eye(5)  # 5 features in 5 dimensions
        score = InterferenceMeasurer.compute_superposition_score(W)
        assert score < 0.01
