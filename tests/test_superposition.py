"""Tests for superposition analysis."""

import torch
import pytest
from mech_interp.superposition import ToyModelSuperposition, FeatureGeometry, InterferenceMeasurer


def test_toy_model_creation():
    """ToyModelSuperposition should create correctly."""
    model = ToyModelSuperposition(n_features=10, d_hidden=5, feature_probability=0.1)
    assert model.n_features == 10
    assert model.d_hidden == 5
    assert model.W.shape == (5, 10)


def test_toy_model_forward():
    """Forward pass should return correct shape."""
    model = ToyModelSuperposition(n_features=10, d_hidden=5)
    x = torch.randn(8, 10).clamp(min=0)
    out = model(x)
    assert out.shape == (8, 10)


def test_toy_model_training():
    """Training should decrease the loss."""
    model = ToyModelSuperposition(n_features=8, d_hidden=4, feature_probability=0.1)
    losses = model.train_model(n_steps=100, verbose=False)
    assert losses[-1] < losses[0]  # Loss should decrease


def test_toy_model_analyze():
    """Analyze should return valid metrics."""
    model = ToyModelSuperposition(n_features=8, d_hidden=4, feature_probability=0.1)
    model.train_model(n_steps=50, verbose=False)
    metrics = model.analyze()
    assert metrics.n_features == 8
    assert metrics.d_hidden == 4
    assert metrics.feature_norms.shape == (8,)
    assert metrics.interference_matrix.shape == (8, 8)


def test_feature_geometry():
    """FeatureGeometry should compute valid metrics."""
    W = torch.randn(5, 10)
    dim = FeatureGeometry.compute_dimensionality(W)
    assert dim.shape == (10,)
    interference = FeatureGeometry.compute_interference(W)
    assert interference.shape == (10, 10)
    assert interference.diag().sum() == 0  # Diagonal should be zero


def test_interference_measurer():
    """InterferenceMeasurer should compute scores."""
    W = torch.randn(5, 10)
    score = InterferenceMeasurer.compute_superposition_score(W)
    assert isinstance(score, float)
    assert score >= 0

    pairs = InterferenceMeasurer.find_interfering_pairs(W, threshold=0.01)
    assert isinstance(pairs, list)
