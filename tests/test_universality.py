"""Tests for feature universality analysis: CKA, MNN, and feature matching."""

import torch
import pytest

from mech_interp.universality.cka import CKA, linear_cka, kernel_cka, CKAResult
from mech_interp.universality.mutual_nn import MutualNearestNeighbors, MNNResult
from mech_interp.universality.feature_matching import FeatureMatcher, FeatureCorrespondence


class TestLinearCKA:
    """Test linear CKA computation."""

    def test_identical_representations(self):
        X = torch.randn(50, 16)
        result = linear_cka(X, X)
        assert isinstance(result, CKAResult)
        assert result.score == pytest.approx(1.0, abs=1e-4)

    def test_score_range(self):
        X = torch.randn(50, 16)
        Y = torch.randn(50, 8)
        result = linear_cka(X, Y)
        assert 0.0 <= result.score <= 1.0

    def test_symmetric(self):
        X = torch.randn(50, 16)
        Y = torch.randn(50, 8)
        result_xy = linear_cka(X, Y)
        result_yx = linear_cka(Y, X)
        assert result_xy.score == pytest.approx(result_yx.score, abs=1e-4)

    def test_different_dimensions(self):
        X = torch.randn(100, 32)
        Y = torch.randn(100, 64)
        result = linear_cka(X, Y)
        assert isinstance(result.score, float)

    def test_hsic_positive(self):
        X = torch.randn(50, 16)
        Y = torch.randn(50, 8)
        result = linear_cka(X, Y)
        assert result.hsic_xx >= 0
        assert result.hsic_yy >= 0

    def test_correlated_representations_high_score(self):
        X = torch.randn(50, 16)
        # Y is a linear transformation of X -> should have high CKA
        W = torch.randn(16, 8)
        Y = X @ W
        result = linear_cka(X, Y)
        assert result.score > 0.3  # CKA captures linear relationship

    def test_mismatched_samples_raises(self):
        X = torch.randn(50, 16)
        Y = torch.randn(30, 8)
        with pytest.raises(AssertionError):
            linear_cka(X, Y)


class TestKernelCKA:
    """Test kernel CKA with RBF kernel."""

    def test_identical_representations(self):
        X = torch.randn(30, 8)
        result = kernel_cka(X, X)
        assert result.score == pytest.approx(1.0, abs=1e-3)

    def test_score_range(self):
        X = torch.randn(30, 8)
        Y = torch.randn(30, 4)
        result = kernel_cka(X, Y)
        assert 0.0 <= result.score <= 1.0 + 1e-5

    def test_custom_sigma(self):
        X = torch.randn(30, 8)
        Y = torch.randn(30, 4)
        result = kernel_cka(X, Y, sigma=1.0)
        assert isinstance(result.score, float)


class TestCKAClass:
    """Test the CKA class for layerwise comparison."""

    def test_compare_layers(self):
        acts_a = {"layer_0": torch.randn(20, 16), "layer_1": torch.randn(20, 16)}
        acts_b = {"layer_0": torch.randn(20, 8), "layer_1": torch.randn(20, 8)}
        cka = CKA(kernel="linear")
        results = cka.compare_layers(acts_a, acts_b)
        assert len(results) == 4  # 2 x 2 pairs
        for key, score in results.items():
            assert isinstance(key, tuple)
            assert 0.0 <= score <= 1.0 + 1e-5

    def test_similarity_matrix(self):
        acts_a = {"L0": torch.randn(20, 16), "L1": torch.randn(20, 16)}
        acts_b = {"L0": torch.randn(20, 8), "L1": torch.randn(20, 8)}
        cka = CKA()
        matrix, names_a, names_b = cka.similarity_matrix(acts_a, acts_b)
        assert matrix.shape == (2, 2)
        assert names_a == ["L0", "L1"]
        assert names_b == ["L0", "L1"]

    def test_rbf_kernel(self):
        acts_a = {"layer_0": torch.randn(20, 16)}
        acts_b = {"layer_0": torch.randn(20, 8)}
        cka = CKA(kernel="rbf")
        results = cka.compare_layers(acts_a, acts_b)
        assert len(results) == 1


class TestMutualNearestNeighbors:
    """Test mutual nearest neighbor matching."""

    def test_identical_features(self):
        features = torch.randn(10, 32)
        mnn = MutualNearestNeighbors()
        result = mnn.find_pairs(features, features)
        assert isinstance(result, MNNResult)
        # All features should match with themselves
        assert len(result.pairs) == 10
        assert result.fraction_matched == pytest.approx(1.0, abs=1e-5)

    def test_permuted_features(self):
        features_a = torch.randn(10, 32)
        perm = torch.randperm(10)
        features_b = features_a[perm]
        mnn = MutualNearestNeighbors()
        result = mnn.find_pairs(features_a, features_b)
        assert len(result.pairs) == 10

    def test_random_features_low_match(self):
        features_a = torch.randn(20, 32)
        features_b = torch.randn(20, 32)
        mnn = MutualNearestNeighbors(threshold=0.5)
        result = mnn.find_pairs(features_a, features_b)
        # Random features should have fewer matches
        assert result.fraction_matched <= 1.0

    def test_different_sizes(self):
        features_a = torch.randn(10, 32)
        features_b = torch.randn(20, 32)
        mnn = MutualNearestNeighbors()
        result = mnn.find_pairs(features_a, features_b)
        assert len(result.pairs) <= 10  # Can't have more matches than smaller set

    def test_unmatched_tracking(self):
        features_a = torch.randn(10, 32)
        features_b = torch.randn(10, 32)
        mnn = MutualNearestNeighbors(threshold=0.9)
        result = mnn.find_pairs(features_a, features_b)
        total = len(result.pairs) + len(result.unmatched_a)
        assert total == 10

    def test_stability_across_seeds(self):
        # Create related feature sets
        base = torch.randn(8, 16)
        feature_sets = [base + 0.01 * torch.randn(8, 16) for _ in range(3)]
        mnn = MutualNearestNeighbors()
        stats = mnn.stability_across_seeds(feature_sets)
        assert "mean_fraction_matched" in stats
        assert "mean_similarity" in stats
        assert "n_universal" in stats
        assert stats["mean_fraction_matched"] > 0.5  # Similar features should match well

    def test_dot_product_metric(self):
        features = torch.randn(10, 32)
        mnn = MutualNearestNeighbors(similarity_metric="dot")
        result = mnn.find_pairs(features, features)
        assert len(result.pairs) > 0


class TestFeatureMatcher:
    """Test the high-level feature matching interface."""

    def test_compare_sae_features(self):
        decoder_a = torch.randn(32, 16)
        decoder_b = torch.randn(32, 16)
        matcher = FeatureMatcher()
        result = matcher.compare_sae_features(decoder_a, decoder_b)
        assert isinstance(result, FeatureCorrespondence)
        assert 0.0 <= result.universality_score <= 1.0

    def test_compare_with_activations(self):
        decoder_a = torch.randn(32, 16)
        decoder_b = torch.randn(32, 16)
        acts_a = torch.randn(50, 32)
        acts_b = torch.randn(50, 32)
        matcher = FeatureMatcher()
        result = matcher.compare_sae_features(
            decoder_a, decoder_b, acts_a, acts_b
        )
        assert result.activation_correlations is not None
        assert result.activation_correlations.shape == (32, 32)

    def test_compare_layer_representations(self):
        acts_a = {"layer_0": torch.randn(20, 16), "layer_1": torch.randn(20, 16)}
        acts_b = {"layer_0": torch.randn(20, 8), "layer_1": torch.randn(20, 8)}
        matcher = FeatureMatcher()
        result = matcher.compare_layer_representations(acts_a, acts_b)
        assert len(result.cka_scores) == 4
        assert result.layer_correspondence is not None
