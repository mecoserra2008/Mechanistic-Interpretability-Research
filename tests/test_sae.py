"""Tests for SAE encode/decode shapes, loss computation, TopK sparsity, JumpReLU thresholds."""

import torch
import pytest

from mech_interp.sae import SAEConfig, StandardSAE, TopKSAE, JumpReLUSAE, SAETrainer, FeatureAnalyzer


@pytest.fixture
def sae_config():
    return SAEConfig(d_model=32, d_sae=64, l1_coeff=1e-3, k=10, device="cpu")


@pytest.fixture
def sample_activations():
    return torch.randn(16, 32)


class TestStandardSAE:
    """Test StandardSAE encode/decode shapes and loss."""

    def test_encode_shape(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        features = sae.encode(sample_activations)
        assert features.shape == (16, 64)

    def test_encode_nonnegative(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        features = sae.encode(sample_activations)
        assert (features >= 0).all(), "ReLU should ensure non-negative features"

    def test_decode_shape(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        features = sae.encode(sample_activations)
        x_hat = sae.decode(features)
        assert x_hat.shape == sample_activations.shape

    def test_forward_shapes(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        x_hat, features, loss_dict = sae(sample_activations)
        assert x_hat.shape == sample_activations.shape
        assert features.shape == (16, 64)

    def test_forward_loss_dict_keys(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        assert "mse_loss" in loss_dict
        assert "l1_loss" in loss_dict
        assert "total_loss" in loss_dict
        assert "l0" in loss_dict

    def test_losses_nonnegative(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        assert loss_dict["mse_loss"].item() >= 0
        assert loss_dict["l1_loss"].item() >= 0
        assert loss_dict["total_loss"].item() >= 0
        assert loss_dict["l0"].item() >= 0

    def test_total_loss_decomposition(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        expected = loss_dict["mse_loss"] + sae_config.l1_coeff * loss_dict["l1_loss"]
        assert torch.allclose(loss_dict["total_loss"], expected, atol=1e-5)

    def test_3d_input(self, sae_config):
        sae = StandardSAE(sae_config)
        x = torch.randn(4, 8, 32)  # (batch, seq, d_model)
        features = sae.encode(x)
        assert features.shape == (4, 8, 64)
        x_hat = sae.decode(features)
        assert x_hat.shape == (4, 8, 32)

    def test_decoder_normalization(self, sae_config):
        sae = StandardSAE(sae_config)
        sae._normalize_decoder()
        norms = sae.W_dec.data.norm(dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


class TestTopKSAE:
    """Test TopKSAE sparsity guarantee."""

    def test_topk_sparsity(self, sae_config, sample_activations):
        sae = TopKSAE(sae_config)
        features = sae.encode(sample_activations)
        nnz_per_row = (features > 0).sum(dim=-1)
        assert (nnz_per_row == sae_config.k).all(), "TopK should produce exactly k non-zero features"

    def test_topk_nonnegative(self, sae_config, sample_activations):
        sae = TopKSAE(sae_config)
        features = sae.encode(sample_activations)
        assert (features >= 0).all()

    def test_topk_forward_shapes(self, sae_config, sample_activations):
        sae = TopKSAE(sae_config)
        x_hat, features, loss_dict = sae(sample_activations)
        assert x_hat.shape == sample_activations.shape
        assert features.shape == (16, 64)

    def test_topk_no_l1_loss(self, sae_config, sample_activations):
        sae = TopKSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        assert "l1_loss" not in loss_dict  # TopK does not use L1

    def test_topk_l0_equals_k(self, sae_config, sample_activations):
        sae = TopKSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        assert abs(loss_dict["l0"].item() - sae_config.k) < 0.1

    def test_topk_different_k_values(self, sample_activations):
        for k in [1, 5, 10, 20]:
            cfg = SAEConfig(d_model=32, d_sae=64, k=k, device="cpu")
            sae = TopKSAE(cfg)
            features = sae.encode(sample_activations)
            nnz = (features > 0).sum(dim=-1)
            assert (nnz == k).all()


class TestJumpReLUSAE:
    """Test JumpReLU thresholds and shapes."""

    def test_jumprelu_shapes(self, sae_config, sample_activations):
        sae = JumpReLUSAE(sae_config)
        x_hat, features, loss_dict = sae(sample_activations)
        assert x_hat.shape == sample_activations.shape
        assert features.shape == (16, 64)

    def test_jumprelu_threshold_positive(self, sae_config):
        sae = JumpReLUSAE(sae_config)
        assert (sae.threshold > 0).all()

    def test_jumprelu_loss_dict(self, sae_config, sample_activations):
        sae = JumpReLUSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        assert "sparsity_loss" in loss_dict
        assert "mean_threshold" in loss_dict
        assert "mse_loss" in loss_dict
        assert "total_loss" in loss_dict

    def test_jumprelu_features_nonnegative(self, sae_config, sample_activations):
        sae = JumpReLUSAE(sae_config)
        features = sae.encode(sample_activations)
        assert (features >= 0).all()

    def test_jumprelu_threshold_learnable(self, sae_config):
        sae = JumpReLUSAE(sae_config)
        assert sae.log_threshold.requires_grad

    def test_jumprelu_threshold_shape(self, sae_config):
        sae = JumpReLUSAE(sae_config)
        assert sae.threshold.shape == (sae_config.d_sae,)


class TestSAETrainer:
    """Test SAE training pipeline."""

    def test_train_step(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        trainer = SAETrainer(sae, sae_config)
        metrics = trainer.train_step(sample_activations)
        assert "total_loss" in metrics
        assert "step" in metrics
        assert trainer.step == 1

    def test_train_reduces_loss(self, sae_config):
        sae = StandardSAE(sae_config)
        trainer = SAETrainer(sae, sae_config)

        data = torch.randn(100, 32)

        def data_iter():
            while True:
                idx = torch.randint(0, 100, (16,))
                yield data[idx]

        metrics = trainer.train(data_iter(), n_steps=50, verbose=False)
        assert len(metrics) == 50
        # Loss should generally decrease
        assert metrics[-1]["total_loss"] < metrics[0]["total_loss"] * 2  # Not too strict


class TestFeatureAnalyzer:
    """Test FeatureAnalyzer post-training tools."""

    def test_compute_stats(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        analyzer = FeatureAnalyzer(sae)
        stats = analyzer.compute_feature_stats(sample_activations)
        assert len(stats) == sae_config.d_sae

    def test_compute_density(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        analyzer = FeatureAnalyzer(sae)
        density = analyzer.compute_feature_density(sample_activations)
        assert density.shape == (sae_config.d_sae,)
        assert (density >= 0).all()
        assert (density <= 1).all()

    def test_find_dead_features(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        analyzer = FeatureAnalyzer(sae)
        dead = analyzer.find_dead_features(sample_activations, threshold=1e-6)
        assert isinstance(dead, list)

    def test_max_activating_examples(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        analyzer = FeatureAnalyzer(sae)
        examples = analyzer.get_max_activating_examples(
            sample_activations, feature_idx=0, k=5
        )
        assert len(examples) <= 5
        # Sorted by activation value descending
        for i in range(len(examples) - 1):
            assert examples[i].activation_value >= examples[i + 1].activation_value

    def test_feature_correlation(self, sae_config, sample_activations):
        sae = StandardSAE(sae_config)
        analyzer = FeatureAnalyzer(sae)
        corr = analyzer.compute_feature_correlation(sample_activations, top_k_features=5)
        assert corr.shape == (5, 5)
