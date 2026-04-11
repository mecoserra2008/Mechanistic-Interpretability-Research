"""Tests for Crosscoder training and model diffing."""

import torch
import pytest

from mech_interp.sae.crosscoder import (
    Crosscoder,
    CrosscoderConfig,
    CrosscoderTrainer,
    ModelDiffReport,
)


@pytest.fixture
def crosscoder_config():
    return CrosscoderConfig(
        d_model=16,
        d_sae=32,
        n_sites=2,
        l1_coeff=1e-3,
        device="cpu",
    )


@pytest.fixture
def sample_site_activations():
    return [torch.randn(8, 16), torch.randn(8, 16)]


class TestCrosscoderConfig:
    """Test crosscoder configuration."""

    def test_creation(self):
        cfg = CrosscoderConfig(d_model=32, d_sae=64, n_sites=3)
        assert cfg.d_model == 32
        assert cfg.n_sites == 3

    def test_defaults(self):
        cfg = CrosscoderConfig()
        assert cfg.n_sites == 2
        assert cfg.normalize_decoder is True


class TestCrosscoder:
    """Test crosscoder model."""

    def test_creation(self, crosscoder_config):
        cc = Crosscoder(crosscoder_config)
        assert cc.cfg.d_model == 16
        assert cc.W_enc.shape == (32, 32)  # (n_sites * d_model, d_sae)
        assert cc.W_dec.shape == (2, 32, 16)  # (n_sites, d_sae, d_model)

    def test_encode_shape(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        features = cc.encode(sample_site_activations)
        assert features.shape == (8, 32)

    def test_encode_nonnegative(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        features = cc.encode(sample_site_activations)
        assert (features >= 0).all()

    def test_encode_wrong_sites_raises(self, crosscoder_config):
        cc = Crosscoder(crosscoder_config)
        with pytest.raises(ValueError):
            cc.encode([torch.randn(8, 16)])

    def test_decode_returns_list(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        features = cc.encode(sample_site_activations)
        recons = cc.decode(features)
        assert len(recons) == 2
        for r in recons:
            assert r.shape == (8, 16)

    def test_forward_shapes(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        recons, features, loss_dict = cc(sample_site_activations)
        assert len(recons) == 2
        assert features.shape == (8, 32)

    def test_forward_loss_keys(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        _, _, loss_dict = cc(sample_site_activations)
        for key in ("mse_loss", "l1_loss", "total_loss", "l0"):
            assert key in loss_dict
        assert "mse_site_0" in loss_dict
        assert "mse_site_1" in loss_dict

    def test_decoder_normalized_at_init(self, crosscoder_config):
        """Each feature's total norm across sites should equal 1."""
        cc = Crosscoder(crosscoder_config)
        per_site_sq = cc.W_dec.pow(2).sum(dim=-1)  # (n_sites, d_sae)
        total_norm = per_site_sq.sum(dim=0).sqrt()  # (d_sae,)
        assert torch.allclose(total_norm, torch.ones_like(total_norm), atol=1e-5)

    def test_analyze_model_diff_returns_report(self, crosscoder_config):
        cc = Crosscoder(crosscoder_config)
        report = cc.analyze_model_diff()
        assert isinstance(report, ModelDiffReport)
        assert report.relative_norms.shape == (2, 32)
        assert report.diff_scores.shape == (32,)

    def test_analyze_model_diff_site_specific(self, crosscoder_config):
        # Create a crosscoder with extreme per-site specialization
        cc = Crosscoder(crosscoder_config)
        with torch.no_grad():
            cc.W_dec.data[0, :10] = torch.randn(10, 16) * 3.0  # site 0 big
            cc.W_dec.data[1, :10] = torch.randn(10, 16) * 0.001  # site 1 tiny
        report = cc.analyze_model_diff(specific_threshold=0.7)
        assert len(report.site_specific_features[0]) > 0

    def test_site_decoder_norms(self, crosscoder_config):
        cc = Crosscoder(crosscoder_config)
        norms = cc.site_decoder_norms(0)
        assert norms.shape == (2,)

    def test_decoder_norm_weighting_false(self):
        cfg = CrosscoderConfig(
            d_model=16, d_sae=32, n_sites=2,
            decoder_norm_weighting=False,
        )
        cc = Crosscoder(cfg)
        site_acts = [torch.randn(8, 16), torch.randn(8, 16)]
        _, _, loss_dict = cc(site_acts)
        assert loss_dict["l1_loss"].item() >= 0


class TestCrosscoderTrainer:
    """Test crosscoder training."""

    def test_creation(self, crosscoder_config):
        cc = Crosscoder(crosscoder_config)
        trainer = CrosscoderTrainer(cc)
        assert trainer.crosscoder is cc

    def test_train_step(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        trainer = CrosscoderTrainer(cc)
        loss_dict = trainer.train_step(sample_site_activations)
        assert "total_loss" in loss_dict
        assert isinstance(loss_dict["total_loss"], float)

    def test_train_decreases_loss(self, crosscoder_config, sample_site_activations):
        cc = Crosscoder(crosscoder_config)
        trainer = CrosscoderTrainer(cc)
        initial = trainer.train_step(sample_site_activations)
        for _ in range(20):
            trainer.train_step(sample_site_activations)
        final = trainer.train_step(sample_site_activations)
        assert final["mse_loss"] <= initial["mse_loss"] + 1e-4

    def test_train_batch_list(self, crosscoder_config):
        cc = Crosscoder(crosscoder_config)
        trainer = CrosscoderTrainer(cc)
        batches = [
            [torch.randn(4, 16), torch.randn(4, 16)] for _ in range(5)
        ]
        losses = trainer.train(batches, verbose=False)
        assert len(losses) == 5
