"""Tests for Gated, Matryoshka, and End-to-End SAE architectures."""

import torch
import pytest

from mech_interp.sae import (
    SAEConfig, GatedSAE, MatryoshkaSAE, EndToEndSAE,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def sae_config():
    return SAEConfig(d_model=16, d_sae=32, l1_coeff=1e-3, device="cpu")


@pytest.fixture
def sample_activations():
    return torch.randn(20, 16)


class TestGatedSAE:
    """Test Gated SAE."""

    def test_creation(self, sae_config):
        sae = GatedSAE(sae_config)
        assert sae.W_gate.shape == (16, 32)
        assert sae.W_dec.shape == (32, 16)

    def test_encode_shape(self, sae_config, sample_activations):
        sae = GatedSAE(sae_config)
        features = sae.encode(sample_activations)
        assert features.shape == (20, 32)

    def test_encode_nonnegative(self, sae_config, sample_activations):
        sae = GatedSAE(sae_config)
        features = sae.encode(sample_activations)
        assert (features >= 0).all()

    def test_forward_returns_tuple(self, sae_config, sample_activations):
        sae = GatedSAE(sae_config)
        x_hat, features, loss_dict = sae(sample_activations)
        assert x_hat.shape == sample_activations.shape
        assert features.shape == (20, 32)

    def test_loss_has_aux(self, sae_config, sample_activations):
        sae = GatedSAE(sae_config)
        _, _, loss_dict = sae(sample_activations)
        assert "aux_loss" in loss_dict
        assert "mse_loss" in loss_dict
        assert "l1_loss" in loss_dict
        assert "total_loss" in loss_dict
        assert "l0" in loss_dict

    def test_gate_only_encode(self, sae_config, sample_activations):
        sae = GatedSAE(sae_config)
        gate_only = sae.encode_gate_only(sample_activations)
        assert gate_only.shape == (20, 32)
        assert (gate_only >= 0).all()

    def test_training_decreases_loss(self, sae_config, sample_activations):
        sae = GatedSAE(sae_config)
        optimizer = torch.optim.Adam(sae.parameters(), lr=1e-2)
        initial_loss = sae(sample_activations)[2]["mse_loss"].item()
        for _ in range(20):
            _, _, loss_dict = sae(sample_activations)
            optimizer.zero_grad()
            loss_dict["total_loss"].backward()
            optimizer.step()
        final_loss = sae(sample_activations)[2]["mse_loss"].item()
        assert final_loss <= initial_loss + 1e-3


class TestMatryoshkaSAE:
    """Test Matryoshka SAE with nested features."""

    def test_creation(self, sae_config):
        sae = MatryoshkaSAE(sae_config)
        assert sae.cfg.d_sae == 32
        assert len(sae.nested_sizes) > 0

    def test_custom_nested_sizes(self, sae_config):
        sae = MatryoshkaSAE(sae_config, nested_sizes=[8, 16, 32])
        assert sae.nested_sizes == [8, 16, 32]

    def test_invalid_nested_size_raises(self, sae_config):
        with pytest.raises(ValueError):
            MatryoshkaSAE(sae_config, nested_sizes=[100])

    def test_encode_full(self, sae_config, sample_activations):
        sae = MatryoshkaSAE(sae_config)
        features = sae.encode(sample_activations)
        assert features.shape == (20, 32)

    def test_encode_truncated(self, sae_config, sample_activations):
        sae = MatryoshkaSAE(sae_config)
        features = sae.encode_truncated(sample_activations, size=8)
        assert features.shape == (20, 8)

    def test_forward_nested_losses(self, sae_config, sample_activations):
        sae = MatryoshkaSAE(sae_config, nested_sizes=[8, 16, 32])
        _, _, loss_dict = sae(sample_activations)
        assert "mse_m8" in loss_dict
        assert "mse_m16" in loss_dict
        assert "mse_m32" in loss_dict
        assert "total_loss" in loss_dict

    def test_feature_importance(self, sae_config):
        sae = MatryoshkaSAE(sae_config, nested_sizes=[8, 16, 32])
        importance = sae.get_feature_importance()
        assert importance.shape == (32,)
        # Earlier features should have lower (more important) scores
        assert importance[0] <= importance[31]


class TestEndToEndSAE:
    """Test end-to-end SAE."""

    @pytest.fixture
    def tiny_model(self):
        cfg = TransformerConfig(
            d_model=16, n_layers=2, n_heads=2,
            d_vocab=100, n_ctx=16, device="cpu",
        )
        return HookedTransformer(cfg)

    def test_creation(self, sae_config, tiny_model):
        e2e = EndToEndSAE(
            sae_config, tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        assert e2e.hook_point == "blocks.0.hook_resid_post"

    def test_model_frozen(self, sae_config, tiny_model):
        e2e = EndToEndSAE(
            sae_config, tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        for p in e2e.model.parameters():
            assert not p.requires_grad

    def test_encode_decode(self, sae_config, tiny_model, sample_activations):
        e2e = EndToEndSAE(
            sae_config, tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        features = e2e.encode(sample_activations)
        assert features.shape == (20, 32)
        reconstruction = e2e.decode(features)
        assert reconstruction.shape == (20, 16)

    def test_run_with_sae(self, sae_config, tiny_model):
        e2e = EndToEndSAE(
            sae_config, tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        tokens = torch.randint(0, 100, (2, 8))
        logits = e2e.run_with_sae(tokens)
        assert logits.shape == (2, 8, 100)

    def test_compute_e2e_loss(self, sae_config, tiny_model):
        e2e = EndToEndSAE(
            sae_config, tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        tokens = torch.randint(0, 100, (2, 8))
        loss_dict = e2e.compute_e2e_loss(tokens)
        assert "kl_loss" in loss_dict
        assert "l1_loss" in loss_dict
        assert "total_loss" in loss_dict
        assert "mse_loss" in loss_dict
        assert loss_dict["kl_loss"].item() >= 0

    def test_proxy_standard_forward(
        self, sae_config, tiny_model, sample_activations,
    ):
        e2e = EndToEndSAE(
            sae_config, tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        x_hat, features, loss_dict = e2e(sample_activations)
        assert x_hat.shape == sample_activations.shape
