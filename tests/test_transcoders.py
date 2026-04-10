"""Tests for transcoder forward pass, skip connection, and cross-layer variants."""

import torch
import pytest

from mech_interp.transcoders import (
    Transcoder,
    SkipTranscoder,
    CrossLayerTranscoder,
    TranscoderConfig,
    TranscoderTrainer,
)


@pytest.fixture
def tc_config():
    return TranscoderConfig(d_model=32, d_hidden=64, l1_coeff=1e-4, n_layers=3, device="cpu")


@pytest.fixture
def sample_data():
    mlp_in = torch.randn(8, 32)
    mlp_out = torch.randn(8, 32)
    return mlp_in, mlp_out


class TestTranscoder:
    """Test standard transcoder."""

    def test_forward_shapes(self, tc_config, sample_data):
        tc = Transcoder(tc_config)
        mlp_in, mlp_out = sample_data
        pred, features, loss_dict = tc(mlp_in, mlp_out)
        assert pred.shape == (8, 32)
        assert features.shape == (8, 64)

    def test_forward_loss_dict(self, tc_config, sample_data):
        tc = Transcoder(tc_config)
        mlp_in, mlp_out = sample_data
        _, _, loss_dict = tc(mlp_in, mlp_out)
        assert "mse_loss" in loss_dict
        assert "l1_loss" in loss_dict
        assert "total_loss" in loss_dict
        assert "l0" in loss_dict

    def test_forward_no_target(self, tc_config):
        tc = Transcoder(tc_config)
        mlp_in = torch.randn(8, 32)
        pred, features, loss_dict = tc(mlp_in, mlp_output=None)
        assert pred.shape == (8, 32)
        assert len(loss_dict) == 0  # No loss when no target

    def test_encode_nonnegative(self, tc_config):
        tc = Transcoder(tc_config)
        features = tc.encode(torch.randn(4, 32))
        assert (features >= 0).all()

    def test_encode_shape(self, tc_config):
        tc = Transcoder(tc_config)
        features = tc.encode(torch.randn(4, 32))
        assert features.shape == (4, 64)

    def test_decode_shape(self, tc_config):
        tc = Transcoder(tc_config)
        features = torch.randn(4, 64)
        output = tc.decode(features)
        assert output.shape == (4, 32)

    def test_losses_nonnegative(self, tc_config, sample_data):
        tc = Transcoder(tc_config)
        mlp_in, mlp_out = sample_data
        _, _, loss_dict = tc(mlp_in, mlp_out)
        assert loss_dict["mse_loss"].item() >= 0
        assert loss_dict["l1_loss"].item() >= 0
        assert loss_dict["total_loss"].item() >= 0


class TestSkipTranscoder:
    """Test skip transcoder with affine bypass."""

    def test_forward_shapes(self, tc_config, sample_data):
        tc = SkipTranscoder(tc_config)
        mlp_in, mlp_out = sample_data
        pred, features, loss_dict = tc(mlp_in, mlp_out)
        assert pred.shape == (8, 32)
        assert features.shape == (8, 64)

    def test_skip_connection_exists(self, tc_config):
        tc = SkipTranscoder(tc_config)
        assert hasattr(tc, "W_skip")
        assert hasattr(tc, "b_skip")

    def test_skip_output(self, tc_config):
        tc = SkipTranscoder(tc_config)
        x = torch.randn(4, 32)
        skip_out = tc.skip(x)
        assert skip_out.shape == (4, 32)

    def test_skip_initialized_as_identity(self, tc_config):
        tc = SkipTranscoder(tc_config)
        # W_skip is initialized as identity
        assert torch.allclose(tc.W_skip.data, torch.eye(32))
        assert torch.allclose(tc.b_skip.data, torch.zeros(32))

    def test_loss_dict_keys(self, tc_config, sample_data):
        tc = SkipTranscoder(tc_config)
        mlp_in, mlp_out = sample_data
        _, _, loss_dict = tc(mlp_in, mlp_out)
        assert "total_loss" in loss_dict
        assert "mse_loss" in loss_dict
        assert "l1_loss" in loss_dict

    def test_skip_contributes_to_output(self, tc_config):
        """Output should differ from pure sparse path."""
        tc = SkipTranscoder(tc_config)
        x = torch.randn(4, 32)
        # Get sparse-only output
        features = tc.encode(x)
        sparse_only = tc.decode(features)
        # Get full output (sparse + skip)
        full_pred, _, _ = tc(x)
        # They should be different since skip adds to sparse
        assert not torch.allclose(sparse_only, full_pred)


class TestCrossLayerTranscoder:
    """Test cross-layer transcoder."""

    def test_forward_shapes(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        resid = torch.randn(8, 32)
        mlp_outputs = {i: torch.randn(8, 32) for i in range(3)}
        predictions, features, loss_dict = clt(resid, mlp_outputs)
        assert len(predictions) == 3
        for i in range(3):
            assert predictions[i].shape == (8, 32)
        assert features.shape == (8, 64)

    def test_forward_without_targets(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        resid = torch.randn(8, 32)
        predictions, features, loss_dict = clt(resid, mlp_outputs=None)
        assert len(predictions) == 3
        assert len(loss_dict) == 0

    def test_encode_shape(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        features = clt.encode(torch.randn(4, 32))
        assert features.shape == (4, 64)

    def test_encode_nonnegative(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        features = clt.encode(torch.randn(4, 32))
        assert (features >= 0).all()

    def test_decode_for_layer(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        features = torch.randn(4, 64)
        for layer_idx in range(3):
            output = clt.decode_for_layer(features, layer_idx)
            assert output.shape == (4, 32)

    def test_loss_dict_keys(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        resid = torch.randn(8, 32)
        mlp_outputs = {i: torch.randn(8, 32) for i in range(3)}
        _, _, loss_dict = clt(resid, mlp_outputs)
        assert "total_loss" in loss_dict
        assert "mse_loss" in loss_dict
        assert "l1_loss" in loss_dict
        assert "l0" in loss_dict

    def test_per_layer_decoders_independent(self, tc_config):
        clt = CrossLayerTranscoder(tc_config)
        features = torch.randn(4, 64)
        outputs = [clt.decode_for_layer(features, i) for i in range(3)]
        # Different decoders should give different outputs
        assert not torch.allclose(outputs[0], outputs[1])


class TestTranscoderTrainer:
    """Test transcoder training pipeline."""

    def test_train_step(self, tc_config, sample_data):
        tc = Transcoder(tc_config)
        trainer = TranscoderTrainer(tc, tc_config)
        mlp_in, mlp_out = sample_data
        metrics = trainer.train_step(mlp_in, mlp_out)
        assert "total_loss" in metrics
        assert trainer.step == 1

    def test_train_multiple_steps(self, tc_config):
        tc = Transcoder(tc_config)
        trainer = TranscoderTrainer(tc, tc_config)

        def data_iter():
            while True:
                yield torch.randn(8, 32), torch.randn(8, 32)

        metrics = trainer.train(data_iter(), n_steps=10, verbose=False)
        assert len(metrics) == 10
        assert trainer.step == 10

    def test_collect_mlp_pairs(self, small_model, sample_tokens):
        mlp_in, mlp_out = TranscoderTrainer.collect_mlp_pairs(
            small_model, sample_tokens, layer=0
        )
        # hook_pre / hook_post capture d_mlp activations
        assert mlp_in.shape[0] == sample_tokens.shape[0]
        assert mlp_out.shape[0] == sample_tokens.shape[0]
