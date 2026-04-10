"""Tests for LogitLens output shapes and layer count."""

import torch
import pytest

from mech_interp.models import HookedTransformer, TransformerConfig
from mech_interp.lens import LogitLens, TunedLens


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16)
    return HookedTransformer(cfg)


class TestLogitLens:
    """Test LogitLens output shapes and behavior."""

    def test_run_returns_dict(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        results = lens.run(tiny_model, tokens)
        assert isinstance(results, dict)

    def test_run_has_all_layers(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        results = lens.run(tiny_model, tokens)
        assert len(results) == tiny_model.cfg.n_layers

    def test_run_layer_indices(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        results = lens.run(tiny_model, tokens)
        for layer_idx in range(tiny_model.cfg.n_layers):
            assert layer_idx in results

    def test_output_shape(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        results = lens.run(tiny_model, tokens)
        for layer_idx, logits in results.items():
            assert logits.shape == (1, 8, 50)

    def test_batch_dimension(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (4, 8))
        results = lens.run(tiny_model, tokens)
        for layer_idx, logits in results.items():
            assert logits.shape[0] == 4

    def test_different_seq_lengths(self, tiny_model):
        lens = LogitLens(tiny_model)
        for seq_len in [4, 8, 12]:
            tokens = torch.randint(0, 50, (1, seq_len))
            results = lens.run(tiny_model, tokens)
            for logits in results.values():
                assert logits.shape[1] == seq_len

    def test_prediction_trajectory_shape(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        trajectory = lens.get_prediction_trajectory(
            tiny_model, tokens, target_pos=7, target_token=5,
        )
        assert trajectory.shape == (tiny_model.cfg.n_layers,)

    def test_prediction_trajectory_values(self, tiny_model):
        lens = LogitLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        trajectory = lens.get_prediction_trajectory(
            tiny_model, tokens, target_pos=7, target_token=5,
        )
        # Probabilities should be between 0 and 1
        assert (trajectory >= 0).all()
        assert (trajectory <= 1).all()


class TestTunedLens:
    """Test TunedLens creation, running, and training."""

    def test_creation(self, tiny_model):
        tl = TunedLens(tiny_model)
        assert len(tl.W_lens) == tiny_model.cfg.n_layers
        assert len(tl.b_lens) == tiny_model.cfg.n_layers

    def test_initial_weights_are_identity(self, tiny_model):
        tl = TunedLens(tiny_model)
        for i in range(tiny_model.cfg.n_layers):
            assert torch.allclose(tl.W_lens[i].data, torch.eye(32))
            assert torch.allclose(tl.b_lens[i].data, torch.zeros(32))

    def test_run_returns_dict(self, tiny_model):
        tl = TunedLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        results = tl.run(tiny_model, tokens)
        assert isinstance(results, dict)
        assert len(results) == tiny_model.cfg.n_layers

    def test_run_output_shape(self, tiny_model):
        tl = TunedLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))
        results = tl.run(tiny_model, tokens)
        for logits in results.values():
            assert logits.shape == (1, 8, 50)

    def test_forward_single_layer(self, tiny_model):
        tl = TunedLens(tiny_model)
        resid = torch.randn(1, 8, 32)
        logits = tl.forward(resid, layer_idx=0)
        assert logits.shape == (1, 8, 50)

    def test_train_lens(self, tiny_model):
        tl = TunedLens(tiny_model)
        tokens = torch.randint(0, 50, (4, 8))
        result = tl.train_lens(tiny_model, tokens, epochs=2, lr=1e-3)
        assert "loss_history" in result
        assert len(result["loss_history"]) == 2

    def test_untrained_matches_logit_lens(self, tiny_model):
        """An untrained TunedLens (identity init) should match LogitLens."""
        ll = LogitLens(tiny_model)
        tl = TunedLens(tiny_model)
        tokens = torch.randint(0, 50, (1, 8))

        ll_results = ll.run(tiny_model, tokens)
        tl_results = tl.run(tiny_model, tokens)

        for layer_idx in range(tiny_model.cfg.n_layers):
            assert torch.allclose(ll_results[layer_idx], tl_results[layer_idx], atol=1e-4)
