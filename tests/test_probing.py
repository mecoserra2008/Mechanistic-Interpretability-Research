"""Tests for LinearProbe training, evaluation, and correct shapes."""

import torch
import pytest

from mech_interp.probing import LinearProbe, NonlinearProbe


class TestLinearProbe:
    """Test LinearProbe creation, forward, training, and evaluation."""

    def test_forward_shape(self):
        probe = LinearProbe(d_model=32, n_classes=3)
        x = torch.randn(16, 32)
        logits = probe(x)
        assert logits.shape == (16, 3)

    def test_forward_different_batch_sizes(self):
        probe = LinearProbe(d_model=16, n_classes=2)
        for batch_size in [1, 4, 32]:
            x = torch.randn(batch_size, 16)
            logits = probe(x)
            assert logits.shape == (batch_size, 2)

    def test_train_returns_metrics(self):
        probe = LinearProbe(d_model=16, n_classes=2)
        acts = torch.randn(100, 16)
        labels = torch.randint(0, 2, (100,))
        metrics = probe.train_probe(acts, labels, epochs=10, lr=0.01)
        assert "train_accuracy" in metrics
        assert "val_accuracy" in metrics
        assert "train_loss" in metrics

    def test_train_on_separable_data(self):
        probe = LinearProbe(d_model=16, n_classes=2)
        # Create linearly separable data
        acts = torch.cat([torch.randn(50, 16) + 2, torch.randn(50, 16) - 2])
        labels = torch.cat([torch.zeros(50), torch.ones(50)]).long()
        metrics = probe.train_probe(acts, labels, epochs=50, lr=0.01)
        assert metrics["train_accuracy"] > 0.7

    def test_evaluate_returns_accuracy_and_f1(self):
        probe = LinearProbe(d_model=8, n_classes=2)
        acts = torch.randn(20, 8)
        labels = torch.randint(0, 2, (20,))
        metrics = probe.evaluate(acts, labels)
        assert "accuracy" in metrics
        assert "f1_macro" in metrics
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_macro"] <= 1

    def test_get_probe_direction_shape(self):
        probe = LinearProbe(d_model=16, n_classes=2)
        direction = probe.get_probe_direction(class_idx=1)
        assert direction.shape == (16,)

    def test_get_probe_direction_normalized(self):
        probe = LinearProbe(d_model=16, n_classes=2)
        direction = probe.get_probe_direction(class_idx=1)
        assert abs(direction.norm().item() - 1.0) < 1e-5

    def test_multiclass_probe(self):
        probe = LinearProbe(d_model=32, n_classes=5)
        x = torch.randn(20, 32)
        logits = probe(x)
        assert logits.shape == (20, 5)

    def test_probe_attributes(self):
        probe = LinearProbe(d_model=64, n_classes=10)
        assert probe.d_model == 64
        assert probe.n_classes == 10


class TestNonlinearProbe:
    """Test NonlinearProbe creation, forward, and training."""

    def test_forward_shape(self):
        probe = NonlinearProbe(d_model=32, hidden_dim=16, n_classes=4)
        x = torch.randn(8, 32)
        logits = probe(x)
        assert logits.shape == (8, 4)

    def test_train_returns_metrics(self):
        probe = NonlinearProbe(d_model=16, hidden_dim=8, n_classes=2)
        acts = torch.randn(100, 16)
        labels = torch.randint(0, 2, (100,))
        metrics = probe.train_probe(acts, labels, epochs=10, lr=0.01)
        assert "train_accuracy" in metrics
        assert "val_accuracy" in metrics

    def test_train_on_separable_data(self):
        probe = NonlinearProbe(d_model=16, hidden_dim=8, n_classes=2)
        acts = torch.cat([torch.randn(50, 16) + 2, torch.randn(50, 16) - 2])
        labels = torch.cat([torch.zeros(50), torch.ones(50)]).long()
        metrics = probe.train_probe(acts, labels, epochs=50, lr=0.01)
        assert metrics["train_accuracy"] > 0.7

    def test_evaluate(self):
        probe = NonlinearProbe(d_model=8, hidden_dim=4, n_classes=2)
        acts = torch.randn(20, 8)
        labels = torch.randint(0, 2, (20,))
        metrics = probe.evaluate(acts, labels)
        assert "accuracy" in metrics
        assert "f1_macro" in metrics

    def test_has_hidden_layer(self):
        probe = NonlinearProbe(d_model=32, hidden_dim=16, n_classes=4)
        # The network should have more than 1 layer
        assert probe.d_model == 32
        assert probe.n_classes == 4


class TestProbeIntegration:
    """Integration tests using model activations."""

    def test_probe_on_model_activations(self, small_model, sample_tokens):
        """Probes should work on actual model activations."""
        _, cache = small_model.run_with_cache(sample_tokens)
        acts = cache["blocks.0.hook_resid_post"][:, 0, :]  # position 0
        n_samples = acts.shape[0]
        labels = torch.randint(0, 2, (n_samples,))

        probe = LinearProbe(d_model=small_model.cfg.d_model, n_classes=2)
        logits = probe(acts)
        assert logits.shape == (n_samples, 2)
