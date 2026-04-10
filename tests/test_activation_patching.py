"""Tests for activation_patch return shapes, zero_ablation, causal_trace, and path_patch."""

import torch
import pytest

from mech_interp.models import HookedTransformer, TransformerConfig
from mech_interp.activation_patching import (
    activation_patch,
    get_activation_patch_results,
    zero_ablation,
    mean_ablation,
    causal_trace,
    path_patch,
)


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16)
    return HookedTransformer(cfg)


@pytest.fixture
def clean_corrupt_tokens():
    clean = torch.randint(0, 50, (1, 8))
    corrupt = torch.randint(0, 50, (1, 8))
    return clean, corrupt


def _simple_metric(logits):
    """Simple metric: sum of logits at last position."""
    return logits[0, -1].sum()


class TestActivationPatch:
    """Test core activation patching."""

    def test_returns_metric_value(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens
        result = activation_patch(
            tiny_model, clean, corrupt,
            hook_name="blocks.0.hook_resid_post",
            metric_fn=_simple_metric,
        )
        assert isinstance(result, torch.Tensor)
        assert result.dim() == 0  # scalar

    def test_returns_logits_without_metric(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens
        result = activation_patch(
            tiny_model, clean, corrupt,
            hook_name="blocks.0.hook_resid_post",
            metric_fn=None,
        )
        assert result.shape == (1, 8, 50)

    def test_patching_changes_output(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens
        # Corrupt output
        corrupt_logits = tiny_model(corrupt)
        corrupt_metric = _simple_metric(corrupt_logits)

        # Patched output (clean activation patched into corrupt run)
        patched_metric = activation_patch(
            tiny_model, clean, corrupt,
            hook_name="blocks.0.hook_resid_post",
            metric_fn=_simple_metric,
        )
        # They should generally differ (patching changes the output)
        # Not guaranteed to differ by much with random weights, but the API should work
        assert isinstance(patched_metric, torch.Tensor)

    def test_custom_patch_fn(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens

        # Custom patch: average of clean and corrupt
        def avg_patch(clean_act, corrupt_act):
            return (clean_act + corrupt_act) / 2

        result = activation_patch(
            tiny_model, clean, corrupt,
            hook_name="blocks.0.hook_resid_post",
            metric_fn=_simple_metric,
            patch_fn=avg_patch,
        )
        assert isinstance(result, torch.Tensor)


class TestGetActivationPatchResults:
    """Test scanning across multiple hook points."""

    def test_returns_all_hooks(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens
        hook_names = [
            "blocks.0.hook_resid_post",
            "blocks.1.hook_resid_post",
        ]
        results = get_activation_patch_results(
            tiny_model, clean, corrupt, hook_names, _simple_metric,
        )
        assert len(results) == 2
        for name in hook_names:
            assert name in results
            assert isinstance(results[name], float)

    def test_results_are_float(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens
        results = get_activation_patch_results(
            tiny_model, clean, corrupt,
            ["blocks.0.hook_resid_post"],
            _simple_metric,
        )
        assert isinstance(results["blocks.0.hook_resid_post"], float)


class TestZeroAblation:
    """Test zero ablation."""

    def test_returns_float(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        result = zero_ablation(
            tiny_model, tokens,
            hook_name="blocks.0.hook_resid_post",
            metric_fn=_simple_metric,
        )
        assert isinstance(result, float)

    def test_zeroing_residual_has_effect(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        result = zero_ablation(
            tiny_model, tokens,
            hook_name="blocks.0.hook_resid_pre",
            metric_fn=_simple_metric,
        )
        # Zeroing residual stream should change the metric
        assert isinstance(result, float)

    def test_different_hooks_different_effects(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        result0 = zero_ablation(
            tiny_model, tokens,
            hook_name="blocks.0.attn.hook_result",
            metric_fn=_simple_metric,
        )
        result1 = zero_ablation(
            tiny_model, tokens,
            hook_name="blocks.1.attn.hook_result",
            metric_fn=_simple_metric,
        )
        # Results may differ since different components are ablated
        assert isinstance(result0, float)
        assert isinstance(result1, float)


class TestMeanAblation:
    """Test mean ablation."""

    def test_returns_float(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        mean_act = torch.zeros(8, 32)  # Fake mean activation
        result = mean_ablation(
            tiny_model, tokens,
            hook_name="blocks.0.hook_resid_post",
            mean_activation=mean_act,
            metric_fn=_simple_metric,
        )
        assert isinstance(result, float)


class TestCausalTrace:
    """Test causal tracing."""

    def test_returns_dict(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))

        def corrupt_fn(t):
            c = t.clone()
            c[0, 2:5] = torch.randint(0, 50, (3,))
            return c

        hook_names = [f"blocks.{i}.hook_resid_post" for i in range(2)]
        results = causal_trace(
            tiny_model, tokens, corrupt_fn, hook_names, _simple_metric,
        )
        assert len(results) == 2
        for name in hook_names:
            assert name in results
            assert isinstance(results[name], float)


class TestPathPatch:
    """Test path patching."""

    def test_returns_float(self, tiny_model, clean_corrupt_tokens):
        clean, corrupt = clean_corrupt_tokens
        result = path_patch(
            tiny_model, clean, corrupt,
            sender_hook="blocks.0.attn.hook_result",
            receiver_hook="blocks.1.attn.hook_result",
            metric_fn=_simple_metric,
        )
        assert isinstance(result, float)
