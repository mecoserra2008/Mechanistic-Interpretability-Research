"""Tests for attribution patching (AtP*)."""

import torch
import pytest

from mech_interp.activation_patching import AttributionPatcher, AttributionResult
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    return HookedTransformer(cfg)


@pytest.fixture
def clean_corrupt_tokens():
    clean = torch.randint(0, 100, (2, 8))
    corrupt = torch.randint(0, 100, (2, 8))
    return clean, corrupt


@pytest.fixture
def metric_fn():
    return lambda logits: logits[:, -1, :5].sum()


class TestAttributionPatcher:
    """Test attribution patching."""

    def test_creation(self, tiny_model):
        ap = AttributionPatcher(tiny_model)
        assert ap.model is tiny_model

    def test_patch_all_returns_result(
        self, tiny_model, clean_corrupt_tokens, metric_fn,
    ):
        ap = AttributionPatcher(tiny_model)
        clean, corrupt = clean_corrupt_tokens
        result = ap.patch_all(clean, corrupt, metric_fn)
        assert isinstance(result, AttributionResult)
        assert len(result.scores) > 0
        assert isinstance(result.total_attribution, float)

    def test_top_components_sorted(
        self, tiny_model, clean_corrupt_tokens, metric_fn,
    ):
        ap = AttributionPatcher(tiny_model)
        clean, corrupt = clean_corrupt_tokens
        result = ap.patch_all(clean, corrupt, metric_fn)
        if len(result.top_components) >= 2:
            first = abs(result.scores[result.top_components[0]])
            second = abs(result.scores[result.top_components[1]])
            assert first >= second

    def test_hook_filter(
        self, tiny_model, clean_corrupt_tokens, metric_fn,
    ):
        ap = AttributionPatcher(tiny_model)
        clean, corrupt = clean_corrupt_tokens
        result = ap.patch_all(
            clean, corrupt, metric_fn,
            hook_filter=lambda n: "attn" in n,
        )
        for name in result.scores:
            assert "attn" in name

    def test_integrated_gradients(
        self, tiny_model, clean_corrupt_tokens, metric_fn,
    ):
        ap = AttributionPatcher(tiny_model)
        clean, corrupt = clean_corrupt_tokens
        result = ap.patch_with_integrated_gradients(
            clean, corrupt, metric_fn, n_steps=3,
        )
        assert isinstance(result, AttributionResult)
        assert len(result.scores) > 0

    def test_edge_patching(
        self, tiny_model, clean_corrupt_tokens, metric_fn,
    ):
        ap = AttributionPatcher(tiny_model)
        clean, corrupt = clean_corrupt_tokens
        hooks = tiny_model.hook_point_names()
        upstream = [h for h in hooks if "blocks.0.attn" in h][:2]
        downstream = [h for h in hooks if "blocks.1.attn" in h][:2]
        if upstream and downstream:
            edges = ap.patch_edges(
                clean, corrupt, metric_fn, upstream, downstream,
            )
            assert isinstance(edges, dict)
