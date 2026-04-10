"""Tests for attention pattern extraction and QK/OV analysis shapes."""

import torch
import pytest

from mech_interp.models import HookedTransformer, TransformerConfig
from mech_interp.attention import (
    extract_attention_patterns,
    get_attention_pattern,
    score_head_importance,
    analyze_qk_circuit,
    analyze_ov_circuit,
    QKAnalysis,
    OVAnalysis,
)


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16)
    return HookedTransformer(cfg)


class TestExtractAttentionPatterns:
    """Test attention pattern extraction."""

    def test_extracts_all_heads(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        patterns = extract_attention_patterns(tiny_model, tokens)
        expected_heads = tiny_model.cfg.n_layers * tiny_model.cfg.n_heads
        assert len(patterns) == expected_heads

    def test_pattern_shape(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        patterns = extract_attention_patterns(tiny_model, tokens)
        for (layer, head), pattern in patterns.items():
            assert pattern.shape == (1, 8, 8)  # (batch, seq_q, seq_k)

    def test_pattern_sums_to_one(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        patterns = extract_attention_patterns(tiny_model, tokens)
        for pattern in patterns.values():
            row_sums = pattern.sum(dim=-1)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_pattern_nonnegative(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        patterns = extract_attention_patterns(tiny_model, tokens)
        for pattern in patterns.values():
            assert (pattern >= 0).all()

    def test_layer_filter(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        patterns = extract_attention_patterns(tiny_model, tokens, layers=[0])
        assert len(patterns) == tiny_model.cfg.n_heads
        for (layer, head) in patterns:
            assert layer == 0

    def test_batch_dimension(self, tiny_model):
        tokens = torch.randint(0, 50, (4, 8))
        patterns = extract_attention_patterns(tiny_model, tokens)
        for pattern in patterns.values():
            assert pattern.shape[0] == 4

    def test_different_seq_lengths(self, tiny_model):
        for seq_len in [4, 8, 12]:
            tokens = torch.randint(0, 50, (1, seq_len))
            patterns = extract_attention_patterns(tiny_model, tokens)
            for pattern in patterns.values():
                assert pattern.shape == (1, seq_len, seq_len)


class TestGetAttentionPattern:
    """Test single head pattern extraction."""

    def test_single_head_shape(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        pattern = get_attention_pattern(tiny_model, tokens, layer=0, head=0)
        assert pattern.shape == (1, 8, 8)

    def test_single_head_sums_to_one(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        pattern = get_attention_pattern(tiny_model, tokens, layer=0, head=0)
        row_sums = pattern.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


class TestScoreHeadImportance:
    """Test head importance scoring via ablation."""

    def test_returns_all_heads(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        metric_fn = lambda logits: logits[0, -1].sum()
        scores = score_head_importance(tiny_model, tokens, metric_fn)
        expected = tiny_model.cfg.n_layers * tiny_model.cfg.n_heads
        assert len(scores) == expected

    def test_score_keys_are_tuples(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        metric_fn = lambda logits: logits[0, -1].sum()
        scores = score_head_importance(tiny_model, tokens, metric_fn)
        for key in scores:
            assert isinstance(key, tuple)
            assert len(key) == 2

    def test_scores_are_floats(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        metric_fn = lambda logits: logits[0, -1].sum()
        scores = score_head_importance(tiny_model, tokens, metric_fn)
        for score in scores.values():
            assert isinstance(score, float)

    def test_layer_filter(self, tiny_model):
        tokens = torch.randint(0, 50, (1, 8))
        metric_fn = lambda logits: logits[0, -1].sum()
        scores = score_head_importance(tiny_model, tokens, metric_fn, layers=[0])
        assert len(scores) == tiny_model.cfg.n_heads
        for (layer, head) in scores:
            assert layer == 0


class TestQKAnalysis:
    """Test QK circuit analysis."""

    def test_returns_qk_analysis(self, tiny_model):
        result = analyze_qk_circuit(tiny_model, layer=0, head=0)
        assert isinstance(result, QKAnalysis)

    def test_qk_shape(self, tiny_model):
        result = analyze_qk_circuit(tiny_model, layer=0, head=0)
        d_model = tiny_model.cfg.d_model
        assert result.W_QK.shape == (d_model, d_model)

    def test_eigenvalues(self, tiny_model):
        result = analyze_qk_circuit(tiny_model, layer=0, head=0, n_eigenvalues=5)
        assert len(result.eigenvalues) == 5

    def test_eigenvectors_shape(self, tiny_model):
        result = analyze_qk_circuit(tiny_model, layer=0, head=0, n_eigenvalues=5)
        d_model = tiny_model.cfg.d_model
        assert result.eigenvectors.shape == (d_model, 5)

    def test_layer_head_stored(self, tiny_model):
        result = analyze_qk_circuit(tiny_model, layer=1, head=1)
        assert result.layer == 1
        assert result.head == 1

    def test_positional_component(self, tiny_model):
        result = analyze_qk_circuit(tiny_model, layer=0, head=0)
        assert result.positional_component is not None
        n_ctx = tiny_model.cfg.n_ctx
        assert result.positional_component.shape == (n_ctx, n_ctx)


class TestOVAnalysis:
    """Test OV circuit analysis."""

    def test_returns_ov_analysis(self, tiny_model):
        result = analyze_ov_circuit(tiny_model, layer=0, head=0)
        assert isinstance(result, OVAnalysis)

    def test_ov_shape(self, tiny_model):
        result = analyze_ov_circuit(tiny_model, layer=0, head=0)
        d_model = tiny_model.cfg.d_model
        assert result.W_OV.shape == (d_model, d_model)

    def test_copying_score_is_float(self, tiny_model):
        result = analyze_ov_circuit(tiny_model, layer=0, head=0)
        assert isinstance(result.copying_score, float)

    def test_eigenvalues(self, tiny_model):
        result = analyze_ov_circuit(tiny_model, layer=0, head=0, n_eigenvalues=5)
        assert len(result.eigenvalues) == 5

    def test_layer_head_stored(self, tiny_model):
        result = analyze_ov_circuit(tiny_model, layer=1, head=0)
        assert result.layer == 1
        assert result.head == 0
