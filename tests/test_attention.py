"""Tests for attention pattern analysis."""

import torch
import pytest
from mech_interp.models import HookedTransformer, TransformerConfig
from mech_interp.attention import extract_attention_patterns, analyze_qk_circuit, analyze_ov_circuit


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16)
    return HookedTransformer(cfg)


def test_extract_patterns(tiny_model):
    """Should extract patterns for all heads."""
    tokens = torch.randint(0, 50, (1, 8))
    patterns = extract_attention_patterns(tiny_model, tokens)
    expected_heads = tiny_model.cfg.n_layers * tiny_model.cfg.n_heads
    assert len(patterns) == expected_heads
    for (layer, head), pattern in patterns.items():
        assert pattern.shape == (1, 8, 8)


def test_qk_analysis(tiny_model):
    """QK analysis should return correct structures."""
    result = analyze_qk_circuit(tiny_model, layer=0, head=0)
    assert result.layer == 0
    assert result.head == 0
    assert result.W_QK.shape == (32, 32)
    assert len(result.eigenvalues) <= 10


def test_ov_analysis(tiny_model):
    """OV analysis should return correct structures."""
    result = analyze_ov_circuit(tiny_model, layer=0, head=0)
    assert result.layer == 0
    assert result.head == 0
    assert result.W_OV.shape == (32, 32)
    assert isinstance(result.copying_score, float)
