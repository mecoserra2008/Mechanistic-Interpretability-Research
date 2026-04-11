"""Tests for attention head taxonomy."""

import torch
import pytest

from mech_interp.attention import (
    HeadTaxonomy, HeadClassification, TaxonomyReport,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2,
        d_vocab=100, n_ctx=16, device="cpu",
    )
    return HookedTransformer(cfg)


class TestHeadTaxonomy:
    """Test automatic head classification."""

    def test_creation(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        assert tax.model is tiny_model

    def test_classify_all(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        report = tax.classify_all(n_samples=2, seq_len=8)
        assert isinstance(report, TaxonomyReport)
        assert len(report.classifications) > 0
        for c in report.classifications:
            assert isinstance(c, HeadClassification)
            assert c.category in HeadTaxonomy.CATEGORIES

    def test_category_counts_sum(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        report = tax.classify_all(n_samples=2, seq_len=8)
        total = sum(report.category_counts.values())
        assert total == len(report.classifications)

    def test_every_head_classified(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        report = tax.classify_all(n_samples=2, seq_len=8)
        n_heads = tiny_model.cfg.n_layers * tiny_model.cfg.n_heads
        assert len(report.classifications) == n_heads

    def test_all_scores_present(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        report = tax.classify_all(n_samples=2, seq_len=8)
        for c in report.classifications:
            for cat in HeadTaxonomy.CATEGORIES[:-1]:  # exclude "uncategorized"
                assert cat in c.scores

    def test_detect_attention_sinks(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        sinks = tax.detect_attention_sinks()
        assert isinstance(sinks, list)
        for layer, head in sinks:
            assert 0 <= layer < tiny_model.cfg.n_layers
            assert 0 <= head < tiny_model.cfg.n_heads

    def test_detect_successor_heads(self, tiny_model):
        tax = HeadTaxonomy(tiny_model)
        tokens = torch.randint(0, 100, (2, 8))
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        successors = tax.detect_successor_heads(tokens, metric_fn)
        assert isinstance(successors, list)
