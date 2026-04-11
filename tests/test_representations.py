"""Tests for representations: function vectors, task vectors, LRH, concept erasure."""

import torch
import pytest

from mech_interp.representations import (
    FunctionVectorExtractor, FunctionVector,
    TaskVectorExtractor, TaskVector,
    LinearRepresentationTester, LRHReport,
    LEACEEraser, INLPEraser, Rank1Eraser,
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


@pytest.fixture
def contrastive_tokens():
    a = torch.randint(0, 50, (4, 8))
    b = torch.randint(50, 100, (4, 8))
    return a, b


class TestFunctionVectorExtractor:
    """Test function vector extraction."""

    def test_creation(self, tiny_model):
        fve = FunctionVectorExtractor(tiny_model, top_k_heads=3)
        assert fve.top_k_heads == 3

    def test_extract_returns_function_vector(
        self, tiny_model, contrastive_tokens,
    ):
        fve = FunctionVectorExtractor(tiny_model, top_k_heads=3)
        fewshot, corrupted = contrastive_tokens
        metric_fn = lambda logits: logits[:, -1, :10].sum()
        fv = fve.extract(fewshot, corrupted, metric_fn)
        assert isinstance(fv, FunctionVector)
        assert fv.vector.shape == (32,)

    def test_inject_produces_logits(self, tiny_model, contrastive_tokens):
        fve = FunctionVectorExtractor(tiny_model, top_k_heads=2)
        fewshot, corrupted = contrastive_tokens
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        fv = fve.extract(fewshot, corrupted, metric_fn)
        injected = fve.inject(fewshot, fv)
        assert injected.shape == (4, 8, 100)


class TestTaskVectorExtractor:
    """Test task vector extraction."""

    def test_creation(self, tiny_model):
        tve = TaskVectorExtractor(tiny_model)
        assert tve.extraction_layer == 1  # n_layers // 2 = 1

    def test_custom_layer(self, tiny_model):
        tve = TaskVectorExtractor(tiny_model, extraction_layer=0)
        assert tve.extraction_layer == 0

    def test_extract_returns_task_vector(self, tiny_model, contrastive_tokens):
        tve = TaskVectorExtractor(tiny_model, extraction_layer=1)
        fewshot, _ = contrastive_tokens
        tv = tve.extract(fewshot)
        assert isinstance(tv, TaskVector)
        assert tv.vector.shape == (32,)
        assert tv.layer == 1

    def test_inject(self, tiny_model, contrastive_tokens):
        tve = TaskVectorExtractor(tiny_model, extraction_layer=1)
        fewshot, eval_tokens = contrastive_tokens
        tv = tve.extract(fewshot)
        injected = tve.inject(eval_tokens, tv)
        assert injected.shape == (4, 8, 100)

    def test_sweep_extraction_layer(self, tiny_model, contrastive_tokens):
        tve = TaskVectorExtractor(tiny_model, extraction_layer=0)
        fewshot, eval_tokens = contrastive_tokens
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        scores = tve.sweep_extraction_layer(fewshot, eval_tokens, metric_fn)
        assert len(scores) == 2  # n_layers


class TestLinearRepresentationTester:
    """Test LRH testing."""

    def test_creation(self):
        tester = LinearRepresentationTester()
        assert tester.n_trials > 0

    def test_test_returns_report(self):
        tester = LinearRepresentationTester(subspace_random_trials=10)
        direction = torch.randn(16)
        direction = direction / direction.norm()
        pos = torch.randn(20, 16) + 2 * direction
        neg = torch.randn(20, 16) - 2 * direction
        report = tester.test(direction, pos, neg)
        assert isinstance(report, LRHReport)
        assert 0 <= report.subspace_score <= 1.0
        assert 0 <= report.linearity_score <= 1.0

    def test_aligned_direction_passes(self):
        tester = LinearRepresentationTester(subspace_random_trials=30)
        # Create clearly-separated data
        direction = torch.zeros(16)
        direction[0] = 1.0
        pos = torch.randn(50, 16)
        pos[:, 0] += 3.0
        neg = torch.randn(50, 16)
        neg[:, 0] -= 3.0
        report = tester.test(direction, pos, neg)
        assert report.linearity_score > 0.5

    def test_concept_arithmetic(self):
        tester = LinearRepresentationTester()
        a = torch.randn(16)
        b = torch.randn(16)
        c = torch.randn(16)
        d = a - b + c  # exact analogy
        sim = tester.concept_arithmetic(a, b, c, d)
        assert sim > 0.9


class TestLEACEEraser:
    """Test LEACE concept erasure."""

    def test_fit_transform(self):
        eraser = LEACEEraser()
        acts = torch.randn(50, 16)
        labels = torch.randint(0, 2, (50,))
        eraser.fit(acts, labels)
        erased = eraser.transform(acts)
        assert erased.shape == acts.shape

    def test_erasure_reduces_separability(self):
        eraser = LEACEEraser()
        # Data where class 1 has constant offset in dim 0
        acts = torch.randn(100, 16)
        labels = torch.randint(0, 2, (100,))
        acts[labels == 1, 0] += 5.0
        eraser.fit(acts, labels)
        erased = eraser.transform(acts)
        # Class 0/1 should now be less distinguishable in dim 0
        before = (acts[labels == 1, 0].mean() - acts[labels == 0, 0].mean()).abs()
        after = (erased[labels == 1, 0].mean() - erased[labels == 0, 0].mean()).abs()
        assert after < before + 1e-3

    def test_untransformed_before_fit_raises(self):
        eraser = LEACEEraser()
        with pytest.raises(RuntimeError):
            eraser.transform(torch.randn(10, 16))


class TestINLPEraser:
    """Test Iterative Nullspace Projection."""

    def test_fit_transform(self):
        eraser = INLPEraser(max_iterations=3, min_accuracy=0.5)
        acts = torch.randn(50, 16)
        labels = torch.randint(0, 2, (50,))
        eraser.fit(acts, labels)
        erased = eraser.transform(acts)
        assert erased.shape == acts.shape

    def test_empty_projections_passes_through(self):
        eraser = INLPEraser()
        acts = torch.randn(10, 16)
        erased = eraser.transform(acts)
        assert torch.allclose(acts, erased)


class TestRank1Eraser:
    """Test rank-1 concept ablation."""

    def test_fit_transform(self):
        eraser = Rank1Eraser()
        acts = torch.randn(50, 16)
        labels = torch.randint(0, 2, (50,))
        acts[labels == 1] += 3.0
        eraser.fit(acts, labels)
        erased = eraser.transform(acts)
        assert erased.shape == acts.shape

    def test_erasure_zeroes_projection(self):
        eraser = Rank1Eraser()
        acts = torch.randn(50, 16)
        labels = torch.randint(0, 2, (50,))
        acts[labels == 1] += 3.0
        eraser.fit(acts, labels)
        erased = eraser.transform(acts)
        proj = (erased * eraser.direction).sum(dim=-1).abs().max().item()
        assert proj < 1e-4

    def test_untransformed_before_fit_raises(self):
        eraser = Rank1Eraser()
        with pytest.raises(RuntimeError):
            eraser.transform(torch.randn(10, 16))

    def test_imbalanced_classes_raises(self):
        eraser = Rank1Eraser()
        acts = torch.randn(10, 16)
        labels = torch.ones(10)
        with pytest.raises(ValueError):
            eraser.fit(acts, labels)
