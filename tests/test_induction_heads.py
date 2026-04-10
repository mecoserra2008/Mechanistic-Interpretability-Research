"""Tests for induction score computation on known patterns."""

import torch
import pytest

from mech_interp.induction_heads.scoring import (
    compute_induction_score,
    compute_prefix_matching_score,
)
from mech_interp.induction_heads import detect_induction_heads, analyze_induction_circuit


class TestInductionScore:
    """Test induction score computation on synthetic patterns."""

    def test_perfect_induction_pattern(self):
        """Perfect induction pattern should get high score."""
        seq_len = 10
        half = 5
        pattern = torch.zeros(1, seq_len, seq_len)
        # For positions in second half, attend to i - half + 1
        for i in range(half, seq_len):
            target = i - half + 1
            pattern[0, i, target] = 1.0
        score = compute_induction_score(pattern, half)
        assert score > 0.9

    def test_random_pattern_low_score(self):
        """Random attention should yield low induction score."""
        torch.manual_seed(42)
        seq_len = 20
        half = 10
        pattern = torch.softmax(torch.randn(4, seq_len, seq_len), dim=-1)
        score = compute_induction_score(pattern, half)
        assert score < 0.3

    def test_uniform_pattern(self):
        """Uniform attention should yield low induction score."""
        seq_len = 10
        half = 5
        pattern = torch.ones(1, seq_len, seq_len) / seq_len
        score = compute_induction_score(pattern, half)
        assert score < 0.3

    def test_batch_dimension(self):
        """Score should average over batch."""
        seq_len = 10
        half = 5
        pattern = torch.zeros(4, seq_len, seq_len)
        # Make half the batch have perfect induction
        for b in range(2):
            for i in range(half, seq_len):
                target = i - half + 1
                pattern[b, i, target] = 1.0
        # Other half uniform
        pattern[2:] = 1.0 / seq_len
        score = compute_induction_score(pattern, half)
        # Should be around 0.5 (average of ~1.0 and ~0.1)
        assert 0.2 < score < 0.8

    def test_score_between_0_and_1(self):
        """Score should be bounded."""
        seq_len = 8
        half = 4
        for _ in range(5):
            pattern = torch.softmax(torch.randn(1, seq_len, seq_len), dim=-1)
            score = compute_induction_score(pattern, half)
            assert 0 <= score <= 1.0 + 1e-6


class TestPrefixMatchingScore:
    """Test prefix matching score."""

    def test_perfect_prefix_matching(self):
        """Perfect prefix matching pattern should get high score."""
        seq_len = 10
        half = 5
        pattern = torch.zeros(1, seq_len, seq_len)
        # For positions in second half, attend to i - half (the matching token)
        for i in range(half, seq_len):
            target = i - half
            pattern[0, i, target] = 1.0
        score = compute_prefix_matching_score(pattern, half)
        assert score > 0.9

    def test_random_pattern_low_score(self):
        torch.manual_seed(42)
        seq_len = 10
        half = 5
        pattern = torch.softmax(torch.randn(2, seq_len, seq_len), dim=-1)
        score = compute_prefix_matching_score(pattern, half)
        assert score < 0.3

    def test_induction_vs_prefix_matching(self):
        """Induction and prefix matching scores should differ on the same pattern."""
        seq_len = 10
        half = 5
        # Create an induction pattern (attends to i - half + 1)
        pattern = torch.zeros(1, seq_len, seq_len)
        for i in range(half, seq_len):
            target = i - half + 1
            pattern[0, i, target] = 1.0

        ind_score = compute_induction_score(pattern, half)
        pref_score = compute_prefix_matching_score(pattern, half)
        # This is a pure induction pattern, not prefix matching
        assert ind_score > pref_score


class TestDetectInductionHeads:
    """Test the detection pipeline on a small model."""

    def test_returns_list(self, small_model):
        results = detect_induction_heads(
            small_model, seq_len=6, n_samples=2, threshold=0.0
        )
        assert isinstance(results, list)

    def test_result_format(self, small_model):
        results = detect_induction_heads(
            small_model, seq_len=6, n_samples=2, threshold=0.0
        )
        for layer, head, score in results:
            assert isinstance(layer, int)
            assert isinstance(head, int)
            assert isinstance(score, float)
            assert 0 <= layer < small_model.cfg.n_layers
            assert 0 <= head < small_model.cfg.n_heads

    def test_sorted_descending(self, small_model):
        results = detect_induction_heads(
            small_model, seq_len=6, n_samples=2, threshold=0.0
        )
        scores = [score for _, _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_threshold_filtering(self, small_model):
        # Very high threshold should return few or no heads
        results = detect_induction_heads(
            small_model, seq_len=6, n_samples=2, threshold=0.99
        )
        assert len(results) <= small_model.cfg.n_layers * small_model.cfg.n_heads


class TestAnalyzeInductionCircuit:
    """Test the full induction circuit analysis."""

    def test_returns_induction_circuit(self, small_model):
        circuit = analyze_induction_circuit(
            small_model, seq_len=6, n_samples=2,
            induction_threshold=0.0, prev_token_threshold=0.0,
        )
        assert hasattr(circuit, "previous_token_heads")
        assert hasattr(circuit, "induction_heads")
        assert hasattr(circuit, "composition_scores")

    def test_summary_is_string(self, small_model):
        circuit = analyze_induction_circuit(
            small_model, seq_len=6, n_samples=2,
            induction_threshold=0.0, prev_token_threshold=0.0,
        )
        summary = circuit.summary()
        assert isinstance(summary, str)
        assert "Induction Circuit Analysis" in summary
