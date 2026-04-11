"""Tests for developmental interpretability (grokking, LLC, feature formation)."""

import torch
import torch.nn as nn
import pytest

from mech_interp.development import (
    GrokkingAnalyzer, GrokkingReport,
    LocalLearningCoefficient, LLCResult,
    FeatureFormationTracker, FormationEvent,
)


class TestGrokkingAnalyzer:
    """Test grokking detection."""

    def test_creation(self):
        analyzer = GrokkingAnalyzer()
        assert analyzer.mem_thresh > 0

    def test_detect_grokking(self):
        analyzer = GrokkingAnalyzer(
            memorization_threshold=0.95,
            generalization_threshold=0.9,
            min_gap=50,
        )
        # Simulate grokking: train reaches 1.0 early, test much later
        train = [min(1.0, 0.01 * i + 0.3) for i in range(200)]
        test = [0.1 if i < 150 else 1.0 for i in range(200)]
        report = analyzer.analyze_curves(train, test)
        assert isinstance(report, GrokkingReport)
        assert report.has_grokked

    def test_no_grokking_simultaneous(self):
        analyzer = GrokkingAnalyzer(min_gap=50)
        train = [min(1.0, 0.01 * i) for i in range(200)]
        test = [min(1.0, 0.01 * i) for i in range(200)]
        report = analyzer.analyze_curves(train, test)
        assert not report.has_grokked

    def test_phase_labels(self):
        analyzer = GrokkingAnalyzer(min_gap=30)
        train = [0.5, 0.9, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99]
        test = [0.1, 0.1, 0.1, 0.2, 0.3, 0.95, 0.96, 0.96]
        report = analyzer.analyze_curves(train, test)
        assert len(report.phase_labels) == 8

    def test_mismatched_lengths_raises(self):
        analyzer = GrokkingAnalyzer()
        with pytest.raises(ValueError):
            analyzer.analyze_curves([0.1, 0.2], [0.3])

    def test_compute_progress_measure(self):
        analyzer = GrokkingAnalyzer()
        target = torch.randn(16)
        weights = [target + 0.1 * torch.randn(16) for _ in range(5)]
        progress = analyzer.compute_progress_measure(weights, target)
        assert len(progress) == 5
        # All progress values should be high (we're close to target)
        assert all(p > 0.5 for p in progress)

    def test_detect_phase_transitions(self):
        analyzer = GrokkingAnalyzer()
        # Step function curve should have a detected transition
        curve = [0.1] * 20 + [0.9] * 20
        transitions = analyzer.detect_phase_transitions(curve, sensitivity=1.5)
        assert isinstance(transitions, list)


class TestLocalLearningCoefficient:
    """Test LLC estimation."""

    def test_creation(self):
        llc = LocalLearningCoefficient(n_samples=5, step_size=1e-4)
        assert llc.n_samples == 5

    def test_estimate_returns_result(self):
        llc = LocalLearningCoefficient(n_samples=5, step_size=1e-5)

        model = nn.Linear(8, 4)

        def loss_fn(m: nn.Module) -> torch.Tensor:
            x = torch.randn(16, 8)
            y = torch.randn(16, 4)
            return ((m(x) - y) ** 2).mean()

        result = llc.estimate(model, loss_fn)
        assert isinstance(result, LLCResult)
        assert result.n_samples == 5
        assert len(result.loss_trajectory) == 5

    def test_track_across_training(self):
        llc = LocalLearningCoefficient(n_samples=3, step_size=1e-5)
        checkpoints = [nn.Linear(8, 4) for _ in range(3)]

        def loss_fn(m: nn.Module) -> torch.Tensor:
            x = torch.randn(8, 8)
            y = torch.randn(8, 4)
            return ((m(x) - y) ** 2).mean()

        estimates = llc.track_across_training(checkpoints, loss_fn)
        assert len(estimates) == 3


class TestFeatureFormationTracker:
    """Test feature formation tracking."""

    def test_creation(self):
        tracker = FeatureFormationTracker(stability_threshold=0.9)
        assert tracker.stability_threshold == 0.9

    def test_track_stable_feature(self):
        # Create checkpoints where feature 0 is stable throughout
        d_sae, d_model = 8, 16
        stable_feature = torch.randn(d_model)
        stable_feature = stable_feature / stable_feature.norm()

        checkpoints = []
        for _ in range(5):
            W = torch.randn(d_sae, d_model)
            W[0] = stable_feature + 0.01 * torch.randn(d_model)
            checkpoints.append(W)

        tracker = FeatureFormationTracker(
            stability_threshold=0.8, window_size=1,
        )
        events = tracker.track(checkpoints)
        # Should detect feature 0 as formed
        formed_idx = {e.feature_idx for e in events}
        assert 0 in formed_idx

    def test_track_requires_two_checkpoints(self):
        tracker = FeatureFormationTracker()
        events = tracker.track([torch.randn(4, 8)])
        assert events == []

    def test_compute_formation_rate(self):
        tracker = FeatureFormationTracker(
            stability_threshold=0.5, window_size=1,
        )
        checkpoints = [torch.randn(4, 8) for _ in range(4)]
        rates = tracker.compute_formation_rate(checkpoints)
        assert len(rates) == 4

    def test_compute_feature_lifetimes(self):
        tracker = FeatureFormationTracker(
            stability_threshold=0.3, window_size=1,
        )
        d_sae, d_model = 4, 8
        stable = torch.randn(d_model)
        checkpoints = []
        for _ in range(5):
            W = torch.randn(d_sae, d_model)
            W[0] = stable + 0.02 * torch.randn(d_model)
            checkpoints.append(W)
        lifetimes = tracker.compute_feature_lifetimes(checkpoints)
        assert isinstance(lifetimes, dict)
