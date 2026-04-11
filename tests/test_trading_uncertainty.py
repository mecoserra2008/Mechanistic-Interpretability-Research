"""Tests for trading uncertainty: conformal, evidential, ensembles, calibration."""

import torch
import torch.nn as nn
import pytest

from mech_interp.trading.uncertainty import (
    AdaptiveConformalInference, ConformalPrediction, ConformalInterval,
    EvidentialRegression, EvidentialConfig, EvidentialOutput,
    DeepEnsemble, EnsembleReport,
    expected_calibration_error, reliability_diagram, CalibrationReport,
)


class TestConformalPrediction:
    """Test standard split conformal prediction."""

    def test_calibrate_and_predict(self):
        cp = ConformalPrediction(alpha=0.1)
        predictions = torch.randn(100)
        targets = predictions + 0.1 * torch.randn(100)
        cp.calibrate(predictions, targets)
        assert cp.quantile is not None
        assert cp.quantile >= 0

        new_pred = torch.randn(10)
        interval = cp.predict_interval(new_pred)
        assert isinstance(interval, ConformalInterval)
        assert (interval.upper > interval.lower).all()

    def test_coverage(self):
        cp = ConformalPrediction(alpha=0.2)
        preds = torch.randn(200)
        targets = preds + 0.05 * torch.randn(200)
        cp.calibrate(preds, targets)
        coverage = cp.coverage(preds, targets)
        assert 0.5 <= coverage <= 1.0

    def test_predict_without_calibrate_raises(self):
        cp = ConformalPrediction()
        with pytest.raises(RuntimeError):
            cp.predict_interval(torch.randn(5))


class TestAdaptiveConformalInference:
    """Test Adaptive Conformal Inference."""

    def test_online_update(self):
        aci = AdaptiveConformalInference(target_alpha=0.1, gamma=0.05)
        for _ in range(50):
            pred = torch.randn(1).item()
            target = pred + torch.randn(1).item() * 0.1
            aci.observe(pred, target)
        assert len(aci.coverage_log) == 50
        assert 0.01 <= aci.alpha_t <= 0.99

    def test_rolling_coverage(self):
        aci = AdaptiveConformalInference()
        for _ in range(30):
            aci.observe(0.0, 0.01)
        cov = aci.rolling_coverage(window=10)
        assert 0.0 <= cov <= 1.0


class TestEvidentialRegression:
    """Test Deep Evidential Regression."""

    def test_forward_parameters(self):
        model = EvidentialRegression(EvidentialConfig(input_size=4, output_size=1))
        x = torch.randn(8, 4)
        out = model(x)
        assert isinstance(out, EvidentialOutput)
        assert (out.nu > 0).all()
        assert (out.alpha > 1).all()
        assert (out.beta > 0).all()

    def test_uncertainties(self):
        model = EvidentialRegression(EvidentialConfig())
        x = torch.randn(8, 4)
        out = model(x)
        assert (out.aleatoric_variance >= 0).all()
        assert (out.epistemic_variance >= 0).all()

    def test_loss_computation(self):
        model = EvidentialRegression(EvidentialConfig())
        x = torch.randn(8, 4)
        y = torch.randn(8, 1)
        out = model(x)
        loss = model.evidential_loss(out, y)
        assert torch.isfinite(loss).item()


class TestDeepEnsemble:
    """Test deep ensembles."""

    def test_forward(self):
        factory = lambda: nn.Linear(4, 1)
        ens = DeepEnsemble(factory, n_members=3)
        x = torch.randn(8, 4)
        report = ens(x)
        assert isinstance(report, EnsembleReport)
        assert report.mean.shape == (8, 1)
        assert report.variance.shape == (8, 1)
        assert report.individual_predictions.shape == (3, 8, 1)


class TestCalibration:
    """Test calibration diagnostics."""

    def test_ece(self):
        conf = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])
        acc = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0])
        ece = expected_calibration_error(conf, acc, n_bins=5)
        assert 0.0 <= ece <= 1.0

    def test_reliability_diagram(self):
        conf = torch.rand(100)
        acc = (torch.rand(100) < conf).float()
        report = reliability_diagram(conf, acc, n_bins=10)
        assert isinstance(report, CalibrationReport)
        assert len(report.bin_confidences) == 10
        assert len(report.bin_accuracies) == 10
