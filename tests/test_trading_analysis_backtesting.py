"""Tests for trading analysis and backtesting."""

import torch
import torch.nn as nn
import pytest

from mech_interp.trading.analysis import (
    AlphaDecayDetector, RegimeDetector,
    SoftDecisionTree, PolicyDistiller,
    FeatureDriftMonitor, OverfittingDetector,
)
from mech_interp.trading.backtesting import (
    sharpe_ratio, sortino_ratio, calmar_ratio, max_drawdown, cagr,
    trading_metrics,
    WalkForwardBacktester,
    PurgedKFoldCV, purged_splits,
    deflated_sharpe_ratio, probabilistic_sharpe_ratio,
    stationary_bootstrap, block_bootstrap_ci,
)


class TestAlphaDecayDetector:
    """Test alpha decay detection."""

    def test_monitor(self):
        model = nn.Linear(4, 1)
        attribution = lambda m, x: m.weight.abs().squeeze(0)
        detector = AlphaDecayDetector(model, attribution)
        detector.set_baseline(torch.randn(8, 4))
        report = detector.monitor(torch.randn(8, 4))
        assert isinstance(report.kl_divergence, float)

    def test_track_requires_baseline(self):
        model = nn.Linear(4, 1)
        detector = AlphaDecayDetector(
            model, lambda m, x: m.weight.abs().squeeze(0),
        )
        windows = [torch.randn(8, 4) for _ in range(3)]
        reports = detector.track(windows)
        assert len(reports) == 2


class TestRegimeDetector:
    """Test regime detection."""

    def test_fit_and_evaluate(self):
        model = nn.Linear(4, 8)
        detector = RegimeDetector(
            model,
            lambda m, x: m(x),
            n_regimes=3,
        )
        x = torch.randn(30, 4)
        labels = torch.randint(0, 3, (30,))
        detector.fit(x, labels, epochs=20)
        report = detector.evaluate(x, labels)
        assert 0.0 <= report.accuracy <= 1.0


class TestSoftDecisionTree:
    """Test soft decision tree."""

    def test_forward(self):
        tree = SoftDecisionTree(input_size=4, depth=3, output_size=1)
        x = torch.randn(16, 4)
        y = tree(x)
        assert y.shape == (16, 1)

    def test_hard_predict(self):
        tree = SoftDecisionTree(input_size=4, depth=2, output_size=1)
        x = torch.randn(16, 4)
        y = tree.hard_predict(x)
        assert y.shape == (16, 1)

    def test_distillation(self):
        teacher = nn.Linear(4, 1)
        student = SoftDecisionTree(input_size=4, depth=3)
        distiller = PolicyDistiller(teacher, student, lr=1e-2)
        x = torch.randn(32, 4)
        losses = distiller.distill(x, n_epochs=20)
        assert losses[-1] < losses[0] + 1e-3


class TestFeatureDrift:
    """Test feature drift monitor."""

    def test_fit_and_check(self):
        monitor = FeatureDriftMonitor(n_bins=10)
        x_ref = torch.randn(100, 4)
        monitor.fit(x_ref)
        report = monitor.check(torch.randn(100, 4) + 1.0)
        assert report.kl_divergence.shape == (4,)
        assert isinstance(report.max_drift, float)


class TestOverfittingDetector:
    """Test overfitting detector."""

    def test_diagnose(self):
        model = nn.Linear(4, 1)
        detector = OverfittingDetector(
            model, lambda p, t: ((p - t) ** 2).mean(),
        )
        x_tr = torch.randn(50, 4)
        y_tr = torch.randn(50, 1)
        x_te = torch.randn(50, 4)
        y_te = torch.randn(50, 1)
        report = detector.diagnose(x_tr, y_tr, x_te, y_te)
        assert report.warning_level in ("low", "medium", "high")

    def test_pbo(self):
        detector = OverfittingDetector(
            nn.Linear(1, 1), lambda p, t: ((p - t) ** 2).mean(),
        )
        strategy_returns = torch.randn(10, 20) * 0.01
        pbo = detector.probability_backtest_overfitting(strategy_returns, n_splits=5)
        assert 0.0 <= pbo <= 1.0


class TestTradingMetrics:
    """Test trading metrics."""

    def test_sharpe(self):
        returns = torch.randn(252) * 0.01 + 0.001
        sr = sharpe_ratio(returns)
        assert isinstance(sr, float)

    def test_max_drawdown(self):
        returns = torch.tensor([0.01, -0.02, 0.005, -0.03, 0.02])
        mdd = max_drawdown(returns)
        assert mdd >= 0

    def test_trading_metrics(self):
        returns = torch.randn(200) * 0.01
        metrics = trading_metrics(returns)
        assert metrics.n_periods == 200
        assert isinstance(metrics.sharpe, float)
        assert isinstance(metrics.max_drawdown, float)


class TestWalkForwardBacktester:
    """Test walk-forward backtester."""

    def test_run(self):
        def train_fn(x, y):
            m = nn.Linear(x.size(-1), 1)
            opt = torch.optim.SGD(m.parameters(), lr=1e-2)
            for _ in range(20):
                opt.zero_grad()
                ((m(x) - y) ** 2).mean().backward()
                opt.step()
            return m

        def predict_fn(m, x):
            return m(x).detach().squeeze()

        backtester = WalkForwardBacktester(
            train_fn, predict_fn, mode="expanding",
            n_folds=3, initial_train_size=50, test_size=20,
        )
        x = torch.randn(200, 4)
        y = torch.randn(200)
        returns = torch.randn(200) * 0.01
        result = backtester.run(x, y, returns)
        assert result.n_folds == 3


class TestPurgedCV:
    """Test purged k-fold CV."""

    def test_purged_splits(self):
        splits = purged_splits(n_samples=100, n_splits=5, label_period=2, embargo_period=2)
        assert len(splits) == 5
        for train, test in splits:
            assert len(train) + len(test) <= 100

    def test_cv_iterator(self):
        cv = PurgedKFoldCV(n_splits=3, label_period=1, embargo_period=1)
        x = torch.randn(60, 4)
        y = torch.randn(60, 1)
        splits = list(cv.split_tensor(x, y))
        assert len(splits) == 3


class TestDeflatedSharpe:
    """Test deflated Sharpe ratio."""

    def test_psr(self):
        returns = torch.randn(252) * 0.01 + 0.0005
        psr = probabilistic_sharpe_ratio(returns)
        assert 0.0 <= psr <= 1.0

    def test_dsr(self):
        returns = torch.randn(252) * 0.01 + 0.001
        report = deflated_sharpe_ratio(returns, n_trials=10)
        assert 0.0 <= report.deflated_sharpe <= 1.0
        assert report.n_trials == 10


class TestBootstrap:
    """Test stationary bootstrap."""

    def test_stationary_bootstrap(self):
        data = torch.randn(100)
        samples = stationary_bootstrap(data, block_size=5.0, n_samples=10)
        assert samples.shape == (10, 100)

    def test_block_bootstrap_ci(self):
        data = torch.randn(100)
        lo, point, hi = block_bootstrap_ci(
            data, lambda x: x.mean().item(),
            block_size=5.0, n_bootstrap=50,
        )
        assert lo <= point <= hi or abs(hi - lo) < 1e-3
