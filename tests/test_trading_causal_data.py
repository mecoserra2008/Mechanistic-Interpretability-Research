"""Tests for trading causal and data modules."""

import torch
import torch.nn as nn
import pytest

from mech_interp.trading.causal import (
    InvariantRiskMinimization, IRMConfig, IRMEnvironment,
    NeuralGrangerCausality, GrangerConfig, CausalGraph,
    CausalFeatureSelector,
)
from mech_interp.trading.data import (
    geometric_brownian_motion, ornstein_uhlenbeck, heston_process,
    merton_jump_diffusion, regime_switching_process,
    compute_returns, compute_log_returns, rolling_features,
    create_supervised_dataset,
    generate_regime_environments, RegimeDataset,
)


class TestIRM:
    """Test Invariant Risk Minimization."""

    def test_creation(self):
        irm = InvariantRiskMinimization(IRMConfig(input_size=4, output_size=1))
        assert irm.cfg.lambda_irm > 0

    def test_compute_loss(self):
        irm = InvariantRiskMinimization(IRMConfig(input_size=4, output_size=1))
        envs = [
            IRMEnvironment(name="env1", x=torch.randn(16, 4), y=torch.randn(16, 1)),
            IRMEnvironment(name="env2", x=torch.randn(16, 4), y=torch.randn(16, 1)),
        ]
        loss, erm = irm.compute_loss(envs, step=0)
        assert torch.isfinite(loss).item()
        assert isinstance(erm, float)


class TestNeuralGranger:
    """Test Neural Granger Causality."""

    def test_forward(self):
        model = NeuralGrangerCausality(GrangerConfig(
            n_variables=4, lag=3, hidden_size=8,
        ))
        x = torch.randn(16, 4, 3)
        y = model(x)
        assert y.shape == (16, 4)

    def test_compute_loss(self):
        model = NeuralGrangerCausality(GrangerConfig(n_variables=3, lag=2))
        x_window = torch.randn(16, 3, 2)
        y_next = torch.randn(16, 3)
        loss = model.compute_loss(x_window, y_next)
        assert loss.item() > 0

    def test_discover_graph(self):
        model = NeuralGrangerCausality(GrangerConfig(n_variables=3, lag=2))
        graph = model.discover_graph()
        assert isinstance(graph, CausalGraph)
        assert graph.adjacency.shape == (3, 3)
        assert graph.importance.shape == (3, 3)


class TestCausalFeatureSelector:
    """Test causal feature selection."""

    def test_select(self):
        model = nn.Linear(6, 1)
        selector = CausalFeatureSelector(
            model, lambda p, t: ((p - t) ** 2).mean(),
        )
        x = torch.randn(32, 6)
        y = torch.randn(32, 1)
        report = selector.select(x, y)
        assert len(report.feature_indices) == 6
        assert len(report.ranked_features) == 6

    def test_intervention_stability(self):
        model = nn.Linear(4, 1)
        selector = CausalFeatureSelector(
            model, lambda p, t: ((p - t) ** 2).mean(),
        )
        x_tr = torch.randn(50, 4)
        y_tr = torch.randn(50, 1)
        x_te = torch.randn(50, 4)
        y_te = torch.randn(50, 1)
        stability = selector.intervention_stability(x_tr, y_tr, x_te, y_te)
        assert len(stability) == 4


class TestDataGenerators:
    """Test synthetic data generators."""

    def test_gbm_shape(self):
        paths = geometric_brownian_motion(n_steps=100, n_paths=5, seed=0)
        assert paths.shape == (5, 100)
        assert (paths > 0).all()

    def test_ou_shape(self):
        paths = ornstein_uhlenbeck(n_steps=50, n_paths=3)
        assert paths.shape == (3, 50)

    def test_heston(self):
        prices, vars_ = heston_process(n_steps=50, n_paths=3)
        assert prices.shape == (3, 50)
        assert vars_.shape == (3, 50)
        assert (vars_ >= 0).all()

    def test_merton_jump(self):
        paths = merton_jump_diffusion(n_steps=100, n_paths=5)
        assert paths.shape == (5, 100)
        assert (paths > 0).all()

    def test_regime_switching(self):
        prices, labels = regime_switching_process(n_steps=50, n_paths=3)
        assert prices.shape == (3, 50)
        assert labels.shape == (3, 50)
        assert labels.dtype == torch.long

    def test_compute_returns(self):
        prices = torch.tensor([[100.0, 105.0, 102.0]])
        rets = compute_returns(prices)
        assert rets.shape == (1, 2)

    def test_compute_log_returns(self):
        prices = torch.tensor([[100.0, 105.0, 110.0]])
        log_rets = compute_log_returns(prices)
        assert log_rets.shape == (1, 2)

    def test_rolling_features(self):
        series = torch.randn(50)
        features = rolling_features(series, window=10)
        assert features.shape == (41, 4)  # 50 - 10 + 1

    def test_create_supervised_dataset(self):
        series = torch.randn(100)
        X, y = create_supervised_dataset(series, lookback=10, horizon=1)
        assert X.shape[0] == y.shape[0]
        assert X.shape[1] == 10

    def test_generate_regime_environments(self):
        dataset = generate_regime_environments(
            n_steps=50, n_paths=4, lookback=5, seed=0,
        )
        assert isinstance(dataset, RegimeDataset)
        assert dataset.x.shape[1] == 5
        assert dataset.regime_labels.shape[0] == dataset.x.shape[0]
