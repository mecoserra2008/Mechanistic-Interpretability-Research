"""Tests for trading robustness: losses, VIB, concrete dropout, adversarial, CPC."""

import torch
import torch.nn as nn
import pytest

from mech_interp.trading.robustness import (
    HuberLoss, QuantileLoss, ExpectileLoss, ImplicitQuantileNetwork, CRPSLoss,
    VariationalInformationBottleneck, VIBConfig,
    ConcreteDropout,
    AdversarialTrainer, fgsm_perturbation, pgd_perturbation,
    ContrastivePredictiveCoding, CPCConfig,
)


class TestRobustLosses:
    """Test robust loss functions."""

    def test_huber_loss(self):
        loss = HuberLoss(delta=1.0)
        pred = torch.randn(16, 1)
        target = torch.randn(16, 1)
        val = loss(pred, target)
        assert val.item() >= 0

    def test_quantile_loss(self):
        loss = QuantileLoss(quantiles=(0.1, 0.5, 0.9))
        pred = torch.randn(16, 3)
        target = torch.randn(16)
        val = loss(pred, target)
        assert val.item() >= 0

    def test_expectile_loss(self):
        loss = ExpectileLoss(alpha=0.7)
        pred = torch.randn(16, 1)
        target = torch.randn(16, 1)
        val = loss(pred, target)
        assert val.item() >= 0

    def test_iqn_forward(self):
        iqn = ImplicitQuantileNetwork(feature_dim=8, output_dim=1)
        features = torch.randn(16, 8)
        tau = torch.rand(16)
        out = iqn(features, tau)
        assert out.shape == (16, 1)

    def test_iqn_training_loss(self):
        iqn = ImplicitQuantileNetwork(feature_dim=8)
        features = torch.randn(16, 8)
        targets = torch.randn(16, 1)
        loss = iqn.quantile_regression_loss(features, targets, n_tau=4)
        assert loss.item() >= 0

    def test_crps_loss(self):
        loss = CRPSLoss()
        samples = torch.randn(16, 10)
        target = torch.randn(16)
        val = loss(samples, target)
        assert val.item() >= 0


class TestVIB:
    """Test Variational Information Bottleneck."""

    def test_forward(self):
        vib = VariationalInformationBottleneck(VIBConfig(input_size=8, latent_size=4, output_size=1))
        x = torch.randn(16, 8)
        out, mu, log_sigma = vib(x)
        assert out.shape == (16, 1)
        assert mu.shape == (16, 4)

    def test_kl_nonneg(self):
        vib = VariationalInformationBottleneck(VIBConfig())
        x = torch.randn(8, 8)
        _, mu, log_sigma = vib(x)
        kl = vib.kl_divergence(mu, log_sigma)
        assert kl.item() >= -1e-6

    def test_compute_loss(self):
        vib = VariationalInformationBottleneck(VIBConfig())
        x = torch.randn(8, 8)
        y = torch.randn(8, 1)
        loss = vib.compute_loss(x, y)
        assert loss.item() > 0


class TestConcreteDropout:
    """Test Concrete Dropout."""

    def test_forward(self):
        cd = ConcreteDropout()
        x = torch.randn(8, 16)
        y = cd(x)
        assert y.shape == x.shape

    def test_regularization(self):
        cd = ConcreteDropout()
        layer = nn.Linear(16, 8)
        reg = cd.regularization(layer)
        assert reg.numel() >= 1


class TestAdversarial:
    """Test adversarial training."""

    def test_fgsm(self):
        model = nn.Linear(4, 1)
        x = torch.randn(8, 4)
        y = torch.randn(8, 1)
        x_adv = fgsm_perturbation(
            model, x, y, lambda p, t: ((p - t) ** 2).mean(), epsilon=0.01,
        )
        assert x_adv.shape == x.shape
        diff = (x_adv - x).abs().max().item()
        assert diff <= 0.01 + 1e-5

    def test_pgd(self):
        model = nn.Linear(4, 1)
        x = torch.randn(8, 4)
        y = torch.randn(8, 1)
        x_adv = pgd_perturbation(
            model, x, y, lambda p, t: ((p - t) ** 2).mean(),
            epsilon=0.02, alpha=0.005, n_steps=3,
        )
        assert x_adv.shape == x.shape

    def test_adversarial_trainer_step(self):
        model = nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        trainer = AdversarialTrainer(
            model, lambda p, t: ((p - t) ** 2).mean(), opt, attack="fgsm",
        )
        x = torch.randn(8, 4)
        y = torch.randn(8, 1)
        loss = trainer.train_step(x, y)
        assert isinstance(loss, float)


class TestCPC:
    """Test Contrastive Predictive Coding."""

    def test_forward(self):
        cpc = ContrastivePredictiveCoding(CPCConfig(input_size=4, encoder_dim=8))
        x = torch.randn(4, 12, 4)
        z, c = cpc(x)
        assert z.shape == (4, 12, 8)
        assert c.shape[0] == 4 and c.shape[1] == 12

    def test_compute_loss(self):
        cpc = ContrastivePredictiveCoding(CPCConfig(
            input_size=4, encoder_dim=8, n_predict=3,
        ))
        x = torch.randn(4, 16, 4)
        loss = cpc.compute_loss(x)
        assert loss.item() >= 0
