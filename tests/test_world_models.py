"""Tests for world models: Dreamer, MAML, structural priors, causal WM."""

import torch
import torch.nn as nn
import pytest

from mech_interp.world_models import (
    LatentWorldModel, DreamerConfig, RecurrentStateSpaceModel,
    MAML, Reptile, MetaLearningConfig,
    StructuredPriorNetwork, MonotonicNN, SymmetryConstraint,
    CausalWorldModel, StructuralCausalModel, InterventionReport,
)


class TestDreamerStyle:
    """Test Dreamer-style world model."""

    def test_rssm_forward(self):
        cfg = DreamerConfig(obs_size=4, deter_size=8, stoch_size=4, hidden_size=8)
        rssm = RecurrentStateSpaceModel(cfg)
        obs = torch.randn(2, 10, 4)
        h, z, prior, post, recon = rssm.observe(obs)
        assert h.shape == (2, 10, 8)
        assert z.shape == (2, 10, 4)
        assert recon.shape == (2, 10, 4)

    def test_imagination(self):
        cfg = DreamerConfig(obs_size=4, deter_size=8, stoch_size=4)
        rssm = RecurrentStateSpaceModel(cfg)
        h0 = torch.randn(2, 8)
        z0 = torch.randn(2, 4)
        h_im, z_im, obs_im = rssm.imagine(h0, z0, horizon=5)
        assert h_im.shape == (2, 5, 8)
        assert obs_im.shape == (2, 5, 4)

    def test_compute_loss(self):
        cfg = DreamerConfig(obs_size=4, deter_size=8, stoch_size=4)
        rssm = RecurrentStateSpaceModel(cfg)
        obs = torch.randn(2, 8, 4)
        loss = rssm.compute_loss(obs)
        assert torch.isfinite(loss).item()

    def test_latent_world_model(self):
        lwm = LatentWorldModel(DreamerConfig(obs_size=4, deter_size=8, stoch_size=4))
        obs = torch.randn(2, 8, 4)
        loss = lwm(obs)
        assert torch.isfinite(loss).item()
        future = lwm.imagine_future(obs, horizon=5)
        assert future.shape == (2, 5, 4)


class TestMetaLearning:
    """Test MAML and Reptile."""

    def test_reptile_meta_step(self):
        model = nn.Linear(4, 1)
        cfg = MetaLearningConfig(inner_lr=1e-2, n_inner_steps=3)
        reptile = Reptile(model, cfg, lambda p, t: ((p - t) ** 2).mean())
        tasks = [
            (torch.randn(16, 4), torch.randn(16, 1)),
            (torch.randn(16, 4), torch.randn(16, 1)),
        ]
        loss = reptile.meta_step(tasks)
        assert isinstance(loss, float)

    def test_maml_meta_step(self):
        model = nn.Linear(4, 1)
        cfg = MetaLearningConfig(inner_lr=1e-2, n_inner_steps=2)
        maml = MAML(model, cfg, lambda p, t: ((p - t) ** 2).mean())
        tasks = [
            (torch.randn(8, 4), torch.randn(8, 1), torch.randn(8, 4), torch.randn(8, 1)),
            (torch.randn(8, 4), torch.randn(8, 1), torch.randn(8, 4), torch.randn(8, 1)),
        ]
        loss = maml.meta_step(tasks)
        assert isinstance(loss, float)


class TestStructuralPriors:
    """Test structural prior networks."""

    def test_monotonic_nn(self):
        net = MonotonicNN(
            input_size=3, hidden_sizes=(8,), output_size=1,
            monotone_dims=[0],
        )
        x = torch.randn(16, 3)
        y = net(x)
        assert y.shape == (16, 1)

    def test_monotonicity_property(self):
        net = MonotonicNN(
            input_size=2, hidden_sizes=(8,), output_size=1,
            monotone_dims=[0],
        )
        # Train briefly on a monotonic function
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        for _ in range(50):
            x = torch.rand(64, 2)
            y_true = x[:, 0:1]  # monotone in dim 0
            opt.zero_grad()
            loss = ((net(x) - y_true) ** 2).mean()
            loss.backward()
            opt.step()

        # Test: increasing x[0] should not decrease output
        x_low = torch.tensor([[0.1, 0.5]])
        x_high = torch.tensor([[0.9, 0.5]])
        y_low = net(x_low).item()
        y_high = net(x_high).item()
        assert y_high >= y_low - 1e-3

    def test_symmetry_constraint(self):
        base = nn.Linear(4, 1)
        transforms = [
            lambda x: x,
            lambda x: -x,
        ]
        sym = SymmetryConstraint(base, transforms)
        x = torch.randn(8, 4)
        y = sym(x)
        assert y.shape == (8, 1)

    def test_structured_prior_network(self):
        net = StructuredPriorNetwork(
            input_size=3, hidden_size=8, output_size=1,
            monotone_dims=[0], output_positive=True,
        )
        x = torch.randn(16, 3)
        y = net(x)
        assert y.shape == (16, 1)
        assert (y >= 0).all()


class TestCausalWorldModel:
    """Test structural causal world model."""

    def test_scm_sample(self):
        scm = StructuralCausalModel(
            variable_names=["x", "y", "z"],
            parents={"x": [], "y": ["x"], "z": ["x", "y"]},
            noise_size=2,
            hidden_size=8,
        )
        samples = scm.sample(batch_size=16)
        assert "x" in samples
        assert samples["x"].shape == (16, 1)
        assert samples["y"].shape == (16, 1)
        assert samples["z"].shape == (16, 1)

    def test_scm_intervention(self):
        scm = StructuralCausalModel(
            variable_names=["x", "y"],
            parents={"x": [], "y": ["x"]},
        )
        intervention = {"x": torch.ones(10, 1)}
        report = scm.intervene(intervention, batch_size=10)
        assert isinstance(report, InterventionReport)
        assert "y" in report.treatment_effect

    def test_causal_world_model(self):
        scm = StructuralCausalModel(
            variable_names=["x", "y"],
            parents={"x": [], "y": ["x"]},
        )
        cwm = CausalWorldModel(scm, observable="y")
        y = cwm(batch_size=8)
        assert y.shape == (8, 1)
