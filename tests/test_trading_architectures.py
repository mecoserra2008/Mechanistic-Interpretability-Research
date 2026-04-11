"""Tests for trading architectures (KAN, Liquid, Neural SDE/ODE, SSM, MoE, PINN)."""

import torch
import pytest

from mech_interp.trading.architectures import (
    KAN, KANLayer, KANConfig,
    LiquidNeuralNetwork, CfCCell, LiquidConfig,
    NeuralSDE, NeuralODE, SDEConfig,
    SelectiveSSM, SSMConfig,
    RegimeMoE, RegimeMoEConfig,
    NoArbitrageNN, PhysicsInformedConfig,
)


class TestKAN:
    """Test Kolmogorov-Arnold Networks."""

    def test_layer_creation(self):
        layer = KANLayer(in_features=4, out_features=8, grid_size=5)
        assert layer.in_features == 4
        assert layer.out_features == 8

    def test_layer_forward_shape(self):
        layer = KANLayer(in_features=4, out_features=8)
        x = torch.randn(16, 4)
        y = layer(x)
        assert y.shape == (16, 8)

    def test_kan_full_forward(self):
        kan = KAN(KANConfig(layers=(4, 8, 4, 1)))
        x = torch.randn(16, 4)
        y = kan(x)
        assert y.shape == (16, 1)

    def test_kan_training_reduces_loss(self):
        kan = KAN(KANConfig(layers=(4, 8, 1)))
        x = torch.randn(32, 4)
        y = x.sum(dim=-1, keepdim=True)
        opt = torch.optim.Adam(kan.parameters(), lr=1e-2)
        initial = ((kan(x) - y) ** 2).mean().item()
        for _ in range(50):
            opt.zero_grad()
            loss = ((kan(x) - y) ** 2).mean()
            loss.backward()
            opt.step()
        final = ((kan(x) - y) ** 2).mean().item()
        assert final < initial

    def test_regularization_loss(self):
        kan = KAN(KANConfig(layers=(4, 8, 1)))
        reg = kan.regularization_loss()
        assert reg.item() >= 0

    def test_get_edge_function(self):
        layer = KANLayer(in_features=4, out_features=2)
        x_vals, y_vals = layer.get_edge_function(0, 0, n_points=50)
        assert x_vals.shape == (50,)
        assert y_vals.shape == (50,)


class TestLiquidNN:
    """Test Liquid Neural Networks (CfC)."""

    def test_cfc_cell(self):
        cell = CfCCell(input_size=4, hidden_size=8)
        x = torch.randn(2, 4)
        h = torch.zeros(2, 8)
        h_new = cell(x, h)
        assert h_new.shape == (2, 8)

    def test_cfc_with_dt(self):
        cell = CfCCell(input_size=4, hidden_size=8)
        x = torch.randn(2, 4)
        h = torch.zeros(2, 8)
        dt = torch.tensor([[0.5], [0.2]])
        h_new = cell(x, h, dt=dt)
        assert h_new.shape == (2, 8)

    def test_liquid_nn_forward(self):
        lnn = LiquidNeuralNetwork(LiquidConfig(input_size=4, hidden_size=8, output_size=2, num_layers=2))
        x = torch.randn(4, 10, 4)
        out, h = lnn(x)
        assert out.shape == (4, 10, 2)
        assert h.shape == (2, 4, 8)

    def test_liquid_nn_irregular_sampling(self):
        lnn = LiquidNeuralNetwork(LiquidConfig(input_size=4, hidden_size=8, output_size=1))
        x = torch.randn(2, 6, 4)
        dt = torch.rand(2, 6, 1) + 0.1
        out, _ = lnn(x, dt=dt)
        assert out.shape == (2, 6, 1)


class TestNeuralSDEODE:
    """Test Neural SDE and ODE."""

    def test_neural_ode_forward(self):
        ode = NeuralODE(SDEConfig(state_size=2, hidden_size=8, num_steps=2))
        x0 = torch.randn(4, 2)
        t_span = torch.linspace(0, 1, 5)
        traj = ode(x0, t_span)
        assert traj.shape == (5, 4, 2)

    def test_neural_sde_forward(self):
        sde = NeuralSDE(SDEConfig(state_size=2, noise_size=1, num_steps=2))
        x0 = torch.randn(4, 2)
        t_span = torch.linspace(0, 1, 5)
        paths = sde(x0, t_span, n_samples=3)
        assert paths.shape == (3, 5, 4, 2)

    def test_neural_sde_log_likelihood(self):
        sde = NeuralSDE(SDEConfig(state_size=1, noise_size=1, num_steps=1))
        t_span = torch.linspace(0, 1, 5)
        traj = torch.randn(5, 2, 1)
        ll = sde.log_likelihood(traj, t_span)
        assert ll.dim() == 1 or ll.dim() == 0


class TestSSM:
    """Test Selective State Space Model."""

    def test_forward_shape(self):
        ssm = SelectiveSSM(SSMConfig(d_model=8, d_state=4, expand=2))
        x = torch.randn(2, 10, 8)
        y = ssm(x)
        assert y.shape == (2, 10, 8)

    def test_different_kernel_sizes(self):
        ssm = SelectiveSSM(SSMConfig(d_model=8, d_state=4, conv_kernel=3))
        x = torch.randn(1, 6, 8)
        y = ssm(x)
        assert y.shape == (1, 6, 8)


class TestRegimeMoE:
    """Test Mixture of Experts."""

    def test_forward(self):
        moe = RegimeMoE(RegimeMoEConfig(
            input_size=4, hidden_size=8, output_size=1, n_experts=3,
        ))
        x = torch.randn(8, 4)
        out, gates = moe(x)
        assert out.shape == (8, 1)
        assert gates.shape == (8, 3)
        assert torch.allclose(gates.sum(dim=-1), torch.ones(8), atol=1e-4)

    def test_auxiliary_loss(self):
        moe = RegimeMoE(RegimeMoEConfig(n_experts=3))
        x = torch.randn(8, 4)
        _, gates = moe(x)
        aux = moe.compute_auxiliary_loss(gates)
        assert aux.item() >= 0

    def test_analyze_regimes(self):
        moe = RegimeMoE(RegimeMoEConfig(n_experts=4))
        x = torch.randn(20, 4)
        report = moe.analyze_regimes(x)
        assert report.expert_usage.shape == (4,)
        assert report.dominant_expert.shape == (20,)
        assert isinstance(report.gate_entropy, float)


class TestPhysicsInformed:
    """Test physics-informed no-arbitrage NN."""

    def test_forward_nonnegative(self):
        net = NoArbitrageNN(PhysicsInformedConfig(
            input_size=3, hidden_size=16, output_size=1,
        ))
        x = torch.randn(8, 3)
        y = net(x)
        assert (y >= 0).all()

    def test_monotonicity_loss(self):
        net = NoArbitrageNN(PhysicsInformedConfig(input_size=3))
        x = torch.randn(8, 3)
        loss = net.monotonicity_loss(x, dim=0, direction="increasing")
        assert loss.item() >= 0

    def test_convexity_loss(self):
        net = NoArbitrageNN(PhysicsInformedConfig(input_size=3))
        x = torch.randn(8, 3)
        loss = net.convexity_loss(x, dim=0)
        assert loss.item() >= 0

    def test_boundary_loss(self):
        net = NoArbitrageNN(PhysicsInformedConfig(input_size=3, output_size=1))
        bx = torch.randn(4, 3)
        by = torch.ones(4, 1)
        loss = net.boundary_loss(bx, by)
        assert loss.item() >= 0
