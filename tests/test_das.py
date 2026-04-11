"""Tests for Distributed Alignment Search."""

import torch
import pytest

from mech_interp.das import (
    DASTrainer, DASConfig, DASResult,
    BoundlessDAS, BoundlessDASResult,
    CausalAbstractionVerifier, AbstractionReport,
)
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=16, n_layers=2, n_heads=2,
        d_vocab=50, n_ctx=8, device="cpu",
    )
    return HookedTransformer(cfg)


@pytest.fixture
def token_pair():
    source = torch.randint(0, 50, (2, 6))
    target = torch.randint(0, 50, (2, 6))
    return source, target


class TestDASTrainer:
    """Test DAS training."""

    def test_creation(self, tiny_model):
        cfg = DASConfig(
            d_model=16, subspace_dim=2,
            hook_point="blocks.0.hook_resid_post", n_steps=5,
        )
        trainer = DASTrainer(tiny_model, cfg)
        assert trainer.rotation.shape == (16, 16)

    def test_train_returns_result(self, tiny_model, token_pair):
        cfg = DASConfig(
            d_model=16, subspace_dim=2,
            hook_point="blocks.0.hook_resid_post", n_steps=3,
        )
        trainer = DASTrainer(tiny_model, cfg)
        source, target = token_pair
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        result = trainer.train(source, target, metric_fn, expected_metric=0.0)
        assert isinstance(result, DASResult)
        assert result.rotation.shape == (16, 16)
        assert len(result.loss_history) == 3

    def test_orthogonalize(self, tiny_model):
        cfg = DASConfig(
            d_model=16, subspace_dim=2,
            hook_point="blocks.0.hook_resid_post", n_steps=1,
        )
        trainer = DASTrainer(tiny_model, cfg)
        trainer._orthogonalize()
        R = trainer.rotation.data
        identity = R @ R.T
        assert torch.allclose(
            identity, torch.eye(16), atol=1e-5,
        )


class TestBoundlessDAS:
    """Test Boundless DAS."""

    def test_creation(self, tiny_model):
        bdas = BoundlessDAS(
            tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        assert bdas.mask_logits.shape == (16,)

    def test_soft_mask_in_range(self, tiny_model):
        bdas = BoundlessDAS(
            tiny_model, hook_point="blocks.0.hook_resid_post",
        )
        mask = bdas._soft_mask()
        assert (mask >= 0).all() and (mask <= 1).all()

    def test_train_returns_result(self, tiny_model, token_pair):
        bdas = BoundlessDAS(
            tiny_model, hook_point="blocks.0.hook_resid_post", lr=1e-1,
        )
        source, target = token_pair
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        result = bdas.train(
            source_batches=[source, source],
            target_batches=[target, target],
            metric_fn=metric_fn,
            expected_metrics=[0.0, 0.0],
            n_steps=3,
        )
        assert isinstance(result, BoundlessDASResult)
        assert result.mask.shape == (16,)
        assert 0 <= result.active_dims <= 16


class TestCausalAbstractionVerifier:
    """Test causal abstraction verification."""

    def test_creation(self, tiny_model):
        mask = torch.zeros(16)
        mask[:4] = 1.0
        verifier = CausalAbstractionVerifier(
            tiny_model, "blocks.0.hook_resid_post", mask,
        )
        assert verifier.hook_point == "blocks.0.hook_resid_post"

    def test_verify(self, tiny_model, token_pair):
        mask = torch.zeros(16)
        mask[:4] = 1.0
        verifier = CausalAbstractionVerifier(
            tiny_model, "blocks.0.hook_resid_post", mask,
        )
        source, target = token_pair
        metric_fn = lambda logits: logits[:, -1, :5].sum()
        report = verifier.verify(
            input_pairs=[(source, target), (source, target)],
            expected_metrics=[0.0, 0.0],
            metric_fn=metric_fn,
            tolerance=100.0,  # generous so at least some pass
        )
        assert isinstance(report, AbstractionReport)
        assert report.n_tests == 2
        assert 0 <= report.consistency_rate <= 1.0
