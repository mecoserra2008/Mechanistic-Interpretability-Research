"""Tests for feature steering and clamping systems."""

import torch
import pytest

from mech_interp.sae import SAEConfig, StandardSAE
from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.steering.activation_steering import (
    ActivationSteerer,
    SteeringConfig,
    SteeringResult,
)
from mech_interp.steering.feature_clamping import (
    FeatureClamper,
    ClampSpec,
    ClampingResult,
)


@pytest.fixture
def tiny_config():
    return TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=100, n_ctx=16, device="cpu"
    )


@pytest.fixture
def tiny_model(tiny_config):
    return HookedTransformer(tiny_config)


@pytest.fixture
def sae_config():
    return SAEConfig(d_model=32, d_sae=64, l1_coeff=1e-3, device="cpu")


@pytest.fixture
def trained_sae(sae_config):
    return StandardSAE(sae_config)


@pytest.fixture
def sample_tokens():
    return torch.randint(0, 100, (2, 8))


@pytest.fixture
def metric_fn():
    return lambda logits: logits[:, -1, :10].sum()


class TestSteeringConfig:
    """Test steering configuration."""

    def test_creation(self):
        config = SteeringConfig(
            feature_indices=[0, 1, 2],
            coefficients=[1.0, -0.5, 2.0],
            hook_point="blocks.0.hook_resid_post",
        )
        assert len(config.feature_indices) == 3
        assert config.hook_point == "blocks.0.hook_resid_post"

    def test_default_values(self):
        config = SteeringConfig()
        assert config.feature_indices == []
        assert config.coefficients == []
        assert config.normalize is True


class TestActivationSteerer:
    """Test activation steering."""

    def test_creation(self, tiny_model, trained_sae):
        steerer = ActivationSteerer(tiny_model, trained_sae)
        assert steerer.model is tiny_model
        assert steerer.sae is trained_sae

    def test_steer_returns_logits(self, tiny_model, trained_sae, sample_tokens):
        steerer = ActivationSteerer(tiny_model, trained_sae)
        config = SteeringConfig(
            feature_indices=[0, 1],
            coefficients=[1.0, -1.0],
            hook_point="blocks.0.hook_resid_post",
        )
        logits = steerer.steer(sample_tokens, config)
        assert logits.shape == (2, 8, 100)  # batch, seq, vocab

    def test_steer_modifies_output(self, tiny_model, trained_sae, sample_tokens):
        steerer = ActivationSteerer(tiny_model, trained_sae)
        original_logits = tiny_model(sample_tokens)

        config = SteeringConfig(
            feature_indices=[0],
            coefficients=[10.0],  # Large coefficient for measurable effect
            hook_point="blocks.0.hook_resid_post",
        )
        steered_logits = steerer.steer(sample_tokens, config)

        # Should be different from original
        assert not torch.allclose(original_logits, steered_logits, atol=1e-3)

    def test_evaluate_steering(self, tiny_model, trained_sae, sample_tokens, metric_fn):
        steerer = ActivationSteerer(tiny_model, trained_sae, metric_fn)
        config = SteeringConfig(
            feature_indices=[0],
            coefficients=[5.0],
            hook_point="blocks.0.hook_resid_post",
        )
        result = steerer.evaluate_steering(sample_tokens, config)
        assert isinstance(result, SteeringResult)
        assert isinstance(result.original_metric, float)
        assert isinstance(result.steered_metric, float)
        assert isinstance(result.kl_divergence, float)
        assert result.kl_divergence >= 0
        assert isinstance(result.side_effects, dict)
        assert result.steering_vector_norm > 0

    def test_layer_resolution(self, tiny_model, trained_sae, sample_tokens):
        steerer = ActivationSteerer(tiny_model, trained_sae)
        config = SteeringConfig(
            feature_indices=[0],
            coefficients=[1.0],
            layer=1,  # Use layer instead of hook_point
        )
        logits = steerer.steer(sample_tokens, config)
        assert logits.shape[0] == 2

    def test_zero_coefficient_no_change(self, tiny_model, trained_sae, sample_tokens):
        steerer = ActivationSteerer(tiny_model, trained_sae)
        original_logits = tiny_model(sample_tokens)

        config = SteeringConfig(
            feature_indices=[0],
            coefficients=[0.0],
            hook_point="blocks.0.hook_resid_post",
        )
        steered_logits = steerer.steer(sample_tokens, config)
        assert torch.allclose(original_logits, steered_logits, atol=1e-5)

    def test_compositionality(self, tiny_model, trained_sae, sample_tokens, metric_fn):
        steerer = ActivationSteerer(tiny_model, trained_sae, metric_fn)
        configs = [
            SteeringConfig(
                feature_indices=[0],
                coefficients=[2.0],
                hook_point="blocks.0.hook_resid_post",
            ),
            SteeringConfig(
                feature_indices=[1],
                coefficients=[2.0],
                hook_point="blocks.0.hook_resid_post",
            ),
        ]
        result = steerer.test_compositionality(sample_tokens, configs)
        assert "individual_effects" in result
        assert "combined_effect" in result
        assert "linearity_score" in result

    def test_find_optimal_coefficient(self, tiny_model, trained_sae, sample_tokens, metric_fn):
        steerer = ActivationSteerer(tiny_model, trained_sae, metric_fn)
        coeff = steerer.find_optimal_coefficient(
            sample_tokens,
            feature_idx=0,
            hook_point="blocks.0.hook_resid_post",
            target_metric=0.0,
            n_steps=5,
        )
        assert isinstance(coeff, float)


class TestClampSpec:
    """Test ClampSpec dataclass."""

    def test_creation(self):
        spec = ClampSpec(feature_idx=5, value=1.0, mode="set")
        assert spec.feature_idx == 5
        assert spec.value == 1.0
        assert spec.mode == "set"

    def test_default_mode(self):
        spec = ClampSpec(feature_idx=0)
        assert spec.mode == "set"
        assert spec.value is None


class TestFeatureClamper:
    """Test feature clamping."""

    def test_creation(self, tiny_model, trained_sae):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
        )
        assert clamper.model is tiny_model

    def test_clamp_returns_logits(self, tiny_model, trained_sae, sample_tokens):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
        )
        specs = [ClampSpec(feature_idx=0, value=0.0, mode="set")]
        logits = clamper.clamp(sample_tokens, specs)
        assert logits.shape == (2, 8, 100)

    def test_clamp_modifies_output(self, tiny_model, trained_sae, sample_tokens):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
        )
        original_logits = tiny_model(sample_tokens)
        specs = [ClampSpec(feature_idx=0, value=10.0, mode="set")]
        clamped_logits = clamper.clamp(sample_tokens, specs)
        # Should differ from original
        assert not torch.allclose(original_logits, clamped_logits, atol=1e-3)

    def test_evaluate_clamping(self, tiny_model, trained_sae, sample_tokens, metric_fn):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
            metric_fn=metric_fn,
        )
        specs = [ClampSpec(feature_idx=0, value=0.0)]
        result = clamper.evaluate_clamping(sample_tokens, specs)
        assert isinstance(result, ClampingResult)
        assert isinstance(result.kl_divergence, float)

    def test_scale_mode(self, tiny_model, trained_sae, sample_tokens):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
        )
        specs = [ClampSpec(feature_idx=0, value=2.0, mode="scale")]
        logits = clamper.clamp(sample_tokens, specs)
        assert logits.shape == (2, 8, 100)

    def test_scan_features(self, tiny_model, trained_sae, sample_tokens, metric_fn):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
            metric_fn=metric_fn,
        )
        impacts = clamper.scan_features(sample_tokens, [0, 1, 2])
        assert len(impacts) == 3
        for idx, impact in impacts.items():
            assert isinstance(impact, float)
            assert impact >= 0.0

    def test_min_max_modes(self, tiny_model, trained_sae, sample_tokens):
        clamper = FeatureClamper(
            tiny_model, trained_sae,
            hook_point="blocks.0.hook_resid_post",
        )
        specs = [
            ClampSpec(feature_idx=0, value=0.5, mode="min"),
            ClampSpec(feature_idx=1, value=2.0, mode="max"),
        ]
        logits = clamper.clamp(sample_tokens, specs)
        assert logits.shape == (2, 8, 100)
