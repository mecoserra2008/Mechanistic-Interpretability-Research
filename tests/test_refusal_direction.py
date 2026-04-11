"""Tests for refusal direction extraction and directional ablation."""

import torch
import pytest

from mech_interp.models import HookedTransformer
from mech_interp.models.config import TransformerConfig
from mech_interp.steering.refusal_direction import (
    RefusalDirectionFinder,
    DirectionalAblator,
    DirectionCandidate,
    AblationReport,
)


@pytest.fixture
def tiny_model():
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=100, n_ctx=16, device="cpu"
    )
    return HookedTransformer(cfg)


@pytest.fixture
def contrastive_tokens():
    behavior = torch.randint(0, 50, (4, 8))
    control = torch.randint(50, 100, (4, 8))
    return behavior, control


@pytest.fixture
def behavior_score_fn():
    return lambda logits: logits[:, -1, :10].sum()


class TestDirectionCandidate:
    """Test direction candidate dataclass."""

    def test_creation(self):
        direction = torch.randn(32)
        direction = direction / direction.norm()
        cand = DirectionCandidate(
            hook_point="blocks.0.hook_resid_post",
            layer=0,
            direction=direction,
            behavior_suppression=0.8,
            control_damage=0.1,
            score=0.7,
        )
        assert cand.layer == 0
        assert cand.score == 0.7


class TestRefusalDirectionFinder:
    """Test refusal direction finder."""

    def test_creation(self, tiny_model):
        finder = RefusalDirectionFinder(tiny_model)
        assert finder.model is tiny_model

    def test_find_direction_returns_candidates(
        self, tiny_model, contrastive_tokens, behavior_score_fn,
    ):
        finder = RefusalDirectionFinder(tiny_model)
        behavior, control = contrastive_tokens
        candidates = finder.find_direction(behavior, control, behavior_score_fn)
        assert len(candidates) > 0
        for cand in candidates:
            assert isinstance(cand, DirectionCandidate)
            assert cand.direction.shape == (32,)
            # Direction should be unit norm
            assert torch.allclose(
                cand.direction.norm(), torch.tensor(1.0), atol=1e-4
            )

    def test_candidates_sorted_by_score(
        self, tiny_model, contrastive_tokens, behavior_score_fn,
    ):
        finder = RefusalDirectionFinder(tiny_model)
        behavior, control = contrastive_tokens
        candidates = finder.find_direction(behavior, control, behavior_score_fn)
        scores = [c.score for c in candidates]
        assert scores == sorted(scores, reverse=True)

    def test_specific_hook_points(
        self, tiny_model, contrastive_tokens, behavior_score_fn,
    ):
        finder = RefusalDirectionFinder(tiny_model)
        behavior, control = contrastive_tokens
        candidates = finder.find_direction(
            behavior, control, behavior_score_fn,
            hook_points=["blocks.0.hook_resid_post"],
        )
        assert len(candidates) == 1
        assert candidates[0].hook_point == "blocks.0.hook_resid_post"

    def test_extract_layer_index(self, tiny_model):
        finder = RefusalDirectionFinder(tiny_model)
        assert finder._extract_layer_index("blocks.5.hook_resid_post") == 5
        assert finder._extract_layer_index("something_else") == -1


class TestDirectionalAblator:
    """Test directional ablation via weight projection."""

    def test_creation(self, tiny_model):
        ablator = DirectionalAblator(tiny_model)
        assert ablator.model is tiny_model

    def test_ablate_modifies_weights(self, tiny_model):
        ablator = DirectionalAblator(tiny_model)
        direction = torch.randn(32)
        direction = direction / direction.norm()

        # Find an attention/mlp output projection to check
        original_weight = None
        for name, module in tiny_model.named_modules():
            if hasattr(module, "W_O"):
                original_weight = module.W_O.data.clone()
                break

        report = ablator.ablate(direction)
        assert isinstance(report, AblationReport)
        assert report.n_weights_modified > 0

        # Verify weights actually changed
        if original_weight is not None:
            for name, module in tiny_model.named_modules():
                if hasattr(module, "W_O"):
                    assert not torch.allclose(module.W_O.data, original_weight)
                    break

    def test_ablate_restores(self, tiny_model):
        ablator = DirectionalAblator(tiny_model)
        direction = torch.randn(32)
        direction = direction / direction.norm()

        # Save original weight
        original_W_O = None
        for name, module in tiny_model.named_modules():
            if hasattr(module, "W_O"):
                original_W_O = module.W_O.data.clone()
                break

        ablator.ablate(direction)
        ablator.restore()

        # Verify restoration
        if original_W_O is not None:
            for name, module in tiny_model.named_modules():
                if hasattr(module, "W_O"):
                    assert torch.allclose(module.W_O.data, original_W_O, atol=1e-5)
                    break

    def test_ablate_projects_direction_out(self, tiny_model):
        """After ablation, writing weights should have zero projection on direction."""
        ablator = DirectionalAblator(tiny_model)
        direction = torch.randn(32)
        direction = direction / direction.norm()
        ablator.ablate(direction)

        for name, module in tiny_model.named_modules():
            if hasattr(module, "W_O"):
                # W_O has shape (..., d_model); projection onto direction should be ~0
                proj = module.W_O.data @ direction
                assert proj.abs().max() < 1e-4
                break

    def test_ablate_with_metric(self, tiny_model, contrastive_tokens, behavior_score_fn):
        ablator = DirectionalAblator(tiny_model)
        behavior, control = contrastive_tokens
        direction = torch.randn(32)
        direction = direction / direction.norm()

        report = ablator.ablate(
            direction,
            behavior_score_fn=behavior_score_fn,
            behavior_tokens=behavior,
            control_tokens=control,
        )
        assert isinstance(report.behavior_before, float)
        assert isinstance(report.behavior_after, float)
        assert isinstance(report.suppression_fraction, float)
        ablator.restore()
