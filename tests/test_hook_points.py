"""Tests for HookPoint registration, forwarding, caching, and removal."""

import torch
import pytest

from mech_interp.models.hook_points import HookPoint


class TestHookPointCreation:
    """Test HookPoint creation and basic properties."""

    def test_create_hook_point(self):
        hp = HookPoint(name="test_hook")
        assert hp.name == "test_hook"

    def test_default_name_is_empty(self):
        hp = HookPoint()
        assert hp.name == ""

    def test_no_hooks_initially(self):
        hp = HookPoint(name="test")
        assert not hp.has_hooks()

    def test_repr_contains_name(self):
        hp = HookPoint(name="blocks.0.attn.hook_q")
        r = repr(hp)
        assert "blocks.0.attn.hook_q" in r

    def test_repr_shows_hook_counts(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, h: x, direction="fwd")
        assert "fwd_hooks=1" in repr(hp)
        assert "bwd_hooks=0" in repr(hp)


class TestHookPointForward:
    """Test that HookPoint passes data through correctly."""

    def test_identity_without_hooks(self):
        hp = HookPoint(name="test")
        x = torch.randn(2, 3)
        out = hp(x)
        assert torch.equal(x, out)

    def test_forward_preserves_shape(self):
        hp = HookPoint(name="test")
        for shape in [(4,), (2, 3), (4, 8, 16), (1, 2, 3, 4)]:
            x = torch.randn(*shape)
            assert hp(x).shape == shape

    def test_forward_preserves_grad_tracking(self):
        hp = HookPoint(name="test")
        x = torch.randn(2, 3, requires_grad=True)
        out = hp(x)
        out.sum().backward()
        assert x.grad is not None


class TestHookRegistration:
    """Test adding and removing hooks."""

    def test_add_forward_hook(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x * 2, direction="fwd")
        assert hp.has_hooks()
        assert len(hp._fwd_hooks_custom) == 1

    def test_add_backward_hook(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x * 2, direction="bwd")
        assert hp.has_hooks()
        assert len(hp._bwd_hooks_custom) == 1

    def test_invalid_direction_raises(self):
        hp = HookPoint(name="test")
        with pytest.raises(ValueError, match="direction must be"):
            hp.add_hook(lambda x, hp: x, direction="invalid")

    def test_remove_forward_hooks_only(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x, direction="fwd")
        hp.add_hook(lambda x, hp: x, direction="bwd")
        hp.remove_hooks(direction="fwd")
        assert len(hp._fwd_hooks_custom) == 0
        assert len(hp._bwd_hooks_custom) == 1

    def test_remove_backward_hooks_only(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x, direction="fwd")
        hp.add_hook(lambda x, hp: x, direction="bwd")
        hp.remove_hooks(direction="bwd")
        assert len(hp._fwd_hooks_custom) == 1
        assert len(hp._bwd_hooks_custom) == 0

    def test_remove_both_hooks(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x, direction="fwd")
        hp.add_hook(lambda x, hp: x, direction="bwd")
        hp.remove_hooks(direction="both")
        assert not hp.has_hooks()

    def test_remove_hooks_default_is_both(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x, direction="fwd")
        hp.add_hook(lambda x, hp: x, direction="bwd")
        hp.remove_hooks()  # default direction="both"
        assert not hp.has_hooks()

    def test_add_named_hook(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x, hook_name="my_hook")
        assert hp._fwd_hooks_custom[0][0] == "my_hook"

    def test_multiple_forward_hooks(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x + 1, hook_name="add1")
        hp.add_hook(lambda x, hp: x * 2, hook_name="mul2")
        assert len(hp._fwd_hooks_custom) == 2


class TestHookExecution:
    """Test that hooks modify activations correctly."""

    def test_hook_doubles_output(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x * 2.0)
        x = torch.ones(2, 3)
        out = hp(x)
        assert torch.allclose(out, torch.ones(2, 3) * 2.0)

    def test_hook_returning_none_keeps_original(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hook_point: None)
        x = torch.ones(2, 3)
        out = hp(x)
        assert torch.equal(out, x)

    def test_multiple_hooks_compose_in_order(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x + 1)  # First: add 1
        hp.add_hook(lambda x, hp: x * 3)  # Then: multiply by 3
        x = torch.ones(2, 3)
        out = hp(x)
        # (1 + 1) * 3 = 6
        assert torch.allclose(out, torch.ones(2, 3) * 6.0)

    def test_hook_receives_hook_point_reference(self):
        hp = HookPoint(name="test_name")
        received_names = []

        def hook_fn(x, hook_point):
            received_names.append(hook_point.name)
            return None

        hp.add_hook(hook_fn)
        hp(torch.ones(1))
        assert received_names == ["test_name"]

    def test_hook_zeros_activation(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: torch.zeros_like(x))
        x = torch.randn(3, 4)
        out = hp(x)
        assert torch.allclose(out, torch.zeros(3, 4))

    def test_hooks_cleared_after_removal(self):
        hp = HookPoint(name="test")
        hp.add_hook(lambda x, hp: x * 0.0)
        hp.remove_hooks()
        x = torch.ones(2, 4)
        out = hp(x)
        assert torch.equal(x, out)


class TestHookCaching:
    """Test using hooks for caching activations."""

    def test_cache_activation_in_dict(self):
        hp = HookPoint(name="cached_hook")
        cache = {}

        def cache_hook(x, hook_point):
            cache[hook_point.name] = x.clone()
            return None

        hp.add_hook(cache_hook)
        x = torch.randn(2, 4)
        hp(x)

        assert "cached_hook" in cache
        assert torch.allclose(cache["cached_hook"], x)

    def test_cache_preserves_values_across_calls(self):
        hp = HookPoint(name="test")
        history = []

        def log_hook(x, hook_point):
            history.append(x.clone())
            return None

        hp.add_hook(log_hook)

        hp(torch.ones(1))
        hp(torch.ones(1) * 2)
        hp(torch.ones(1) * 3)

        assert len(history) == 3
        assert history[0].item() == 1.0
        assert history[1].item() == 2.0
        assert history[2].item() == 3.0

    def test_cache_hook_does_not_modify_output(self):
        hp = HookPoint(name="test")
        cache = {}

        def cache_hook(x, hook_point):
            cache["val"] = x.detach().clone()
            return None  # Do not modify

        hp.add_hook(cache_hook)
        x = torch.randn(3, 5)
        out = hp(x)
        assert torch.equal(out, x)
        assert "val" in cache
