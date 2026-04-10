"""Tests for HookedTransformer model creation, forward pass, caching, and hooks."""

import torch
import pytest

from mech_interp.models import HookedTransformer, TransformerConfig
from mech_interp.models.hook_points import HookPoint


class TestModelCreation:
    """Test model creation from config."""

    def test_create_from_config(self, small_config):
        model = HookedTransformer(small_config)
        assert model.cfg.d_model == 32
        assert model.cfg.n_layers == 2
        assert model.cfg.n_heads == 2

    def test_from_config_classmethod(self, small_config):
        model = HookedTransformer.from_config(small_config)
        assert isinstance(model, HookedTransformer)

    def test_default_d_head(self):
        cfg = TransformerConfig(d_model=64, n_heads=4)
        assert cfg.d_head == 16

    def test_default_d_mlp(self):
        cfg = TransformerConfig(d_model=64)
        assert cfg.d_mlp == 256

    def test_attention_only_model(self):
        cfg = TransformerConfig(
            d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16,
            attn_only=True,
        )
        model = HookedTransformer(cfg)
        tokens = torch.randint(0, 50, (1, 8))
        logits = model(tokens)
        assert logits.shape == (1, 8, 50)

    def test_model_device(self, small_model):
        assert small_model.device == torch.device("cpu")

    def test_model_has_correct_blocks(self, small_model):
        assert len(small_model.blocks) == 2


class TestForwardPass:
    """Test forward pass returns correct shapes."""

    def test_forward_shape(self, small_model, sample_tokens):
        logits = small_model(sample_tokens)
        batch, seq = sample_tokens.shape
        assert logits.shape == (batch, seq, small_model.cfg.d_vocab)

    def test_forward_single_batch(self, small_model, single_batch_tokens):
        logits = small_model(single_batch_tokens)
        assert logits.shape == (1, single_batch_tokens.shape[1], small_model.cfg.d_vocab)

    def test_forward_deterministic(self, small_model, sample_tokens):
        """Same input should produce same output."""
        logits1 = small_model(sample_tokens)
        logits2 = small_model(sample_tokens)
        assert torch.allclose(logits1, logits2)

    def test_forward_different_seq_lengths(self, small_model):
        for seq_len in [1, 4, 8, 16]:
            tokens = torch.randint(0, 50, (1, seq_len))
            logits = small_model(tokens)
            assert logits.shape == (1, seq_len, 50)


class TestRunWithCache:
    """Test run_with_cache functionality."""

    def test_returns_logits_and_cache(self, small_model, sample_tokens):
        logits, cache = small_model.run_with_cache(sample_tokens)
        assert logits.shape[-1] == small_model.cfg.d_vocab
        assert len(cache) > 0

    def test_cache_contains_residual_stream(self, small_model, sample_tokens):
        _, cache = small_model.run_with_cache(sample_tokens)
        for layer in range(small_model.cfg.n_layers):
            assert f"blocks.{layer}.hook_resid_pre" in cache
            assert f"blocks.{layer}.hook_resid_mid" in cache
            assert f"blocks.{layer}.hook_resid_post" in cache

    def test_cache_contains_attention_patterns(self, small_model, sample_tokens):
        _, cache = small_model.run_with_cache(sample_tokens)
        for layer in range(small_model.cfg.n_layers):
            assert f"blocks.{layer}.attn.hook_pattern" in cache

    def test_cache_activation_shapes(self, small_model, sample_tokens):
        batch, seq = sample_tokens.shape
        d_model = small_model.cfg.d_model
        n_heads = small_model.cfg.n_heads
        d_head = small_model.cfg.d_head

        _, cache = small_model.run_with_cache(sample_tokens)

        # Residual stream: (batch, seq, d_model)
        resid = cache["blocks.0.hook_resid_post"]
        assert resid.shape == (batch, seq, d_model)

        # Attention pattern: (batch, n_heads, seq, seq)
        pattern = cache["blocks.0.attn.hook_pattern"]
        assert pattern.shape == (batch, n_heads, seq, seq)

        # Q, K, V: (batch, seq, n_heads, d_head)
        q = cache["blocks.0.attn.hook_q"]
        assert q.shape == (batch, seq, n_heads, d_head)

    def test_cache_with_filter(self, small_model, sample_tokens):
        _, cache = small_model.run_with_cache(
            sample_tokens,
            names_filter=lambda n: "hook_pattern" in n,
        )
        for key in cache.keys():
            assert "hook_pattern" in key

    def test_cache_filter_limits_count(self, small_model, sample_tokens):
        _, full_cache = small_model.run_with_cache(sample_tokens)
        _, filtered_cache = small_model.run_with_cache(
            sample_tokens,
            names_filter=lambda n: "hook_resid_post" in n,
        )
        assert len(filtered_cache) < len(full_cache)
        assert len(filtered_cache) == small_model.cfg.n_layers

    def test_logits_match_forward(self, small_model, sample_tokens):
        logits_fwd = small_model(sample_tokens)
        logits_cache, _ = small_model.run_with_cache(sample_tokens)
        assert torch.allclose(logits_fwd, logits_cache)

    def test_hooks_cleaned_up_after_cache(self, small_model, sample_tokens):
        small_model.run_with_cache(sample_tokens)
        # No hooks should remain after run_with_cache
        for hp in small_model.all_hook_points().values():
            assert not hp.has_hooks()


class TestRunWithHooks:
    """Test run_with_hooks functionality."""

    def test_hook_is_called(self, small_model, sample_tokens):
        called = []

        def record_hook(tensor, hook_point):
            called.append(True)
            return tensor

        small_model.run_with_hooks(
            sample_tokens,
            fwd_hooks=[("blocks.0.attn.hook_pattern", record_hook)],
        )
        assert len(called) > 0

    def test_hook_modifies_output(self, small_model, sample_tokens):
        original_logits = small_model(sample_tokens)

        def zero_hook(tensor, hook_point):
            return torch.zeros_like(tensor)

        modified_logits = small_model.run_with_hooks(
            sample_tokens,
            fwd_hooks=[("blocks.0.hook_resid_pre", zero_hook)],
        )
        assert not torch.allclose(original_logits, modified_logits)

    def test_multiple_hooks(self, small_model, sample_tokens):
        hooks_called = set()

        def make_hook(name):
            def hook_fn(tensor, hook_point):
                hooks_called.add(name)
                return tensor
            return hook_fn

        small_model.run_with_hooks(
            sample_tokens,
            fwd_hooks=[
                ("blocks.0.attn.hook_pattern", make_hook("L0_attn")),
                ("blocks.1.attn.hook_pattern", make_hook("L1_attn")),
            ],
        )
        assert "L0_attn" in hooks_called
        assert "L1_attn" in hooks_called

    def test_hooks_cleaned_up(self, small_model, sample_tokens):
        small_model.run_with_hooks(
            sample_tokens,
            fwd_hooks=[("blocks.0.attn.hook_pattern", lambda x, h: x)],
        )
        for hp in small_model.all_hook_points().values():
            assert not hp.has_hooks()

    def test_returns_logits(self, small_model, sample_tokens):
        logits = small_model.run_with_hooks(sample_tokens)
        assert logits.shape[-1] == small_model.cfg.d_vocab


class TestHookPointNames:
    """Test hook point enumeration."""

    def test_returns_sorted_list(self, small_model):
        names = small_model.hook_point_names()
        assert names == sorted(names)

    def test_contains_embed_hooks(self, small_model):
        names = small_model.hook_point_names()
        assert "hook_embed" in names
        assert "hook_pos_embed" in names

    def test_contains_block_hooks(self, small_model):
        names = small_model.hook_point_names()
        assert "blocks.0.attn.hook_q" in names
        assert "blocks.0.attn.hook_k" in names
        assert "blocks.0.attn.hook_v" in names
        assert "blocks.0.attn.hook_pattern" in names
        assert "blocks.0.attn.hook_result" in names
        assert "blocks.0.mlp.hook_pre" in names
        assert "blocks.0.mlp.hook_post" in names

    def test_all_hook_points_returns_dict(self, small_model):
        hooks = small_model.all_hook_points()
        assert isinstance(hooks, dict)
        for name, hp in hooks.items():
            assert isinstance(hp, HookPoint)


class TestGetResidualStream:
    """Test get_residual_stream method."""

    def test_shape(self, small_model, sample_tokens):
        resid = small_model.get_residual_stream(sample_tokens, layer=0)
        batch, seq = sample_tokens.shape
        assert resid.shape == (batch, seq, small_model.cfg.d_model)

    def test_include_mlp_true(self, small_model, sample_tokens):
        resid = small_model.get_residual_stream(sample_tokens, layer=0, include_mlp=True)
        assert resid.shape[-1] == small_model.cfg.d_model

    def test_include_mlp_false(self, small_model, sample_tokens):
        resid = small_model.get_residual_stream(sample_tokens, layer=0, include_mlp=False)
        assert resid.shape[-1] == small_model.cfg.d_model
