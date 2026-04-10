"""Shared test fixtures for the mechanistic interpretability framework."""

import pytest
import torch

from mech_interp.models import TransformerConfig, HookedTransformer


@pytest.fixture
def small_model():
    """Create a small HookedTransformer for fast testing."""
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16, device="cpu"
    )
    return HookedTransformer(cfg)


@pytest.fixture
def small_config():
    """Return a small TransformerConfig for testing."""
    return TransformerConfig(
        d_model=32, n_layers=2, n_heads=2, d_vocab=50, n_ctx=16, device="cpu"
    )


@pytest.fixture
def sample_tokens():
    """Create sample token tensors for testing."""
    return torch.randint(0, 50, (2, 8))


@pytest.fixture
def single_batch_tokens():
    """Create a single-batch token tensor for testing."""
    return torch.randint(0, 50, (1, 8))
