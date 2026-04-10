"""Data loading and tokenization helpers."""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import torch
from torch import Tensor


def tokenize(
    text: str | List[str],
    tokenizer,
    max_length: int = 128,
    padding: bool = True,
    return_tensors: str = "pt",
) -> Dict[str, Tensor]:
    """Tokenize text using a HuggingFace tokenizer.

    Args:
        text: Input text or list of texts.
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum sequence length.
        padding: Whether to pad to max_length.
        return_tensors: Return format ("pt" for PyTorch).

    Returns:
        Dictionary with 'input_ids' and 'attention_mask' tensors.
    """
    return tokenizer(
        text,
        max_length=max_length,
        padding=padding,
        truncation=True,
        return_tensors=return_tensors,
    )


def make_repeated_sequence(
    vocab_size: int,
    seq_len: int,
    n_repeats: int = 2,
    batch_size: int = 1,
) -> Tensor:
    """Generate a sequence with repeated random tokens (useful for induction head testing).

    Creates a pattern like [BOS, A, B, C, ..., A, B, C, ...] where the second
    half repeats the first half.

    Args:
        vocab_size: Size of vocabulary to sample from.
        seq_len: Length of the unique segment (before repeating).
        n_repeats: Number of times to repeat the segment.
        batch_size: Number of sequences in the batch.

    Returns:
        Tensor of shape (batch_size, seq_len * n_repeats).
    """
    unique_segment = torch.randint(1, vocab_size, (batch_size, seq_len))
    return unique_segment.repeat(1, n_repeats)


def batch_iterator(
    data: Tensor,
    batch_size: int,
    shuffle: bool = False,
) -> Iterator[Tensor]:
    """Iterate over a tensor in batches.

    Args:
        data: Input tensor with first dimension as batch.
        batch_size: Size of each batch.
        shuffle: Whether to shuffle before batching.

    Yields:
        Tensor batches.
    """
    n = data.size(0)
    if shuffle:
        indices = torch.randperm(n)
        data = data[indices]
    for i in range(0, n, batch_size):
        yield data[i : i + batch_size]


def generate_synthetic_features(
    n_features: int,
    d_hidden: int,
    n_samples: int,
    feature_probability: float = 0.05,
    device: str = "cpu",
) -> Tuple[Tensor, Tensor]:
    """Generate synthetic sparse feature data for superposition experiments.

    Each sample has each feature independently active with probability `feature_probability`.
    Active features have values drawn from U(0, 1).

    Args:
        n_features: Number of features.
        d_hidden: Hidden dimension (can be smaller than n_features for superposition).
        n_samples: Number of samples to generate.
        feature_probability: Probability of each feature being active.
        device: Device to place tensors on.

    Returns:
        Tuple of (feature_activations, importance_weights) where
        feature_activations is (n_samples, n_features) and
        importance_weights is (n_features,).
    """
    # Feature activations: sparse, with exponentially decaying importance
    mask = (torch.rand(n_samples, n_features, device=device) < feature_probability).float()
    values = torch.rand(n_samples, n_features, device=device)
    feature_activations = mask * values

    # Importance weights: exponentially decaying
    importance = 0.9 ** torch.arange(n_features, device=device, dtype=torch.float)

    return feature_activations, importance
