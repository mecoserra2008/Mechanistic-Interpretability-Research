"""Induction head detection.

Detects induction heads by generating repeated random sequences and measuring
whether attention heads attend from the second occurrence of a token to the
position after the first occurrence (the "induction" pattern).

Reference:
    "In-context Learning and Induction Heads" (Olsson et al., 2022)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.induction_heads.scoring import compute_induction_score


def detect_induction_heads(
    model,
    seq_len: int = 50,
    n_samples: int = 10,
    threshold: float = 0.4,
    vocab_size: Optional[int] = None,
) -> List[Tuple[int, int, float]]:
    """Detect induction heads by testing on repeated random sequences.

    Generates sequences of the form [A B C ... A B C ...] and measures
    whether each attention head attends from the second occurrence of each
    token to the position after the first occurrence.

    Args:
        model: HookedTransformer model.
        seq_len: Length of the unique segment (half the total sequence).
        n_samples: Number of random sequences to test.
        threshold: Minimum induction score to classify as induction head.
        vocab_size: Vocabulary size for random tokens (defaults to model's d_vocab).

    Returns:
        List of (layer, head, score) tuples for heads exceeding the threshold,
        sorted by score descending.
    """
    if vocab_size is None:
        vocab_size = model.cfg.d_vocab

    device = next(model.parameters()).device

    # Generate repeated sequences
    unique_segment = torch.randint(1, vocab_size, (n_samples, seq_len), device=device)
    tokens = unique_segment.repeat(1, 2)  # [A B C ... A B C ...]

    # Get attention patterns for all heads
    pattern_hooks = [
        f"blocks.{i}.attn.hook_pattern"
        for i in range(model.cfg.n_layers)
    ]
    _, cache = model.run_with_cache(
        tokens, names_filter=lambda n: n in pattern_hooks
    )

    induction_heads = []
    for layer in range(model.cfg.n_layers):
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        if hook_name not in cache:
            continue

        # pattern shape: (batch, n_heads, seq_q, seq_k)
        pattern = cache[hook_name]

        for head in range(model.cfg.n_heads):
            score = compute_induction_score(
                pattern[:, head], seq_len
            )
            if score > threshold:
                induction_heads.append((layer, head, score))

    # Sort by score descending
    induction_heads.sort(key=lambda x: -x[2])
    return induction_heads


def detect_previous_token_heads(
    model,
    seq_len: int = 50,
    n_samples: int = 10,
    threshold: float = 0.4,
) -> List[Tuple[int, int, float]]:
    """Detect previous token heads (attend to the immediately previous position).

    These heads form the first part of the induction circuit. They move
    information from token[i] to position[i+1], setting up the key for
    the induction head to match against.

    Args:
        model: HookedTransformer model.
        seq_len: Sequence length for testing.
        n_samples: Number of test sequences.
        threshold: Minimum score to classify as previous-token head.

    Returns:
        List of (layer, head, score) tuples.
    """
    device = next(model.parameters()).device
    tokens = torch.randint(1, model.cfg.d_vocab, (n_samples, seq_len), device=device)

    pattern_hooks = [
        f"blocks.{i}.attn.hook_pattern"
        for i in range(model.cfg.n_layers)
    ]
    _, cache = model.run_with_cache(
        tokens, names_filter=lambda n: n in pattern_hooks
    )

    prev_token_heads = []
    for layer in range(model.cfg.n_layers):
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        if hook_name not in cache:
            continue

        pattern = cache[hook_name]

        for head in range(model.cfg.n_heads):
            # Score: average attention on the immediately previous position
            head_pattern = pattern[:, head]  # (batch, seq_q, seq_k)
            # For each query position i > 0, how much does it attend to position i-1?
            prev_token_score = 0.0
            count = 0
            for i in range(1, head_pattern.size(1)):
                prev_token_score += head_pattern[:, i, i - 1].mean().item()
                count += 1
            score = prev_token_score / max(count, 1)

            if score > threshold:
                prev_token_heads.append((layer, head, score))

    prev_token_heads.sort(key=lambda x: -x[2])
    return prev_token_heads
