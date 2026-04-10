"""Induction head scoring metrics.

Computes scores that quantify how much an attention head exhibits
induction behavior (matching and copying repeated patterns).

Reference:
    "In-context Learning and Induction Heads" (Olsson et al., 2022)
"""

from __future__ import annotations

import torch
from torch import Tensor


def compute_induction_score(
    attention_pattern: Tensor,
    half_seq_len: int,
) -> float:
    """Compute the induction score for an attention head.

    For a repeated sequence [A B C ... A B C ...], the induction pattern
    means position i in the second half attends to position (i - half_seq_len + 1)
    in the first half (the token after the matching token's first occurrence).

    Args:
        attention_pattern: (batch, seq_q, seq_k) attention weights for one head.
        half_seq_len: Length of the unique segment (sequence is 2x this).

    Returns:
        Float score between 0 and 1. Higher = stronger induction behavior.
    """
    total_seq_len = attention_pattern.size(1)
    score = 0.0
    count = 0

    for i in range(half_seq_len, total_seq_len):
        # The token at position i is same as token at position (i - half_seq_len)
        # An induction head should attend from i to (i - half_seq_len + 1)
        target_pos = i - half_seq_len + 1
        if 0 <= target_pos < total_seq_len:
            score += attention_pattern[:, i, target_pos].mean().item()
            count += 1

    return score / max(count, 1)


def compute_prefix_matching_score(
    attention_pattern: Tensor,
    half_seq_len: int,
) -> float:
    """Compute prefix matching score (attending to the matching token itself).

    While the induction score measures attention to the *next* token after the match,
    this score measures attention to the matching token itself. This is the pattern
    of a "prefix matching" head.

    Args:
        attention_pattern: (batch, seq_q, seq_k) attention weights for one head.
        half_seq_len: Length of the unique segment.

    Returns:
        Float score between 0 and 1.
    """
    total_seq_len = attention_pattern.size(1)
    score = 0.0
    count = 0

    for i in range(half_seq_len, total_seq_len):
        target_pos = i - half_seq_len
        if 0 <= target_pos < total_seq_len:
            score += attention_pattern[:, i, target_pos].mean().item()
            count += 1

    return score / max(count, 1)


def compute_copying_score(
    model,
    tokens: Tensor,
    layer: int,
    head: int,
) -> float:
    """Compute how well a head copies information via its OV circuit.

    Measures whether the OV circuit (W_V @ W_O) approximately copies
    the input token identity to the output.

    Args:
        model: HookedTransformer model.
        tokens: (batch, seq_len) input tokens.
        layer: Layer index.
        head: Head index.

    Returns:
        Copying score (higher = better copier).
    """
    d_head = model.cfg.d_head
    block = model.blocks[layer]

    # OV circuit: W_V @ W_O
    W_V = block.attn.W_V[:, head, :]  # (d_model, d_head)
    W_O = block.attn.W_O[head, :, :]  # (d_head, d_model)
    W_OV = W_V @ W_O  # (d_model, d_model)

    # How much does the OV circuit preserve token identity?
    # Project through embedding and unembedding
    W_E = model.embed.W_E  # (d_vocab, d_model)
    W_U = model.unembed.W_U  # (d_model, d_vocab)

    # Full copying circuit: W_E @ W_OV @ W_U
    copying_matrix = W_E @ W_OV @ W_U  # (d_vocab, d_vocab)

    # Score: average diagonal value (self-copying) vs off-diagonal
    diag = copying_matrix.diag().mean().item()
    off_diag = (copying_matrix.sum() - copying_matrix.diag().sum()).item() / (copying_matrix.numel() - copying_matrix.size(0))

    return diag - off_diag
