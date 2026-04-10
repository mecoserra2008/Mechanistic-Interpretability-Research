"""Attention pattern extraction and analysis.

Extract and analyze attention patterns across all heads and layers,
including pattern statistics and clustering.

Reference:
    "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


def extract_attention_patterns(
    model,
    tokens: Tensor,
    layers: Optional[List[int]] = None,
) -> Dict[Tuple[int, int], Tensor]:
    """Extract attention patterns for all (or specified) heads.

    Args:
        model: HookedTransformer model.
        tokens: (batch, seq_len) input tokens.
        layers: Optional list of layer indices. If None, extracts all layers.

    Returns:
        Dictionary mapping (layer, head) -> (batch, seq_q, seq_k) attention patterns.
    """
    if layers is None:
        layers = list(range(model.cfg.n_layers))

    hook_names = [f"blocks.{i}.attn.hook_pattern" for i in layers]
    _, cache = model.run_with_cache(
        tokens, names_filter=lambda n: n in hook_names
    )

    patterns = {}
    for layer in layers:
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        if hook_name in cache:
            # (batch, n_heads, seq_q, seq_k)
            layer_patterns = cache[hook_name]
            for head in range(model.cfg.n_heads):
                patterns[(layer, head)] = layer_patterns[:, head]

    return patterns


def get_attention_pattern(
    model,
    tokens: Tensor,
    layer: int,
    head: int,
) -> Tensor:
    """Get the attention pattern for a specific head.

    Args:
        model: HookedTransformer model.
        tokens: (batch, seq_len) input tokens.
        layer: Layer index.
        head: Head index.

    Returns:
        (batch, seq_q, seq_k) attention pattern tensor.
    """
    hook_name = f"blocks.{layer}.attn.hook_pattern"
    _, cache = model.run_with_cache(
        tokens, names_filter=lambda n: n == hook_name
    )
    return cache[hook_name][:, head]


def compute_attention_entropy(patterns: Dict[Tuple[int, int], Tensor]) -> Dict[Tuple[int, int], float]:
    """Compute the average entropy of attention distributions for each head.

    Lower entropy = more focused attention; higher entropy = more diffuse.

    Args:
        patterns: Dictionary from extract_attention_patterns.

    Returns:
        Dictionary mapping (layer, head) -> average entropy.
    """
    entropies = {}
    for key, pattern in patterns.items():
        # pattern: (batch, seq_q, seq_k)
        # Add small epsilon to avoid log(0)
        log_pattern = torch.log(pattern + 1e-10)
        entropy = -(pattern * log_pattern).sum(dim=-1).mean().item()
        entropies[key] = entropy
    return entropies


def find_attention_heads_by_pattern(
    patterns: Dict[Tuple[int, int], Tensor],
    target_pattern: str = "diagonal",
    threshold: float = 0.3,
) -> List[Tuple[int, int, float]]:
    """Find heads matching a specific attention pattern type.

    Supported patterns:
    - "diagonal": Attending to the same position (identity)
    - "previous": Attending to the previous position
    - "first": Attending heavily to the first position (BOS)

    Args:
        patterns: Dictionary from extract_attention_patterns.
        target_pattern: Pattern type to search for.
        threshold: Minimum score to report.

    Returns:
        List of (layer, head, score) tuples.
    """
    results = []

    for (layer, head), pattern in patterns.items():
        # pattern: (batch, seq_q, seq_k), average over batch
        avg_pattern = pattern.mean(dim=0)  # (seq_q, seq_k)
        seq_len = avg_pattern.size(0)

        if target_pattern == "diagonal":
            # Score: average diagonal attention
            score = avg_pattern.diag().mean().item()
        elif target_pattern == "previous":
            # Score: average attention to position i-1
            score = 0.0
            for i in range(1, seq_len):
                score += avg_pattern[i, i - 1].item()
            score /= max(seq_len - 1, 1)
        elif target_pattern == "first":
            # Score: average attention to position 0
            score = avg_pattern[:, 0].mean().item()
        else:
            continue

        if score > threshold:
            results.append((layer, head, score))

    results.sort(key=lambda x: -x[2])
    return results
