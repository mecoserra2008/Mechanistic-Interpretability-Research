"""Attention head importance scoring via ablation.

Measures the importance of each attention head by ablating it (zeroing its output)
and measuring the effect on model performance.

Reference:
    "Are Sixteen Heads Really Better than One?" (Michel et al., 2019)
    "Interpretability in the Wild" (Wang et al., 2022)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor


def ablate_head(
    model,
    tokens: Tensor,
    layer: int,
    head: int,
    metric_fn: Callable[[Tensor], Tensor],
) -> float:
    """Ablate a single attention head and return the metric change.

    Zeroes the output of the specified head and measures how much the
    model's performance (as measured by metric_fn) changes.

    Args:
        model: HookedTransformer model.
        tokens: (batch, seq_len) input tokens.
        layer: Layer index of the head to ablate.
        head: Head index to ablate.
        metric_fn: Function taking logits -> scalar metric.

    Returns:
        Change in metric (ablated - original). Negative = head was helpful.
    """
    # Original metric
    original_logits = model(tokens)
    original_metric = metric_fn(original_logits).item()

    # Ablated metric
    def zero_head_hook(tensor, hook_point):
        # tensor shape: (batch, seq, n_heads, d_head)
        tensor[:, :, head, :] = 0.0
        return tensor

    hook_name = f"blocks.{layer}.attn.hook_result"
    ablated_logits = model.run_with_hooks(
        tokens, fwd_hooks=[(hook_name, zero_head_hook)]
    )
    ablated_metric = metric_fn(ablated_logits).item()

    return ablated_metric - original_metric


def score_head_importance(
    model,
    tokens: Tensor,
    metric_fn: Callable[[Tensor], Tensor],
    layers: Optional[List[int]] = None,
) -> Dict[Tuple[int, int], float]:
    """Score the importance of all attention heads via ablation.

    For each head, measures how much ablating it changes the metric.
    Larger magnitude = more important head.

    Args:
        model: HookedTransformer model.
        tokens: (batch, seq_len) input tokens.
        metric_fn: Function taking logits -> scalar metric.
        layers: Optional list of layers to test. If None, tests all.

    Returns:
        Dictionary mapping (layer, head) -> importance score (metric change).
    """
    if layers is None:
        layers = list(range(model.cfg.n_layers))

    scores = {}
    for layer in layers:
        for head in range(model.cfg.n_heads):
            scores[(layer, head)] = ablate_head(model, tokens, layer, head, metric_fn)

    return scores


def rank_heads_by_importance(
    scores: Dict[Tuple[int, int], float],
    top_k: Optional[int] = None,
) -> List[Tuple[int, int, float]]:
    """Rank heads by absolute importance score.

    Args:
        scores: From score_head_importance.
        top_k: Return only the top-k most important heads.

    Returns:
        Sorted list of (layer, head, score) tuples.
    """
    ranked = [(l, h, abs(s)) for (l, h), s in scores.items()]
    ranked.sort(key=lambda x: -x[2])
    if top_k is not None:
        ranked = ranked[:top_k]
    return ranked
