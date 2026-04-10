"""Attention pattern visualization.

Provides heatmap visualizations of attention patterns for individual heads
and comparative views across multiple heads/layers.

Reference:
    Visualization approach inspired by CircuitsVis and BertViz.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
from torch import Tensor

matplotlib.use("Agg")


def plot_attention_pattern(
    pattern: Tensor,
    tokens: Optional[List[str]] = None,
    title: str = "Attention Pattern",
    figsize: Tuple[int, int] = (8, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a single attention pattern as a heatmap.

    Args:
        pattern: (seq_q, seq_k) attention weights tensor.
        tokens: Optional list of token strings for axis labels.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure to this path.

    Returns:
        matplotlib Figure object.
    """
    if pattern.dim() > 2:
        pattern = pattern.mean(dim=0)

    fig, ax = plt.subplots(figsize=figsize)
    data = pattern.detach().cpu().numpy()

    im = ax.imshow(data, cmap="Blues", aspect="auto")
    ax.set_xlabel("Key Position")
    ax.set_ylabel("Query Position")
    ax.set_title(title)

    if tokens is not None:
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=8)

    plt.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_attention_heads(
    patterns: Dict[Tuple[int, int], Tensor],
    n_cols: int = 4,
    figsize_per_head: Tuple[float, float] = (3, 3),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot attention patterns for multiple heads in a grid.

    Args:
        patterns: Dict mapping (layer, head) -> (seq_q, seq_k) pattern.
        n_cols: Number of columns in the grid.
        figsize_per_head: Size per subplot.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    n_heads = len(patterns)
    n_rows = (n_heads + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(figsize_per_head[0] * n_cols, figsize_per_head[1] * n_rows),
    )
    if n_rows == 1:
        axes = axes.reshape(1, -1) if n_cols > 1 else np.array([[axes]])
    axes_flat = axes.flatten()

    for idx, ((layer, head), pattern) in enumerate(sorted(patterns.items())):
        ax = axes_flat[idx]
        if pattern.dim() > 2:
            pattern = pattern.mean(dim=0)
        data = pattern.detach().cpu().numpy()
        ax.imshow(data, cmap="Blues", aspect="auto")
        ax.set_title(f"L{layer}H{head}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused subplots
    for idx in range(n_heads, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.suptitle("Attention Patterns by Head", fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
