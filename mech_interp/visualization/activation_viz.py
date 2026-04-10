"""Activation distribution visualization.

Plot activation distributions across layers, residual stream norms,
and other activation statistics useful for understanding model internals.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
from torch import Tensor

matplotlib.use("Agg")


def plot_activation_distribution(
    activations: Tensor,
    title: str = "Activation Distribution",
    figsize: Tuple[int, int] = (10, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot the distribution of activation values.

    Args:
        activations: Tensor of activation values.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    data = activations.detach().cpu().flatten().numpy()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].hist(data, bins=100, color="steelblue", edgecolor="white", density=True)
    axes[0].set_xlabel("Activation Value")
    axes[0].set_ylabel("Density")
    axes[0].set_title(title)

    # Q-Q style: sorted values
    sorted_data = np.sort(data)
    axes[1].plot(sorted_data, ".", markersize=0.5, color="steelblue")
    axes[1].set_xlabel("Index (sorted)")
    axes[1].set_ylabel("Activation Value")
    axes[1].set_title("Sorted Activations")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_layer_activations(
    cache: Dict[str, Tensor],
    metric: str = "norm",
    title: str = "Activation Norms Across Layers",
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot activation statistics across layers.

    Args:
        cache: ActivationCache with residual stream activations.
        metric: "norm" for L2 norm, "mean" for mean value, "std" for std.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    layers = []
    values = []

    for name in sorted(cache.keys()):
        if "hook_resid_post" in name or "hook_resid_pre" in name:
            tensor = cache[name] if isinstance(cache, dict) else cache[name]
            if isinstance(tensor, Tensor):
                tensor = tensor.detach().cpu()
                if metric == "norm":
                    val = tensor.norm(dim=-1).mean().item()
                elif metric == "mean":
                    val = tensor.mean().item()
                elif metric == "std":
                    val = tensor.std().item()
                else:
                    val = tensor.norm(dim=-1).mean().item()

                layers.append(name)
                values.append(val)

    ax.bar(range(len(layers)), values, color="steelblue", edgecolor="white")
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([l.split(".")[-1][:10] for l in layers], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(metric.capitalize())
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_residual_stream_norms(
    norms: List[float],
    labels: Optional[List[str]] = None,
    title: str = "Residual Stream Norms Across Layers",
    figsize: Tuple[int, int] = (10, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot residual stream L2 norms across layers.

    Args:
        norms: List of norm values, one per layer.
        labels: Optional layer labels.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    x = range(len(norms))
    ax.plot(x, norms, "o-", color="steelblue", linewidth=2, markersize=6)
    ax.set_xlabel("Layer")
    ax.set_ylabel("L2 Norm")
    ax.set_title(title)

    if labels:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
