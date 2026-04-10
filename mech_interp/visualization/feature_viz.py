"""Feature visualization for sparse autoencoders.

Provides dashboards and plots for understanding SAE features including
activation distributions, feature density histograms, and max-activating
example summaries.

Reference:
    Inspired by SAE-Vis and Anthropic's feature visualization dashboards.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
from torch import Tensor

matplotlib.use("Agg")


def plot_feature_dashboard(
    feature_activations: Tensor,
    feature_idx: int,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 4),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a dashboard for a single SAE feature.

    Shows activation distribution, firing pattern, and basic statistics.

    Args:
        feature_activations: (n_samples,) activation values for this feature.
        feature_idx: Index of the feature.
        title: Optional title override.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    data = feature_activations.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Activation distribution
    axes[0].hist(data[data > 0], bins=50, color="steelblue", edgecolor="white")
    axes[0].set_xlabel("Activation Value")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Activation Distribution (when active)")

    # Firing pattern over samples
    firing = (data > 0).astype(float)
    axes[1].plot(firing[:200], ".", markersize=1, color="steelblue")
    axes[1].set_xlabel("Sample Index")
    axes[1].set_ylabel("Active")
    axes[1].set_title("Firing Pattern (first 200 samples)")
    axes[1].set_ylim(-0.1, 1.1)

    # Statistics box
    stats_text = (
        f"Feature #{feature_idx}\n"
        f"Firing Rate: {firing.mean():.4f}\n"
        f"Mean (active): {data[data > 0].mean():.4f}\n"
        f"Max: {data.max():.4f}\n"
        f"Std (active): {data[data > 0].std():.4f}"
    )
    axes[2].text(0.1, 0.5, stats_text, transform=axes[2].transAxes,
                 fontsize=12, verticalalignment="center", fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    axes[2].set_axis_off()
    axes[2].set_title("Statistics")

    fig.suptitle(title or f"Feature #{feature_idx} Dashboard", fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_feature_density(
    firing_rates: Tensor,
    title: str = "Feature Density Distribution",
    figsize: Tuple[int, int] = (10, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot the distribution of feature firing rates across all features.

    Args:
        firing_rates: (d_sae,) tensor of per-feature firing rates.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure.

    Returns:
        matplotlib Figure object.
    """
    data = firing_rates.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Histogram
    axes[0].hist(data, bins=50, color="steelblue", edgecolor="white")
    axes[0].set_xlabel("Firing Rate")
    axes[0].set_ylabel("Number of Features")
    axes[0].set_title("Firing Rate Distribution")
    axes[0].axvline(x=1e-5, color="red", linestyle="--", label="Dead threshold")
    axes[0].legend()

    # Log-scale histogram
    axes[1].hist(data[data > 0], bins=50, color="steelblue", edgecolor="white")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Firing Rate (log scale)")
    axes[1].set_ylabel("Number of Features")
    axes[1].set_title("Firing Rate Distribution (log scale)")

    n_dead = (data < 1e-5).sum()
    fig.suptitle(f"{title} ({n_dead}/{len(data)} dead features)", fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
