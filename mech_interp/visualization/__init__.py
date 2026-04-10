"""Visualization utilities for mechanistic interpretability.

Provides matplotlib-based plotting functions for:
- Attention heatmaps
- Feature dashboards
- Circuit graphs
- Activation distributions
"""

from mech_interp.visualization.attention_viz import plot_attention_pattern, plot_attention_heads
from mech_interp.visualization.feature_viz import plot_feature_dashboard, plot_feature_density
from mech_interp.visualization.circuit_viz import plot_circuit, plot_computation_graph
from mech_interp.visualization.activation_viz import plot_activation_distribution, plot_layer_activations

__all__ = [
    "plot_attention_pattern",
    "plot_attention_heads",
    "plot_feature_dashboard",
    "plot_feature_density",
    "plot_circuit",
    "plot_computation_graph",
    "plot_activation_distribution",
    "plot_layer_activations",
]
