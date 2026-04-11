"""Activation patching and causal intervention methods.

This module provides tools for understanding causal structure in transformer
models through activation patching (interchange interventions), path patching,
causal tracing, and ablation methods.

These techniques are foundational for mechanistic interpretability, enabling
researchers to identify which components and pathways are causally responsible
for specific model behaviors.

Key references:
    - Vig et al., "Causal Mediation Analysis for Interpreting Neural NLP" (2020)
    - Wang et al., "Interpretability in the Wild" (2022)
    - Meng et al., "Locating and Editing Factual Associations in GPT" (2022)
    - Conmy et al., "Towards Automated Circuit Discovery" (2023)
"""

from mech_interp.activation_patching.patching import (
    activation_patch,
    get_activation_patch_results,
)
from mech_interp.activation_patching.path_patching import (
    path_patch,
    node_path_patch,
    edge_path_patch,
)
from mech_interp.activation_patching.causal_tracing import causal_trace
from mech_interp.activation_patching.resample_ablation import (
    resample_ablation,
    mean_ablation,
    zero_ablation,
)
from mech_interp.activation_patching.attribution_patching import (
    AttributionPatcher,
    AttributionResult,
)

__all__ = [
    "activation_patch",
    "path_patch",
    "causal_trace",
    "resample_ablation",
    "get_activation_patch_results",
    "node_path_patch",
    "edge_path_patch",
    "mean_ablation",
    "zero_ablation",
    "AttributionPatcher",
    "AttributionResult",
]
