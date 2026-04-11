"""Sparse Autoencoders for mechanistic interpretability.

Sparse autoencoders decompose neural network activations into sparse,
interpretable features. This module implements three SAE variants from
the literature:

- StandardSAE: ReLU activation + L1 sparsity penalty
- TopKSAE: Structural sparsity via top-k selection
- JumpReLUSAE: Learnable per-feature thresholds

References:
    - "Towards Monosemanticity" (Anthropic, 2023)
    - "Scaling Monosemanticity" (Anthropic, 2024)
    - "Sparse Autoencoders Find Highly Interpretable Features" (Cunningham et al., 2023)
"""

from mech_interp.sae.config import SAEConfig
from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE
from mech_interp.sae.gated_sae import GatedSAE
from mech_interp.sae.matryoshka_sae import MatryoshkaSAE
from mech_interp.sae.end_to_end_sae import EndToEndSAE
from mech_interp.sae.trainer import SAETrainer
from mech_interp.sae.analysis import FeatureAnalyzer
from mech_interp.sae.absorption import AbsorptionDetector, AbsorptionReport
from mech_interp.sae.crosscoder import (
    Crosscoder,
    CrosscoderConfig,
    CrosscoderTrainer,
    ModelDiffReport,
)

__all__ = [
    "SAEConfig",
    "StandardSAE",
    "TopKSAE",
    "JumpReLUSAE",
    "GatedSAE",
    "MatryoshkaSAE",
    "EndToEndSAE",
    "SAETrainer",
    "FeatureAnalyzer",
    "AbsorptionDetector",
    "AbsorptionReport",
    "Crosscoder",
    "CrosscoderConfig",
    "CrosscoderTrainer",
    "ModelDiffReport",
]
