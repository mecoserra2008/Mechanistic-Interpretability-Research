"""Transcoders: an alternative to SAEs for mechanistic interpretability.

While SAEs decompose activations at a single site, transcoders map inputs
to outputs of a component (typically an MLP layer) through a sparse bottleneck.
This enables direct feature-to-feature attribution and can be more interpretable
than SAEs.

Variants:
    - Transcoder: Standard MLP-replacement transcoder
    - SkipTranscoder: Adds an affine skip connection
    - CrossLayerTranscoder: Features span multiple layers (CLTs)

References:
    - "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
    - "Circuit Tracing: Revealing Computational Graphs in Language Models"
      (Anthropic, March 2025) - introduces cross-layer transcoders
"""

from mech_interp.transcoders.config import TranscoderConfig
from mech_interp.transcoders.transcoder import Transcoder
from mech_interp.transcoders.skip_transcoder import SkipTranscoder
from mech_interp.transcoders.cross_layer_transcoder import CrossLayerTranscoder
from mech_interp.transcoders.trainer import TranscoderTrainer

__all__ = [
    "TranscoderConfig",
    "Transcoder",
    "SkipTranscoder",
    "CrossLayerTranscoder",
    "TranscoderTrainer",
]
