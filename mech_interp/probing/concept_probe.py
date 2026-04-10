"""Concept-specific probing for analyzing what models represent.

ConceptProbe wraps LinearProbe/NonlinearProbe with concept-specific data
preparation, making it easy to test whether a model represents a specific
concept (e.g., part-of-speech, sentiment, factual knowledge) at a given layer.

Reference:
    "Linear Representations of Sentiment in Large Language Models" (Tigges et al., 2023)
    "Language Models Represent Space and Time" (Gurnee & Tegmark, 2024)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.probing.linear_probe import LinearProbe
from mech_interp.probing.nonlinear_probe import NonlinearProbe


@dataclass
class ProbeResult:
    """Results from a concept probing experiment."""
    concept_name: str
    layer: int
    linear_accuracy: float
    linear_val_accuracy: float
    nonlinear_accuracy: float = 0.0
    nonlinear_val_accuracy: float = 0.0
    selectivity: float = 0.0  # Accuracy - control accuracy

    @property
    def is_linearly_represented(self) -> bool:
        """Whether the concept appears to be linearly represented."""
        return self.linear_val_accuracy > 0.7


class ConceptProbe:
    """Probe for a specific concept across model layers.

    Given a concept labeling function and a model, trains probes at each
    layer to determine where and how the concept is represented.

    Example:
        # Define a concept: is the token a noun?
        def is_noun(token_ids, positions):
            # Returns binary labels
            return labels

        probe = ConceptProbe(model, concept_fn=is_noun, concept_name="noun")
        results = probe.probe_all_layers(dataset)
    """

    def __init__(
        self,
        model,
        concept_fn: Callable[[Tensor, List[int]], Tensor],
        concept_name: str = "concept",
        n_classes: int = 2,
    ) -> None:
        """
        Args:
            model: HookedTransformer model.
            concept_fn: Function that takes (token_ids, positions) and returns
                       (n_samples,) integer class labels.
            concept_name: Human-readable name for the concept.
            n_classes: Number of distinct concept classes.
        """
        self.model = model
        self.concept_fn = concept_fn
        self.concept_name = concept_name
        self.n_classes = n_classes

    def _collect_activations_and_labels(
        self,
        tokens: Tensor,
        positions: List[int],
        layer: int,
    ) -> Tuple[Tensor, Tensor]:
        """Collect activations at specific positions and generate labels.

        Args:
            tokens: (batch, seq_len) input tokens.
            positions: Token positions to probe.
            layer: Layer to extract activations from.

        Returns:
            Tuple of (activations, labels).
        """
        hook_name = f"blocks.{layer}.hook_resid_post"
        _, cache = self.model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )

        activations = cache[hook_name]
        # Extract at specific positions
        pos_tensor = torch.tensor(positions, device=activations.device)
        selected_acts = activations[:, pos_tensor].reshape(-1, activations.size(-1))

        labels = self.concept_fn(tokens, positions)
        return selected_acts, labels

    def probe_layer(
        self,
        tokens: Tensor,
        positions: List[int],
        layer: int,
        epochs: int = 50,
        use_nonlinear: bool = True,
    ) -> ProbeResult:
        """Train and evaluate probes at a specific layer.

        Args:
            tokens: (batch, seq_len) input tokens.
            positions: Token positions to probe.
            layer: Layer index to probe.
            epochs: Training epochs for the probe.
            use_nonlinear: Whether to also train a non-linear probe.

        Returns:
            ProbeResult with accuracy metrics.
        """
        activations, labels = self._collect_activations_and_labels(tokens, positions, layer)
        d_model = activations.size(-1)

        # Linear probe
        linear_probe = LinearProbe(d_model, self.n_classes).to(activations.device)
        linear_metrics = linear_probe.train_probe(activations, labels, epochs=epochs)

        result = ProbeResult(
            concept_name=self.concept_name,
            layer=layer,
            linear_accuracy=linear_metrics["train_accuracy"],
            linear_val_accuracy=linear_metrics["val_accuracy"],
        )

        # Non-linear probe for comparison
        if use_nonlinear:
            nl_probe = NonlinearProbe(d_model, d_model // 2, self.n_classes).to(activations.device)
            nl_metrics = nl_probe.train_probe(activations, labels, epochs=epochs)
            result.nonlinear_accuracy = nl_metrics["train_accuracy"]
            result.nonlinear_val_accuracy = nl_metrics["val_accuracy"]

        return result

    def probe_all_layers(
        self,
        tokens: Tensor,
        positions: List[int],
        epochs: int = 50,
    ) -> List[ProbeResult]:
        """Probe the concept at every layer.

        Args:
            tokens: (batch, seq_len) input tokens.
            positions: Token positions to probe.
            epochs: Training epochs per layer.

        Returns:
            List of ProbeResult, one per layer.
        """
        results = []
        n_layers = self.model.cfg.n_layers
        for layer in range(n_layers):
            result = self.probe_layer(tokens, positions, layer, epochs=epochs)
            results.append(result)
        return results
