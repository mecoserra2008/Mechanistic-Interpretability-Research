"""World model probing: do models learn an internal state representation?

Motivated by the Othello-GPT experiments (Li et al. ICLR 2023, Nanda et
al.), this module provides tools for probing whether a model has
learned a coherent world model - an internal representation of an
abstract state (like a game board or physical world) that it uses to
make predictions.

Procedure:
1. Train a (linear or nonlinear) probe to predict the true world state
   from hidden activations at each layer.
2. Measure probe accuracy across layers to see *where* the state lives.
3. Perform a *causal* test: patch the probe's output (intervene on the
   world state representation) and verify that the model's predictions
   change as expected.

This is the fundamental test for "does the model have a genuine world
model, or is it just surface-level pattern matching?"

References:
    Li et al., "Emergent World Representations: Exploring a Sequence
    Model Trained on a Synthetic Task" (ICLR 2023) - Othello-GPT
    Nanda et al., "Emergent Linear Representations in World Models of
    Self-Supervised Sequence Models" (2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.probing.linear_probe import LinearProbe


@dataclass
class WorldModelReport:
    """Report from world-model probing.

    Attributes:
        layer_accuracies: Probe accuracy at each layer.
        best_layer: Layer with highest probe accuracy.
        best_accuracy: Accuracy at the best layer.
        linearity_scores: How linearly decodable the state is per layer.
        causal_effect: Effect size of intervening on the world state.
    """

    layer_accuracies: Dict[int, float]
    best_layer: int = -1
    best_accuracy: float = 0.0
    linearity_scores: Dict[int, float] = field(default_factory=dict)
    causal_effect: float = 0.0


class WorldModelProbe:
    """Probe a model for an internal world state representation.

    Args:
        model: HookedTransformer under investigation.
        probe_layer: Optional fixed layer for probing. If None, sweeps
            all layers.
    """

    def __init__(
        self,
        model: HookedTransformer,
        probe_layer: Optional[int] = None,
    ) -> None:
        self.model = model
        self.probe_layer = probe_layer
        self.trained_probes: Dict[int, LinearProbe] = {}

    def train_layer_probes(
        self,
        tokens: Tensor,
        state_labels: Tensor,
        n_classes: int,
        epochs: int = 50,
    ) -> WorldModelReport:
        """Train a linear probe at every layer and measure accuracy.

        Args:
            tokens: (batch, seq_len) input tokens.
            state_labels: (batch, seq_len) or (batch,) integer labels
                representing the ground-truth world state.
            n_classes: Number of distinct world states.
            epochs: Training epochs per probe.

        Returns:
            WorldModelReport with per-layer accuracies.
        """
        with torch.no_grad():
            _, cache = self.model.run_with_cache(tokens)

        layer_accs: Dict[int, float] = {}
        linearity: Dict[int, float] = {}

        n_layers = self.model.cfg.n_layers
        layers_to_test = (
            [self.probe_layer] if self.probe_layer is not None
            else list(range(n_layers))
        )

        for layer in layers_to_test:
            hook_name = f"blocks.{layer}.hook_resid_post"
            if hook_name not in cache:
                continue
            activations = cache[hook_name]  # (batch, seq, d_model)
            d_model = activations.size(-1)

            # Flatten activations and labels
            if activations.dim() == 3:
                acts_flat = activations.reshape(-1, d_model)
                if state_labels.dim() == 2:
                    labels_flat = state_labels.reshape(-1)
                else:
                    labels_flat = state_labels.unsqueeze(1).expand(
                        -1, activations.size(1)
                    ).reshape(-1)
            else:
                acts_flat = activations
                labels_flat = state_labels

            probe = LinearProbe(d_model=d_model, n_classes=n_classes)
            metrics = probe.train_probe(
                acts_flat.detach(),
                labels_flat,
                epochs=epochs,
                verbose=False,
            )
            layer_accs[layer] = metrics["val_accuracy"]
            self.trained_probes[layer] = probe

            # Simple linearity proxy: compare linear probe accuracy to
            # a trivial baseline (majority class)
            baseline = self._majority_baseline(labels_flat, n_classes)
            linearity[layer] = max(metrics["val_accuracy"] - baseline, 0.0)

        best_layer = -1
        best_acc = 0.0
        if layer_accs:
            best_layer = max(layer_accs, key=layer_accs.get)
            best_acc = layer_accs[best_layer]

        return WorldModelReport(
            layer_accuracies=layer_accs,
            best_layer=best_layer,
            best_accuracy=best_acc,
            linearity_scores=linearity,
        )

    @torch.no_grad()
    def causal_intervention(
        self,
        tokens: Tensor,
        layer: int,
        target_state: Tensor,
        metric_fn: Callable[[Tensor], Tensor],
    ) -> float:
        """Intervene on the world state representation and measure effect.

        Uses the trained probe's weight matrix to project activations
        onto the world-state subspace, then replaces the projected
        component with one that predicts the target state.

        Args:
            tokens: (batch, seq_len) input tokens.
            layer: Layer where to intervene.
            target_state: (n_classes,) one-hot target world state.
            metric_fn: Metric to measure intervention effect.

        Returns:
            Absolute metric change after intervention.
        """
        if layer not in self.trained_probes:
            raise ValueError(f"No trained probe at layer {layer}")
        probe = self.trained_probes[layer]

        hook_name = f"blocks.{layer}.hook_resid_post"

        baseline = metric_fn(self.model(tokens)).item()

        # Compute the direction in activation space that would increase
        # the probability of the target state
        W = probe.linear.weight.data  # (n_classes, d_model)
        target_state = target_state.to(W.device).float()
        direction = target_state @ W  # (d_model,)
        direction = direction / (direction.norm() + 1e-8)

        def intervene(activation: Tensor, hook: HookPoint) -> Tensor:
            return activation + 5.0 * direction.to(activation.device).to(
                activation.dtype,
            )

        intervened_logits = self.model.run_with_hooks(
            tokens, fwd_hooks=[(hook_name, intervene)],
        )
        intervened = metric_fn(intervened_logits).item()
        return abs(intervened - baseline)

    def _majority_baseline(
        self, labels: Tensor, n_classes: int,
    ) -> float:
        """Compute the majority-class accuracy baseline."""
        counts = torch.bincount(labels, minlength=n_classes)
        return (counts.max() / labels.numel()).item()
