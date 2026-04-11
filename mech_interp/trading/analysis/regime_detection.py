"""Regime detection via circuit activation patterns.

A trading NN that has learned regime-specific behavior will have
distinct internal activation patterns in each regime. Instead of
inferring the regime from externally-observed statistics (which may
be noisy), we can detect it from the model's own internal state.

The procedure:
1. Cache hidden activations for inputs from known regimes
2. Fit a small classifier on these activations -> regime labels
3. At inference time, use the classifier as a regime probe

If the model's hidden state clusters cleanly by regime, the classifier
will have high accuracy, confirming that the NN has internalized the
regime structure. This is the trading-specific analog of world-model
probing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class RegimeReport:
    """Report on regime detection.

    Attributes:
        accuracy: Regime classifier accuracy.
        n_regimes: Number of regimes.
        per_regime_accuracy: Accuracy broken down by regime.
        confusion_matrix: Confusion matrix of regime predictions.
    """

    accuracy: float
    n_regimes: int
    per_regime_accuracy: Dict[int, float]
    confusion_matrix: Tensor


class RegimeDetector:
    """Regime detector built on top of model internal activations.

    Args:
        model: The trading model to probe.
        hidden_extractor: Callable (model, x) -> (n, hidden_dim) that
            returns the hidden activations used for detection.
        n_regimes: Number of regimes to distinguish.
    """

    def __init__(
        self,
        model: nn.Module,
        hidden_extractor: Callable[[nn.Module, Tensor], Tensor],
        n_regimes: int,
    ) -> None:
        self.model = model
        self.hidden_extractor = hidden_extractor
        self.n_regimes = n_regimes
        self.classifier: Optional[nn.Module] = None

    def fit(
        self,
        x: Tensor,
        regime_labels: Tensor,
        lr: float = 1e-2,
        epochs: int = 50,
    ) -> None:
        """Train the regime classifier on known labels.

        Args:
            x: (n, input_size) inputs.
            regime_labels: (n,) integer regime labels.
            lr: Learning rate.
            epochs: Training epochs.
        """
        hidden = self.hidden_extractor(self.model, x).detach()
        d_hidden = hidden.size(-1)
        self.classifier = nn.Linear(d_hidden, self.n_regimes)
        optimizer = torch.optim.Adam(self.classifier.parameters(), lr=lr)

        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self.classifier(hidden)
            loss = F.cross_entropy(logits, regime_labels)
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict(self, x: Tensor) -> Tensor:
        """Predict regime labels for new inputs."""
        if self.classifier is None:
            raise RuntimeError("Must fit() before predict()")
        hidden = self.hidden_extractor(self.model, x)
        return self.classifier(hidden).argmax(dim=-1)

    @torch.no_grad()
    def evaluate(
        self,
        x: Tensor,
        regime_labels: Tensor,
    ) -> RegimeReport:
        """Evaluate the regime classifier.

        Args:
            x: Inputs.
            regime_labels: True regime labels.

        Returns:
            RegimeReport with accuracy and confusion matrix.
        """
        preds = self.predict(x)
        accuracy = (preds == regime_labels).float().mean().item()

        # Confusion matrix
        conf = torch.zeros(self.n_regimes, self.n_regimes, dtype=torch.long)
        for r in range(self.n_regimes):
            for c in range(self.n_regimes):
                conf[r, c] = ((regime_labels == r) & (preds == c)).sum()

        per_regime = {}
        for r in range(self.n_regimes):
            total = (regime_labels == r).sum().item()
            if total > 0:
                per_regime[r] = conf[r, r].item() / total
            else:
                per_regime[r] = 0.0

        return RegimeReport(
            accuracy=accuracy,
            n_regimes=self.n_regimes,
            per_regime_accuracy=per_regime,
            confusion_matrix=conf,
        )
