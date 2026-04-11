"""Alpha decay detection via feature importance drift.

A trading strategy has "alpha" when it systematically predicts future
returns. Alpha *decays* as the market learns to price in the signal,
or as the underlying causal mechanism changes. Detecting alpha decay
early is crucial for shutting down strategies before they lose money.

This module uses mechanistic interpretability: track the distribution
of feature attributions (or SAE feature firing rates) over time. When
the distribution shifts significantly from the training-time baseline,
the model is relying on different signals, which usually precedes
alpha decay.

Key metric: KL divergence between rolling feature-attribution
distributions. A sharp increase is a warning sign.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class AlphaDecayReport:
    """Report on alpha decay monitoring.

    Attributes:
        baseline_distribution: Reference feature importance distribution.
        current_distribution: Current period's distribution.
        kl_divergence: KL(current || baseline).
        drift_detected: Whether drift exceeds threshold.
        importance_delta: Per-feature change in importance.
    """

    baseline_distribution: Tensor
    current_distribution: Tensor
    kl_divergence: float
    drift_detected: bool
    importance_delta: Tensor


class AlphaDecayDetector:
    """Monitor a trading model for alpha decay via feature importance drift.

    Args:
        model: Trading model to monitor.
        attribution_fn: Callable producing per-feature importance for
            a batch, e.g. integrated gradients or SAE feature activations.
            Signature: (model, x) -> (n_features,) tensor.
        drift_threshold: KL divergence threshold for triggering an alarm.
    """

    def __init__(
        self,
        model: nn.Module,
        attribution_fn: Callable[[nn.Module, Tensor], Tensor],
        drift_threshold: float = 0.3,
    ) -> None:
        self.model = model
        self.attribution_fn = attribution_fn
        self.drift_threshold = drift_threshold
        self.baseline: Optional[Tensor] = None

    def set_baseline(self, x_baseline: Tensor) -> None:
        """Fit the baseline feature importance distribution.

        Args:
            x_baseline: (n, d) reference (training-time) inputs.
        """
        imp = self.attribution_fn(self.model, x_baseline).abs()
        imp = imp / (imp.sum() + 1e-8)
        self.baseline = imp.detach()

    def monitor(self, x_current: Tensor) -> AlphaDecayReport:
        """Check for drift on a new batch.

        Args:
            x_current: (n, d) current-period inputs.

        Returns:
            AlphaDecayReport.
        """
        if self.baseline is None:
            raise RuntimeError("Must set_baseline() before monitor()")

        current = self.attribution_fn(self.model, x_current).abs()
        current = current / (current.sum() + 1e-8)

        kl = (
            current * (current / (self.baseline + 1e-10) + 1e-10).log()
        ).sum().item()
        drift = kl > self.drift_threshold

        return AlphaDecayReport(
            baseline_distribution=self.baseline.clone(),
            current_distribution=current.detach(),
            kl_divergence=float(kl),
            drift_detected=drift,
            importance_delta=(current - self.baseline).detach(),
        )

    def track(
        self,
        windows: List[Tensor],
    ) -> List[AlphaDecayReport]:
        """Track alpha decay across a sequence of windows.

        Args:
            windows: List of input batches representing time periods.

        Returns:
            List of AlphaDecayReports, one per window.
        """
        if self.baseline is None:
            self.set_baseline(windows[0])
        return [self.monitor(w) for w in windows[1:]]
