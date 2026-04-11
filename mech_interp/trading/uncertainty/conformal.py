"""Conformal prediction and Adaptive Conformal Inference for trading.

Conformal prediction provides *distribution-free* finite-sample
coverage guarantees for any regression or classification model. Given
a base predictor and a calibration set of residuals, you can construct
prediction intervals that are guaranteed to cover the true value with
probability 1 - alpha, regardless of the underlying distribution or
model quality.

For trading, conformal prediction is critical because:
1. You get honest uncertainty estimates even when the base model is
   miscalibrated or misspecified.
2. The guarantee holds under exchangeability --- close enough in many
   cases to be useful.
3. Under non-stationarity (distribution shift), Adaptive Conformal
   Inference (ACI) adjusts the significance level online to maintain
   coverage.

This module implements:
- **Split conformal prediction**: standard symmetric intervals.
- **Adaptive Conformal Inference (ACI)**: online update rule that
  adjusts alpha based on miscoverage.

References:
    Shafer & Vovk, "A Tutorial on Conformal Prediction" (JMLR 2008)
    Gibbs & Candes, "Adaptive Conformal Inference Under Distribution
    Shift" (NeurIPS 2021) - https://arxiv.org/abs/2106.00170
    Angelopoulos & Bates, "A Gentle Introduction to Conformal
    Prediction" (2021)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class ConformalInterval:
    """A conformal prediction interval.

    Attributes:
        lower: Lower bound of the interval.
        upper: Upper bound of the interval.
        alpha: Significance level (1 - coverage).
        point_prediction: Base model prediction.
    """

    lower: Tensor
    upper: Tensor
    alpha: float
    point_prediction: Optional[Tensor] = None


class ConformalPrediction:
    """Split conformal prediction with symmetric intervals.

    Given a fitted base model and a held-out calibration set, computes
    residuals and builds (1 - alpha) coverage intervals around future
    predictions.

    Args:
        alpha: Target miscoverage level (e.g., 0.1 for 90% coverage).
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.quantile: Optional[float] = None

    def calibrate(
        self,
        predictions: Tensor,
        targets: Tensor,
    ) -> None:
        """Fit the conformity threshold from a calibration set.

        Args:
            predictions: (n_cal,) calibration predictions.
            targets: (n_cal,) calibration targets.
        """
        residuals = (predictions - targets).abs()
        n = residuals.size(0)
        # Finite-sample-corrected quantile
        q_level = min(1.0, (1.0 - self.alpha) * (n + 1) / n)
        self.quantile = float(torch.quantile(residuals, q_level).item())

    def predict_interval(
        self, predictions: Tensor,
    ) -> ConformalInterval:
        """Build a conformal interval around a new prediction.

        Args:
            predictions: (n,) new predictions.

        Returns:
            ConformalInterval with lower and upper bounds.
        """
        if self.quantile is None:
            raise RuntimeError("Must call calibrate() before predict_interval()")
        q = self.quantile
        return ConformalInterval(
            lower=predictions - q,
            upper=predictions + q,
            alpha=self.alpha,
            point_prediction=predictions,
        )

    def coverage(
        self,
        predictions: Tensor,
        targets: Tensor,
    ) -> float:
        """Empirical coverage of the interval on a test set.

        Args:
            predictions: (n,) test predictions.
            targets: (n,) test targets.

        Returns:
            Fraction of targets inside the conformal interval.
        """
        interval = self.predict_interval(predictions)
        inside = (
            (targets >= interval.lower) & (targets <= interval.upper)
        ).float()
        return inside.mean().item()


class AdaptiveConformalInference:
    """Adaptive Conformal Inference for non-stationary series.

    Maintains an online estimate of the effective alpha so that the
    empirical coverage tracks the target. This is essential for
    trading where the distribution drifts and the static conformal
    quantile would become miscalibrated.

    Update rule (Gibbs & Candes 2021):
        alpha_{t+1} = alpha_t + gamma * (1[y_t not in I_t] - target_alpha)

    Args:
        target_alpha: Desired miscoverage level.
        gamma: Learning rate of the online update.
        window_size: Rolling window for residual storage.
    """

    def __init__(
        self,
        target_alpha: float = 0.1,
        gamma: float = 0.05,
        window_size: int = 200,
    ) -> None:
        self.target_alpha = target_alpha
        self.alpha_t = target_alpha
        self.gamma = gamma
        self.window_size = window_size
        self.residual_buffer: List[float] = []
        self.coverage_log: List[float] = []
        self.alpha_log: List[float] = []

    def _current_quantile(self) -> float:
        """Compute the current conformal quantile from the buffer."""
        if not self.residual_buffer:
            return 0.0
        residuals = torch.tensor(self.residual_buffer)
        n = residuals.size(0)
        q_level = min(1.0, (1.0 - self.alpha_t) * (n + 1) / n)
        q_level = max(0.0, q_level)
        return float(torch.quantile(residuals, q_level).item())

    def predict_interval(
        self, prediction: float,
    ) -> Tuple[float, float]:
        """Return the current (lower, upper) interval bounds."""
        q = self._current_quantile()
        return prediction - q, prediction + q

    def observe(
        self, prediction: float, target: float,
    ) -> Tuple[float, float]:
        """Observe a new (prediction, target) pair and update alpha.

        Args:
            prediction: Predicted value.
            target: Observed value.

        Returns:
            Tuple of (lower, upper) interval used at this step.
        """
        lower, upper = self.predict_interval(prediction)
        miscovered = float(not (lower <= target <= upper))

        # Update alpha online
        self.alpha_t = self.alpha_t + self.gamma * (
            miscovered - self.target_alpha
        )
        self.alpha_t = max(min(self.alpha_t, 0.99), 0.01)

        # Update buffer
        self.residual_buffer.append(abs(prediction - target))
        if len(self.residual_buffer) > self.window_size:
            self.residual_buffer.pop(0)

        # Record coverage
        self.alpha_log.append(self.alpha_t)
        self.coverage_log.append(1.0 - miscovered)

        return lower, upper

    def rolling_coverage(self, window: int = 50) -> float:
        """Empirical coverage in the last `window` observations."""
        if not self.coverage_log:
            return 0.0
        recent = self.coverage_log[-window:]
        return sum(recent) / len(recent)
