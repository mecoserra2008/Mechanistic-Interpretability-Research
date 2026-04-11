"""Grokking analysis: detecting phase transitions in training.

Grokking is the phenomenon where a model's test accuracy suddenly jumps
from near-random to near-perfect long after training accuracy has
saturated. Nanda et al. (ICLR 2023) showed that grokking on modular
arithmetic corresponds to an internal phase transition from a
memorized lookup table to a learned generalization circuit (specifically,
a trigonometric "Fourier multiplication" algorithm).

This module provides tools for:
1. Detecting grokking events from loss curves
2. Measuring "progress" toward a learned algorithm via internal metrics
3. Classifying training epochs into phases (memorization / transition / generalization)

Reference:
    Nanda et al., "Progress measures for grokking via mechanistic
    interpretability" (ICLR 2023) - https://arxiv.org/abs/2301.05217
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class GrokkingReport:
    """Report on grokking detection and phase analysis.

    Attributes:
        has_grokked: Whether a grokking event was detected.
        grok_step: Training step where grokking begins (or -1).
        memorization_end: Step where memorization phase ends.
        generalization_start: Step where test accuracy starts rising.
        phase_labels: Per-step phase labels.
        train_acc: Training accuracy curve.
        test_acc: Test accuracy curve.
    """

    has_grokked: bool
    grok_step: int = -1
    memorization_end: int = -1
    generalization_start: int = -1
    phase_labels: List[str] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    test_acc: List[float] = field(default_factory=list)


class GrokkingAnalyzer:
    """Analyze training curves and internals for grokking phenomena.

    Args:
        memorization_threshold: Train accuracy above which we consider
            the model to have memorized.
        generalization_threshold: Test accuracy above which we consider
            the model to have generalized.
        min_gap: Minimum steps between memorization and generalization
            to qualify as grokking.
    """

    def __init__(
        self,
        memorization_threshold: float = 0.99,
        generalization_threshold: float = 0.9,
        min_gap: int = 100,
    ) -> None:
        self.mem_thresh = memorization_threshold
        self.gen_thresh = generalization_threshold
        self.min_gap = min_gap

    def analyze_curves(
        self,
        train_acc: List[float],
        test_acc: List[float],
    ) -> GrokkingReport:
        """Detect grokking from train/test accuracy curves.

        Args:
            train_acc: Training accuracy per step.
            test_acc: Test accuracy per step (same length).

        Returns:
            GrokkingReport with phase analysis.
        """
        if len(train_acc) != len(test_acc):
            raise ValueError("train_acc and test_acc must have same length")

        n = len(train_acc)
        if n == 0:
            return GrokkingReport(has_grokked=False)

        # Find memorization step (train_acc crosses threshold)
        memorization_end = -1
        for i, acc in enumerate(train_acc):
            if acc >= self.mem_thresh:
                memorization_end = i
                break

        # Find generalization step (test_acc crosses threshold)
        generalization_start = -1
        for i, acc in enumerate(test_acc):
            if acc >= self.gen_thresh:
                generalization_start = i
                break

        has_grokked = (
            memorization_end >= 0
            and generalization_start >= 0
            and (generalization_start - memorization_end) >= self.min_gap
        )

        grok_step = generalization_start if has_grokked else -1

        # Label each step with a phase
        labels = []
        for i in range(n):
            if memorization_end < 0 or i < memorization_end:
                labels.append("learning")
            elif generalization_start < 0 or i < generalization_start:
                labels.append("memorization")
            else:
                labels.append("generalized")

        return GrokkingReport(
            has_grokked=has_grokked,
            grok_step=grok_step,
            memorization_end=memorization_end,
            generalization_start=generalization_start,
            phase_labels=labels,
            train_acc=list(train_acc),
            test_acc=list(test_acc),
        )

    def compute_progress_measure(
        self,
        weights_per_step: List[Tensor],
        target_weights: Tensor,
    ) -> List[float]:
        """Compute a progress measure toward target weights.

        Given a reference set of "target" weights (e.g., learned by
        a fully grokked model), measure how close each training step's
        weights are to the target.

        Args:
            weights_per_step: List of weight tensors per training step.
            target_weights: Reference target weights of the same shape.

        Returns:
            List of cosine similarities between each step and target.
        """
        target_flat = target_weights.flatten()
        target_flat = target_flat / (target_flat.norm() + 1e-8)
        progress = []
        for w in weights_per_step:
            w_flat = w.flatten()
            w_flat = w_flat / (w_flat.norm() + 1e-8)
            cos_sim = (w_flat * target_flat).sum().item()
            progress.append(cos_sim)
        return progress

    def detect_phase_transitions(
        self,
        metric_curve: List[float],
        smoothing_window: int = 5,
        sensitivity: float = 3.0,
    ) -> List[int]:
        """Detect phase-transition points in a metric curve.

        A phase transition is identified by a large derivative in the
        smoothed metric curve (more than `sensitivity` standard
        deviations above the mean derivative).

        Args:
            metric_curve: Time series of a metric (loss, accuracy, etc.).
            smoothing_window: Window for moving average.
            sensitivity: Threshold for classification.

        Returns:
            List of step indices where transitions occur.
        """
        n = len(metric_curve)
        if n < 2 * smoothing_window + 2:
            return []

        # Simple moving average smoothing
        smoothed = []
        for i in range(n):
            lo = max(0, i - smoothing_window)
            hi = min(n, i + smoothing_window + 1)
            smoothed.append(sum(metric_curve[lo:hi]) / (hi - lo))

        # Compute first differences
        diffs = [smoothed[i + 1] - smoothed[i] for i in range(n - 1)]
        diffs_tensor = torch.tensor(diffs)
        mean = diffs_tensor.mean().item()
        std = diffs_tensor.std().item() + 1e-8

        transitions = []
        for i, d in enumerate(diffs):
            if abs(d - mean) > sensitivity * std:
                transitions.append(i + 1)
        return transitions
