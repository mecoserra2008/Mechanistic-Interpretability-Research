"""Calibration diagnostics: Expected Calibration Error and reliability.

A well-calibrated probabilistic model has predicted confidence that
matches empirical accuracy: 90% confident predictions should be
correct 90% of the time. For trading, calibration matters because
you size positions based on model confidence.

Metrics:
- **Expected Calibration Error (ECE)**: weighted average gap between
  confidence and accuracy across bins.
- **Reliability diagram**: per-bin (confidence, accuracy) pairs.

Reference:
    Guo et al., "On Calibration of Modern Neural Networks" (ICML 2017)
    https://arxiv.org/abs/1706.04599
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import torch
from torch import Tensor


@dataclass
class CalibrationReport:
    """Report from calibration analysis.

    Attributes:
        ece: Expected calibration error.
        bin_edges: Confidence bin edges.
        bin_confidences: Mean confidence per bin.
        bin_accuracies: Mean accuracy per bin.
        bin_counts: Number of samples per bin.
    """

    ece: float
    bin_edges: List[float]
    bin_confidences: List[float]
    bin_accuracies: List[float]
    bin_counts: List[int]


def expected_calibration_error(
    confidences: Tensor,
    accuracies: Tensor,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error.

    Args:
        confidences: (n,) predicted confidence values in [0, 1].
        accuracies: (n,) binary correctness indicators.
        n_bins: Number of confidence bins.

    Returns:
        Scalar ECE.
    """
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = confidences.size(0)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i].item(), bin_boundaries[i + 1].item()
        in_bin = ((confidences > lo) & (confidences <= hi))
        if not in_bin.any():
            continue
        bin_size = in_bin.sum().item()
        avg_conf = confidences[in_bin].mean().item()
        avg_acc = accuracies[in_bin].float().mean().item()
        ece += (bin_size / n) * abs(avg_conf - avg_acc)
    return ece


def reliability_diagram(
    confidences: Tensor,
    accuracies: Tensor,
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute a reliability diagram for plotting / inspection.

    Args:
        confidences: (n,) predicted confidences.
        accuracies: (n,) binary correctness indicators.
        n_bins: Number of bins.

    Returns:
        CalibrationReport with bin statistics.
    """
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    edges = bin_boundaries.tolist()
    confs: List[float] = []
    accs: List[float] = []
    counts: List[int] = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i].item(), bin_boundaries[i + 1].item()
        in_bin = ((confidences > lo) & (confidences <= hi))
        if in_bin.any():
            confs.append(confidences[in_bin].mean().item())
            accs.append(accuracies[in_bin].float().mean().item())
            counts.append(int(in_bin.sum().item()))
        else:
            confs.append(0.0)
            accs.append(0.0)
            counts.append(0)

    ece = expected_calibration_error(confidences, accuracies, n_bins)
    return CalibrationReport(
        ece=ece,
        bin_edges=edges,
        bin_confidences=confs,
        bin_accuracies=accs,
        bin_counts=counts,
    )
