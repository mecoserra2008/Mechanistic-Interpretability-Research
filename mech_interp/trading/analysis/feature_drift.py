"""Feature drift detection via statistical monitoring.

When the distribution of input features shifts, the model's predictions
become unreliable. Detecting this drift early allows you to:
- Retrain the model
- Widen conformal intervals
- Reduce position sizes
- Halt the strategy

This module provides multiple drift detectors:
- **KL divergence** between feature distributions
- **Population Stability Index (PSI)** - bin-based drift metric
- **Maximum Mean Discrepancy (MMD)** - kernel-based drift detection
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class DriftReport:
    """Multi-metric feature drift report.

    Attributes:
        kl_divergence: KL divergence per feature dimension.
        psi: Population Stability Index per dimension.
        mmd: Kernel-based Maximum Mean Discrepancy.
        drifted_features: Indices of features with significant drift.
        max_drift: Maximum drift score.
    """

    kl_divergence: Tensor
    psi: Tensor
    mmd: float
    drifted_features: List[int]
    max_drift: float


class FeatureDriftMonitor:
    """Monitor feature drift between a reference and new distributions.

    Args:
        n_bins: Number of bins for discretization-based metrics.
        drift_threshold: PSI threshold for a feature to be marked.
    """

    def __init__(
        self,
        n_bins: int = 20,
        drift_threshold: float = 0.2,
    ) -> None:
        self.n_bins = n_bins
        self.drift_threshold = drift_threshold
        self.bin_edges: Optional[List[Tensor]] = None
        self.reference_dist: Optional[Tensor] = None

    def fit(self, x_reference: Tensor) -> None:
        """Compute reference distributions.

        Args:
            x_reference: (n, d) reference data.
        """
        d = x_reference.size(-1)
        self.bin_edges = []
        ref_dists = torch.zeros(d, self.n_bins)
        for i in range(d):
            col = x_reference[:, i]
            lo = col.min().item()
            hi = col.max().item()
            if hi - lo < 1e-8:
                hi = lo + 1e-6
            edges = torch.linspace(lo, hi, self.n_bins + 1)
            hist = torch.histc(col, bins=self.n_bins, min=lo, max=hi)
            hist = hist / (hist.sum() + 1e-8)
            self.bin_edges.append(edges)
            ref_dists[i] = hist
        self.reference_dist = ref_dists

    def check(self, x_new: Tensor) -> DriftReport:
        """Check for drift on new data.

        Args:
            x_new: (n, d) new data.

        Returns:
            DriftReport with per-feature and overall drift metrics.
        """
        if self.reference_dist is None or self.bin_edges is None:
            raise RuntimeError("Must fit() before check()")

        d = x_new.size(-1)
        kl = torch.zeros(d)
        psi = torch.zeros(d)

        for i in range(d):
            col = x_new[:, i]
            edges = self.bin_edges[i]
            lo = edges[0].item()
            hi = edges[-1].item()
            new_hist = torch.histc(col, bins=self.n_bins, min=lo, max=hi)
            new_dist = new_hist / (new_hist.sum() + 1e-8)

            ref = self.reference_dist[i] + 1e-8
            new = new_dist + 1e-8

            kl[i] = (new * (new / ref).log()).sum()
            psi[i] = ((new - ref) * (new / ref).log()).sum()

        # Maximum Mean Discrepancy (linear kernel on subsamples)
        mmd = self._compute_mmd(x_new)

        drifted = (psi > self.drift_threshold).nonzero(as_tuple=False).squeeze(-1).tolist()
        max_drift = psi.max().item()

        return DriftReport(
            kl_divergence=kl,
            psi=psi,
            mmd=mmd,
            drifted_features=drifted if isinstance(drifted, list) else [drifted],
            max_drift=float(max_drift),
        )

    def _compute_mmd(self, x_new: Tensor) -> float:
        """Simple linear-kernel MMD between reference mean and new mean."""
        # This is a minimal proxy; full MMD uses kernel evaluations.
        # We return the L2 distance between mean feature vectors.
        if self.reference_dist is None:
            return 0.0
        ref_mean_per_feature = torch.zeros(x_new.size(-1))
        for i in range(x_new.size(-1)):
            edges = self.bin_edges[i]
            centers = (edges[:-1] + edges[1:]) / 2
            ref_mean_per_feature[i] = (centers * self.reference_dist[i]).sum()

        new_mean = x_new.mean(dim=0)
        return (ref_mean_per_feature - new_mean).norm().item()
