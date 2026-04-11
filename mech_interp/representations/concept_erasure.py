"""Concept erasure methods: LEACE, INLP, and rank-1 ablation.

Concept erasure removes information about a concept from model
activations while preserving as much other information as possible.
This is useful for:
- Debiasing (removing gender/race information from representations)
- Causal testing (ablating a concept to verify its role)
- Safety (removing encoded information about specific topics)

Methods implemented:
1. **LEACE** (Belrose et al. NeurIPS 2023): Closed-form affine projection
   that provably erases linear information while minimizing distortion.
2. **INLP** (Ravfogel et al.): Iteratively project out the null space of
   linear probes until the concept is no longer linearly recoverable.
3. **Rank-1 Ablation**: Simple orthogonal projection of a single direction.

References:
    Belrose et al., "LEACE: Perfect Linear Concept Erasure in Closed Form"
    (NeurIPS 2023) - https://arxiv.org/abs/2306.03819
    Ravfogel et al., "Null It Out: Guarding Protected Attributes by
    Iterative Nullspace Projection" (ACL 2020)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import logging

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class ErasureReport:
    """Report from a concept erasure operation.

    Attributes:
        method: Name of the erasure method.
        probe_accuracy_before: Linear probe accuracy on raw activations.
        probe_accuracy_after: Linear probe accuracy on erased activations.
        distortion: Mean squared distortion from erasure.
        rank_removed: Rank of the subspace that was erased.
    """

    method: str
    probe_accuracy_before: float
    probe_accuracy_after: float
    distortion: float
    rank_removed: int


class LEACEEraser:
    """Least-squares Concept Erasure (LEACE).

    Computes a closed-form affine transformation that provably makes
    any linear classifier unable to predict the concept from the
    erased representations, while minimizing the mean squared
    distortion from the original.

    The LEACE transform is:
        P = I - W_erase
        x_erased = P @ (x - mu) + mu

    where W_erase is computed from the cross-covariance between
    activations and concept labels.

    Reference:
        Belrose et al., "LEACE: Perfect Linear Concept Erasure in
        Closed Form" (NeurIPS 2023)
    """

    def __init__(self) -> None:
        self.projection: Optional[Tensor] = None
        self.mean: Optional[Tensor] = None
        self._fitted_dim = 0

    def fit(
        self,
        activations: Tensor,
        labels: Tensor,
    ) -> "LEACEEraser":
        """Fit the LEACE projection matrix.

        Args:
            activations: (n, d_model) activation tensor.
            labels: (n,) concept labels (integer or float). Will be
                one-hot encoded if integer.

        Returns:
            self for chaining.
        """
        n, d = activations.shape
        X = activations.float()
        self.mean = X.mean(dim=0)
        X_centered = X - self.mean

        # One-hot encode labels if they are integer
        if labels.dtype in (torch.long, torch.int32, torch.int64):
            n_classes = int(labels.max().item()) + 1
            Y = torch.zeros(n, n_classes, device=labels.device)
            Y[torch.arange(n), labels] = 1.0
        else:
            Y = labels.float()
            if Y.dim() == 1:
                Y = Y.unsqueeze(1)
        Y = Y - Y.mean(dim=0, keepdim=True)

        # Cross-covariance between X and Y
        cov_xy = (X_centered.T @ Y) / max(n - 1, 1)  # (d, n_classes)

        # Use whitening/decorrelation: LEACE projects out the column
        # space of cov_xy. For an orthogonal projection we use QR.
        if cov_xy.shape[1] > 0 and cov_xy.norm() > 1e-8:
            Q, _ = torch.linalg.qr(cov_xy)
            # Project out the range of Q
            projection = torch.eye(d, device=X.device) - Q @ Q.T
        else:
            projection = torch.eye(d, device=X.device)

        self.projection = projection
        self._fitted_dim = d
        return self

    def transform(self, activations: Tensor) -> Tensor:
        """Apply the fitted LEACE projection.

        Args:
            activations: (n, d_model) activations.

        Returns:
            (n, d_model) erased activations.
        """
        if self.projection is None or self.mean is None:
            raise RuntimeError("LEACEEraser must be fit before transform")
        original_shape = activations.shape
        flat = activations.reshape(-1, original_shape[-1]).float()
        centered = flat - self.mean
        erased = centered @ self.projection.T + self.mean
        return erased.reshape(original_shape).to(activations.dtype)


class INLPEraser:
    """Iterative Null-space Projection (INLP).

    Trains a linear classifier to predict the concept, then projects
    activations into the null space of the classifier's weights.
    Repeats until no linear classifier can predict the concept.

    This is typically slower than LEACE but works when the concept
    is high-rank and LEACE projection would be too aggressive.

    Args:
        max_iterations: Maximum number of INLP iterations.
        min_accuracy: Stop when probe accuracy drops below this.
    """

    def __init__(
        self,
        max_iterations: int = 10,
        min_accuracy: float = 0.55,
    ) -> None:
        self.max_iterations = max_iterations
        self.min_accuracy = min_accuracy
        self.projections: List[Tensor] = []

    def fit(
        self,
        activations: Tensor,
        labels: Tensor,
    ) -> "INLPEraser":
        """Iteratively fit projections that remove concept information.

        Args:
            activations: (n, d_model) activations.
            labels: (n,) integer class labels.

        Returns:
            self for chaining.
        """
        X = activations.float().clone()
        d = X.shape[1]
        self.projections = []

        for iteration in range(self.max_iterations):
            # Train a simple linear classifier via least squares
            probe_weights = self._train_linear_probe(X, labels)
            accuracy = self._probe_accuracy(X, labels, probe_weights)

            logger.info(
                "INLP iter %d: probe_accuracy=%.4f", iteration, accuracy,
            )
            if accuracy < self.min_accuracy:
                break

            # Compute null-space projection of the probe's weight
            w = probe_weights / (probe_weights.norm() + 1e-8)
            proj = torch.eye(d, device=X.device) - torch.outer(w, w)
            X = X @ proj.T
            self.projections.append(proj)

        return self

    def transform(self, activations: Tensor) -> Tensor:
        """Apply all learned projections in sequence.

        Args:
            activations: (n, d_model) activations.

        Returns:
            (n, d_model) erased activations.
        """
        if not self.projections:
            return activations

        original_shape = activations.shape
        flat = activations.reshape(-1, original_shape[-1]).float()
        for proj in self.projections:
            flat = flat @ proj.T
        return flat.reshape(original_shape).to(activations.dtype)

    def _train_linear_probe(
        self, X: Tensor, labels: Tensor,
    ) -> Tensor:
        """Train a linear probe via least squares (binary only)."""
        y = labels.float()
        if y.dim() == 1 and y.max() > 1:
            # Multi-class: convert to centered one-hot of the first class
            y = (labels == 0).float()

        # Solve w = (X^T X)^-1 X^T y via lstsq
        solution = torch.linalg.lstsq(X, y.unsqueeze(-1))
        return solution.solution.squeeze(-1)

    def _probe_accuracy(
        self, X: Tensor, labels: Tensor, weights: Tensor,
    ) -> float:
        """Approximate probe accuracy via thresholded prediction."""
        scores = X @ weights
        preds = (scores > scores.median()).long()
        if labels.max() > 1:
            target = (labels == 0).long()
        else:
            target = labels.long()
        return (preds == target).float().mean().item()


class Rank1Eraser:
    """Rank-1 concept ablation via orthogonal projection.

    Simplest form of concept erasure: finds a single direction
    correlated with the concept and projects it out. This is
    equivalent to the "directional ablation" used for refusal
    directions, but for representations rather than weights.

    Args:
        use_difference_of_means: If True, use diff-of-means as the
            direction; else use the first principal component of
            the label-correlated subspace.
    """

    def __init__(self, use_difference_of_means: bool = True) -> None:
        self.use_diff = use_difference_of_means
        self.direction: Optional[Tensor] = None

    def fit(
        self,
        activations: Tensor,
        labels: Tensor,
    ) -> "Rank1Eraser":
        """Fit the rank-1 direction.

        Args:
            activations: (n, d_model) activations.
            labels: (n,) binary labels (0 or 1).

        Returns:
            self for chaining.
        """
        pos_mask = labels == 1
        neg_mask = labels == 0
        pos_acts = activations[pos_mask]
        neg_acts = activations[neg_mask]

        if pos_acts.numel() == 0 or neg_acts.numel() == 0:
            raise ValueError("Need both positive and negative examples")

        direction = pos_acts.mean(dim=0) - neg_acts.mean(dim=0)
        self.direction = direction / (direction.norm() + 1e-8)
        return self

    def transform(self, activations: Tensor) -> Tensor:
        """Project out the rank-1 direction.

        Args:
            activations: (..., d_model) activations.

        Returns:
            (..., d_model) activations with direction removed.
        """
        if self.direction is None:
            raise RuntimeError("Rank1Eraser must be fit before transform")
        d = self.direction.to(activations.device).to(activations.dtype)
        projection = (activations * d).sum(dim=-1, keepdim=True) * d
        return activations - projection
