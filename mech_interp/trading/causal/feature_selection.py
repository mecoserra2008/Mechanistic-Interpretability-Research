"""Causal feature selection via interventions.

Correlation is not causation, and in finance, correlations drift
constantly. A feature that correlates with returns *in-sample* may
have zero predictive power out-of-sample if the correlation was
spurious.

Causal feature selection uses interventional testing: for each
feature, zero or permute it during inference and measure the
impact on model performance. Features whose ablation causes large
losses are *causally necessary* for the model's predictions in a
way that goes beyond raw correlations.

Unlike attribution methods (integrated gradients, SHAP), interventional
selection tests the *functional* role of a feature, which is a strictly
stronger notion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class FeatureImportanceReport:
    """Causal importance per feature.

    Attributes:
        feature_indices: Indices of analyzed features.
        importance_scores: Per-feature loss increase after ablation.
        ranked_features: Feature indices sorted by importance.
        baseline_loss: Model loss on unmodified data.
        ablation_type: How the feature was ablated ('zero' or 'permute').
    """

    feature_indices: List[int]
    importance_scores: Dict[int, float]
    ranked_features: List[int]
    baseline_loss: float
    ablation_type: str


class CausalFeatureSelector:
    """Causal feature importance via interventional ablation.

    Args:
        model: Trained model with a forward(x) -> output method.
        loss_fn: Loss function (lower = better).
        ablation: How to ablate a feature ('zero' or 'permute').
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        ablation: str = "zero",
    ) -> None:
        if ablation not in ("zero", "permute"):
            raise ValueError("ablation must be 'zero' or 'permute'")
        self.model = model
        self.loss_fn = loss_fn
        self.ablation = ablation

    @torch.no_grad()
    def select(
        self,
        x: Tensor,
        y: Tensor,
        feature_indices: Optional[List[int]] = None,
    ) -> FeatureImportanceReport:
        """Rank features by causal importance via ablation.

        Args:
            x: (n, d) input tensor.
            y: (n, ...) target tensor.
            feature_indices: Features to analyze (default: all).

        Returns:
            FeatureImportanceReport.
        """
        self.model.eval()
        d = x.size(-1)
        if feature_indices is None:
            feature_indices = list(range(d))

        # Baseline loss
        baseline_output = self.model(x)
        baseline_loss = self.loss_fn(baseline_output, y).item()

        importance: Dict[int, float] = {}
        for idx in feature_indices:
            x_ablated = x.clone()
            if self.ablation == "zero":
                x_ablated[:, idx] = 0.0
            else:  # permute
                perm = torch.randperm(x_ablated.size(0), device=x.device)
                x_ablated[:, idx] = x[perm, idx]

            ablated_output = self.model(x_ablated)
            ablated_loss = self.loss_fn(ablated_output, y).item()
            importance[idx] = ablated_loss - baseline_loss

        ranked = sorted(
            feature_indices, key=lambda i: importance[i], reverse=True,
        )
        return FeatureImportanceReport(
            feature_indices=feature_indices,
            importance_scores=importance,
            ranked_features=ranked,
            baseline_loss=baseline_loss,
            ablation_type=self.ablation,
        )

    def intervention_stability(
        self,
        x_train: Tensor,
        y_train: Tensor,
        x_test: Tensor,
        y_test: Tensor,
    ) -> Dict[int, float]:
        """Measure how stable feature importance is across train/test.

        A truly causal feature should have similar importance on both
        in-sample and out-of-sample data. A spurious feature will look
        important in-sample but unimportant out-of-sample.

        Args:
            x_train: Training inputs.
            y_train: Training targets.
            x_test: Test inputs.
            y_test: Test targets.

        Returns:
            Dict mapping feature index to stability score
            (1.0 = perfectly stable, 0.0 = unstable).
        """
        train_report = self.select(x_train, y_train)
        test_report = self.select(x_test, y_test)

        stability: Dict[int, float] = {}
        for idx in train_report.feature_indices:
            s_train = train_report.importance_scores[idx]
            s_test = test_report.importance_scores[idx]
            mx = max(abs(s_train), abs(s_test), 1e-8)
            stability[idx] = 1.0 - abs(s_train - s_test) / mx
        return stability
