"""Non-linear (MLP) probing classifier.

A non-linear probe can capture more complex encodings but risks overfitting
or learning features that aren't truly present in the representations.
Comparing linear vs. non-linear probe accuracy reveals whether information
is linearly accessible or requires non-linear extraction.

Reference:
    "Designing and Interpreting Probes with Control Tasks" (Hewitt & Liang, 2019)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class NonlinearProbe(nn.Module):
    """Non-linear (MLP) probing classifier.

    Uses a single hidden layer MLP to classify activations. Comparing
    performance with LinearProbe reveals whether information is stored
    linearly or requires non-linear decoding.

    Args:
        d_model: Input activation dimension.
        hidden_dim: Hidden layer dimension.
        n_classes: Number of output classes.
    """

    def __init__(self, d_model: int, hidden_dim: int, n_classes: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Predict class logits from activations."""
        return self.network(x)

    def train_probe(
        self,
        activations: Tensor,
        labels: Tensor,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 256,
        val_split: float = 0.1,
        verbose: bool = False,
    ) -> Dict[str, float]:
        """Train the non-linear probe.

        Same interface as LinearProbe.train_probe for easy comparison.
        """
        device = activations.device
        self.to(device)
        self.train()

        n = activations.size(0)
        n_val = int(n * val_split)
        perm = torch.randperm(n, device=device)
        val_idx, train_idx = perm[:n_val], perm[n_val:]

        train_acts, train_labels = activations[train_idx], labels[train_idx]
        val_acts, val_labels = activations[val_idx], labels[val_idx]

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        total_loss = 0.0
        for epoch in range(epochs):
            shuffle_idx = torch.randperm(train_acts.size(0), device=device)
            train_acts_shuffled = train_acts[shuffle_idx]
            train_labels_shuffled = train_labels[shuffle_idx]

            total_loss = 0.0
            for i in range(0, train_acts.size(0), batch_size):
                batch_acts = train_acts_shuffled[i:i + batch_size]
                batch_labels = train_labels_shuffled[i:i + batch_size]

                logits = self(batch_acts)
                loss = F.cross_entropy(logits, batch_labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        train_metrics = self.evaluate(train_acts, train_labels)
        val_metrics = self.evaluate(val_acts, val_labels) if n_val > 0 else {"accuracy": 0.0}

        return {
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_loss": total_loss,
        }

    @torch.no_grad()
    def evaluate(self, activations: Tensor, labels: Tensor) -> Dict[str, float]:
        """Evaluate probe accuracy."""
        self.eval()
        logits = self(activations)
        preds = logits.argmax(dim=-1)
        accuracy = (preds == labels).float().mean().item()

        f1_scores = []
        for c in range(self.n_classes):
            tp = ((preds == c) & (labels == c)).float().sum()
            fp = ((preds == c) & (labels != c)).float().sum()
            fn = ((preds != c) & (labels == c)).float().sum()
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            f1_scores.append(f1.item())

        return {
            "accuracy": accuracy,
            "f1_macro": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        }
