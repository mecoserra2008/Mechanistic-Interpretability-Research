"""Linear probing classifier for analyzing model representations.

A linear probe tests whether information about a concept (e.g., part-of-speech,
semantic role) is linearly decodable from model activations. High accuracy with
a linear probe suggests the concept is represented as a linear direction in
activation space (the linear representation hypothesis).

Reference:
    "Linear Representations of Sentiment in Large Language Models"
    (Tigges et al., 2023) and the broader probing methodology from
    "Designing and Interpreting Probes with Control Tasks" (Hewitt & Liang, 2019).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LinearProbe(nn.Module):
    """Linear probing classifier for internal representations.

    Trains a single linear layer to predict labels from model activations.
    The probe's accuracy measures how linearly accessible the information is.

    Example:
        probe = LinearProbe(d_model=768, n_classes=10)
        metrics = probe.train_probe(activations, labels, epochs=50)
        eval_metrics = probe.evaluate(test_activations, test_labels)
    """

    def __init__(self, d_model: int, n_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, n_classes)
        self.d_model = d_model
        self.n_classes = n_classes

    def forward(self, x: Tensor) -> Tensor:
        """Predict class logits from activations.

        Args:
            x: (..., d_model) activation tensor.

        Returns:
            (..., n_classes) logits tensor.
        """
        return self.linear(x)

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
        """Train the probe on a dataset of activations and labels.

        Args:
            activations: (n_samples, d_model) activation tensor.
            labels: (n_samples,) integer class labels.
            epochs: Number of training epochs.
            lr: Learning rate.
            batch_size: Training batch size.
            val_split: Fraction of data for validation.
            verbose: Print training progress.

        Returns:
            Dictionary with 'train_accuracy', 'val_accuracy', 'train_loss'.
        """
        device = activations.device
        self.to(device)
        self.train()

        # Split into train/val
        n = activations.size(0)
        n_val = int(n * val_split)
        perm = torch.randperm(n, device=device)
        val_idx, train_idx = perm[:n_val], perm[n_val:]

        train_acts, train_labels = activations[train_idx], labels[train_idx]
        val_acts, val_labels = activations[val_idx], labels[val_idx]

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        best_val_acc = 0.0
        for epoch in range(epochs):
            # Shuffle training data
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

            if verbose and epoch % 10 == 0:
                val_metrics = self.evaluate(val_acts, val_labels)
                print(f"Epoch {epoch}: loss={total_loss:.4f}, val_acc={val_metrics['accuracy']:.4f}")

        # Final evaluation
        train_metrics = self.evaluate(train_acts, train_labels)
        val_metrics = self.evaluate(val_acts, val_labels) if n_val > 0 else {"accuracy": 0.0}

        return {
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_loss": total_loss,
        }

    @torch.no_grad()
    def evaluate(self, activations: Tensor, labels: Tensor) -> Dict[str, float]:
        """Evaluate probe accuracy and F1 score.

        Args:
            activations: (n_samples, d_model) tensor.
            labels: (n_samples,) integer labels.

        Returns:
            Dictionary with 'accuracy', 'f1_macro'.
        """
        self.eval()
        logits = self(activations)
        preds = logits.argmax(dim=-1)

        accuracy = (preds == labels).float().mean().item()

        # Macro F1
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

    def get_probe_direction(self, class_idx: int = 1) -> Tensor:
        """Get the learned linear direction for a specific class.

        For binary classification, this is the direction in activation space
        that the probe uses to distinguish the two classes.

        Args:
            class_idx: Class index to get direction for.

        Returns:
            (d_model,) direction vector (normalized).
        """
        direction = self.linear.weight[class_idx].detach()
        return direction / (direction.norm() + 1e-8)
