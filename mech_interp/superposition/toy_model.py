"""Toy models of superposition.

Implements the toy model from Anthropic's "Toy Models of Superposition" paper.
A simple ReLU autoencoder is trained to reconstruct sparse input features using
fewer hidden dimensions. When n_features > d_hidden and features are sparse,
the model learns to represent features in superposition (non-orthogonal directions).

Model: x -> W^T @ ReLU(W @ x + b) + b_out

The key insight: when features are sparse, the model can tolerate interference
between feature directions, packing more features than dimensions.

Reference:
    "Toy Models of Superposition" (Elhage et al., 2022)
    https://transformer-circuits.pub/2022/toy_model/index.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.utils.data import generate_synthetic_features


@dataclass
class SuperpositionMetrics:
    """Metrics from analyzing a trained toy model of superposition."""
    n_features: int
    d_hidden: int
    feature_probability: float
    final_loss: float
    feature_norms: Tensor  # Per-feature norm of learned representations
    interference_matrix: Tensor  # Pairwise interference between features
    dimensionality: Tensor  # Effective dimensionality per feature
    n_represented: int  # Number of features actively represented (norm > threshold)


class ToyModelSuperposition(nn.Module):
    """Toy model of superposition from Anthropic's research.

    A simple ReLU autoencoder that learns to represent n_features in d_hidden
    dimensions. When n_features > d_hidden and features are sparse, superposition
    emerges: features are represented as non-orthogonal directions.

    The importance-weighted loss encourages the model to prioritize
    high-importance features, creating a phase transition between
    dedicated representation and superposition.

    Args:
        n_features: Number of input features.
        d_hidden: Hidden dimension (can be < n_features for superposition).
        feature_probability: Probability each feature is active in a sample.
        importance: Optional importance weights per feature.
    """

    def __init__(
        self,
        n_features: int,
        d_hidden: int,
        feature_probability: float = 0.05,
        importance: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_hidden = d_hidden
        self.feature_probability = feature_probability

        # W encodes features into hidden space; W^T decodes
        self.W = nn.Parameter(torch.empty(d_hidden, n_features))
        self.b = nn.Parameter(torch.zeros(n_features))

        nn.init.xavier_normal_(self.W)

        if importance is None:
            self.register_buffer(
                "importance",
                0.9 ** torch.arange(n_features, dtype=torch.float),
            )
        else:
            self.register_buffer("importance", importance)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass: encode to hidden, apply ReLU, decode.

        Args:
            x: (batch, n_features) sparse feature activations.

        Returns:
            (batch, n_features) reconstructed features.
        """
        hidden = x @ self.W.T  # (batch, d_hidden)
        hidden = torch.relu(hidden)
        reconstructed = hidden @ self.W + self.b  # (batch, n_features)
        return reconstructed

    def compute_loss(self, x: Tensor) -> Tensor:
        """Compute importance-weighted MSE loss.

        Args:
            x: (batch, n_features) sparse feature activations.

        Returns:
            Scalar importance-weighted loss.
        """
        x_hat = self(x)
        # Per-feature MSE weighted by importance
        per_feature_mse = (x - x_hat).pow(2).mean(dim=0)  # (n_features,)
        weighted_loss = (self.importance * per_feature_mse).sum()
        return weighted_loss

    def train_model(
        self,
        n_steps: int = 10000,
        batch_size: int = 256,
        lr: float = 1e-3,
        verbose: bool = True,
    ) -> list[float]:
        """Train the toy model on synthetic sparse data.

        Args:
            n_steps: Number of training steps.
            batch_size: Batch size.
            lr: Learning rate.
            verbose: Print progress.

        Returns:
            List of loss values per step.
        """
        device = self.W.device
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        losses = []

        for step in range(n_steps):
            # Generate sparse data
            features, _ = generate_synthetic_features(
                self.n_features, self.d_hidden, batch_size,
                self.feature_probability, device=str(device),
            )

            loss = self.compute_loss(features)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            if verbose and step % 1000 == 0:
                print(f"Step {step}: loss = {loss.item():.6f}")

        return losses

    @torch.no_grad()
    def analyze(self) -> SuperpositionMetrics:
        """Analyze the trained model for superposition properties.

        Returns:
            SuperpositionMetrics with feature norms, interference, dimensionality.
        """
        W = self.W.data  # (d_hidden, n_features)

        # Feature norms: how strongly each feature is represented
        feature_norms = W.norm(dim=0)  # (n_features,)

        # Interference matrix: cosine similarity between feature directions
        W_normed = W / (W.norm(dim=0, keepdim=True) + 1e-8)
        interference = (W_normed.T @ W_normed).abs()  # (n_features, n_features)
        interference.fill_diagonal_(0)  # Remove self-interference

        # Effective dimensionality per feature
        # d_i = ||w_i||^2 / sum_j (w_i . w_j)^2
        dot_products = W.T @ W  # (n_features, n_features)
        dimensionality = feature_norms.pow(4) / (dot_products.pow(2).sum(dim=1) + 1e-8)

        n_represented = (feature_norms > 0.1).sum().item()

        return SuperpositionMetrics(
            n_features=self.n_features,
            d_hidden=self.d_hidden,
            feature_probability=self.feature_probability,
            final_loss=self.compute_loss(
                generate_synthetic_features(
                    self.n_features, self.d_hidden, 1000,
                    self.feature_probability, device=str(self.W.device),
                )[0]
            ).item(),
            feature_norms=feature_norms,
            interference_matrix=interference,
            dimensionality=dimensionality,
            n_represented=n_represented,
        )
