"""Sparse Crosscoders for cross-layer features and model diffing.

Crosscoders generalize sparse autoencoders by jointly training a single
encoder that reconstructs activations at multiple sites simultaneously.
The sites can be:
- Multiple layers within a single model (cross-layer mode)
- The same layer in two different models (model-diffing mode)
- Any combination of residual stream points

Architecture:
    shared_latents = ReLU((x_1, x_2, ..., x_N) @ W_enc + b_enc)
    x_hat_i = shared_latents @ W_dec_i + b_dec_i  for each site i

Sparsity is enforced on the joint latent activations, and the L1 penalty
is weighted by the total decoder norm across all sites:

    L1 = sum_j |f_j| * sum_i ||W_dec_i[j]||

This makes the L1 penalty fair across features that are present in one vs
all sites.

Key application: Model Diffing
    When site 0 is the base model's activations and site 1 is the
    fine-tuned model's, the per-feature decoder norms reveal which
    features are *shared* (high norm in both), *base-only* (high in 0,
    zero in 1), or *ft-only* (zero in 0, high in 1). This identifies
    the features that fine-tuning added or removed.

Reference:
    Lindsey et al., "Sparse Crosscoders for Cross-Layer Features and
    Model Diffing" (Anthropic, October 2024)
    https://transformer-circuits.pub/2024/crosscoders/
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import logging

import torch
import torch.nn as nn
from torch import Tensor

from mech_interp.sae.config import SAEConfig

logger = logging.getLogger(__name__)


@dataclass
class CrosscoderConfig:
    """Configuration for Crosscoder training.

    Attributes:
        d_model: Activation dimension at each site.
        d_sae: Latent dictionary size (shared across all sites).
        n_sites: Number of reconstruction sites (layers or models).
        l1_coeff: Sparsity penalty coefficient.
        lr: Learning rate.
        normalize_decoder: Whether to normalize decoder rows to unit norm.
        decoder_norm_weighting: Whether to weight L1 by total decoder norm.
        site_names: Optional list of names for the sites (for diagnostics).
        device: Torch device.
    """

    d_model: int = 768
    d_sae: int = 768 * 8
    n_sites: int = 2
    l1_coeff: float = 1e-3
    lr: float = 1e-3
    normalize_decoder: bool = True
    decoder_norm_weighting: bool = True
    site_names: Optional[List[str]] = None
    device: str = "cpu"


@dataclass
class ModelDiffReport:
    """Per-feature report from model diffing analysis.

    Attributes:
        shared_features: Feature indices that are present in all sites.
        site_specific_features: Dict mapping site index to features
            that are present primarily at that site.
        relative_norms: (n_sites, d_sae) normalized decoder norms per feature.
        diff_scores: (d_sae,) diff score per feature (1.0 = fully site-specific,
            0.0 = perfectly shared).
        n_shared: Number of shared features.
        n_site_specific: Per-site count of specific features.
    """

    shared_features: List[int]
    site_specific_features: Dict[int, List[int]]
    relative_norms: Tensor
    diff_scores: Tensor
    n_shared: int
    n_site_specific: Dict[int, int]


class Crosscoder(nn.Module):
    """Sparse Crosscoder: shared encoder, per-site decoders.

    A single encoder produces shared latent features that must reconstruct
    activations at every site simultaneously. This forces features to be
    consistent across sites, making the decoder norms at each site a
    meaningful measure of feature presence.

    The concatenated input (x_1, x_2, ..., x_N) is encoded into a shared
    feature space. Per-site decoders then reconstruct each site
    independently. The L1 penalty is weighted by the total decoder norm
    (summed across sites) to be fair to features present in only some sites.

    Args:
        cfg: CrosscoderConfig.
    """

    def __init__(self, cfg: CrosscoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Encoder: concatenated input from all sites -> shared features
        total_in = cfg.n_sites * cfg.d_model
        self.W_enc = nn.Parameter(torch.empty(total_in, cfg.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))

        # Per-site decoders: shared features -> site-specific reconstruction
        # Shape: (n_sites, d_sae, d_model)
        self.W_dec = nn.Parameter(torch.empty(cfg.n_sites, cfg.d_sae, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.n_sites, cfg.d_model))

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with Kaiming uniform."""
        nn.init.kaiming_uniform_(self.W_enc)
        nn.init.kaiming_uniform_(self.W_dec.view(-1, self.cfg.d_model))
        if self.cfg.normalize_decoder:
            self._normalize_decoders()

    @torch.no_grad()
    def _normalize_decoders(self) -> None:
        """Normalize decoders so each feature's *total* norm equals 1.

        Unlike per-site normalization, this constraint fixes the L2 norm
        of each feature's concatenated decoder vector (across all sites)
        to 1. This preserves the ability for features to concentrate
        their norm at a single site, which is exactly what model diffing
        requires.

        For each feature j, we enforce:
            sqrt(sum_i ||W_dec[i, j]||^2) = 1
        """
        # Per-site per-feature norms: (n_sites, d_sae)
        per_site_sq = self.W_dec.pow(2).sum(dim=-1)  # (n_sites, d_sae)
        total_norm = per_site_sq.sum(dim=0).sqrt().clamp(min=1e-8)  # (d_sae,)
        # Broadcast division over (n_sites, d_sae, d_model)
        self.W_dec.data = self.W_dec.data / total_norm.view(1, -1, 1)

    def encode(self, activations: List[Tensor]) -> Tensor:
        """Encode activations from all sites into shared feature space.

        Args:
            activations: List of n_sites tensors, each (batch, d_model) or
                (batch, seq, d_model).

        Returns:
            (..., d_sae) shared feature activations.
        """
        if len(activations) != self.cfg.n_sites:
            raise ValueError(
                f"Expected {self.cfg.n_sites} sites, got {len(activations)}"
            )

        # Concatenate along the feature dimension
        concatenated = torch.cat(activations, dim=-1)
        pre_acts = concatenated @ self.W_enc + self.b_enc
        return torch.relu(pre_acts)

    def decode(self, features: Tensor) -> List[Tensor]:
        """Reconstruct activations at every site from shared features.

        Args:
            features: (..., d_sae) shared feature activations.

        Returns:
            List of n_sites reconstructed activation tensors.
        """
        reconstructions = []
        for site_idx in range(self.cfg.n_sites):
            x_hat_i = features @ self.W_dec[site_idx] + self.b_dec[site_idx]
            reconstructions.append(x_hat_i)
        return reconstructions

    def forward(
        self, activations: List[Tensor]
    ) -> Tuple[List[Tensor], Tensor, Dict[str, Tensor]]:
        """Full forward pass with loss computation.

        Args:
            activations: List of n_sites input activation tensors.

        Returns:
            Tuple of (reconstructions, features, loss_dict) where:
            - reconstructions: List of n_sites reconstructed tensors
            - features: Shared (..., d_sae) latent activations
            - loss_dict: Loss components
        """
        features = self.encode(activations)
        reconstructions = self.decode(features)

        # Per-site MSE loss
        mse_losses = [
            (x - x_hat).pow(2).mean()
            for x, x_hat in zip(activations, reconstructions)
        ]
        mse_loss = sum(mse_losses) / len(mse_losses)

        # Decoder-norm-weighted L1 penalty
        if self.cfg.decoder_norm_weighting:
            # Sum of per-site decoder norms per feature: (d_sae,)
            total_dec_norms = self.W_dec.norm(dim=-1).sum(dim=0)
            l1_loss = (features * total_dec_norms).abs().sum(dim=-1).mean()
        else:
            l1_loss = features.abs().sum(dim=-1).mean()

        total_loss = mse_loss + self.cfg.l1_coeff * l1_loss

        # L0 sparsity metric
        l0 = (features > 0).float().sum(dim=-1).mean()

        loss_dict = {
            "mse_loss": mse_loss,
            "l1_loss": l1_loss,
            "total_loss": total_loss,
            "l0": l0,
        }
        for i, per_site in enumerate(mse_losses):
            loss_dict[f"mse_site_{i}"] = per_site

        return reconstructions, features, loss_dict

    @torch.no_grad()
    def analyze_model_diff(
        self,
        shared_threshold: float = 0.3,
        specific_threshold: float = 0.7,
    ) -> ModelDiffReport:
        """Analyze features to classify them as shared or site-specific.

        For each feature, computes the per-site decoder norm and normalizes
        across sites. Features with roughly equal norms across sites are
        "shared"; features with most norm concentrated at one site are
        "site-specific".

        Args:
            shared_threshold: Max normalized norm difference to be considered
                shared (lower = stricter).
            specific_threshold: Min normalized norm to be considered specific
                to a single site.

        Returns:
            ModelDiffReport with classification of every feature.
        """
        # Per-site per-feature decoder norms: (n_sites, d_sae)
        dec_norms = self.W_dec.norm(dim=-1)

        # Normalize across sites: each feature's norms sum to 1
        total_per_feature = dec_norms.sum(dim=0, keepdim=True).clamp(min=1e-8)
        relative_norms = dec_norms / total_per_feature  # (n_sites, d_sae)

        # Diff score: 1.0 = fully site-specific, 0.0 = equal across sites
        # Uses max normalized norm as the score
        max_rel_norm = relative_norms.max(dim=0).values  # (d_sae,)
        uniform_norm = 1.0 / self.cfg.n_sites
        diff_scores = (max_rel_norm - uniform_norm) / (1.0 - uniform_norm)

        # Classify features
        shared: List[int] = []
        site_specific: Dict[int, List[int]] = {i: [] for i in range(self.cfg.n_sites)}

        for feat_idx in range(self.cfg.d_sae):
            # Dead feature: skip
            if dec_norms[:, feat_idx].sum() < 1e-6:
                continue

            rel = relative_norms[:, feat_idx]
            # Check if any site dominates
            max_site = int(rel.argmax().item())
            max_val = rel[max_site].item()

            if max_val >= specific_threshold:
                site_specific[max_site].append(feat_idx)
            elif diff_scores[feat_idx].item() <= shared_threshold:
                shared.append(feat_idx)
            # Otherwise: "transitional" - neither clearly shared nor specific

        return ModelDiffReport(
            shared_features=shared,
            site_specific_features=site_specific,
            relative_norms=relative_norms,
            diff_scores=diff_scores,
            n_shared=len(shared),
            n_site_specific={i: len(v) for i, v in site_specific.items()},
        )

    @torch.no_grad()
    def site_decoder_norms(self, feature_idx: int) -> Tensor:
        """Get the decoder norms at each site for a specific feature.

        Args:
            feature_idx: Feature index.

        Returns:
            (n_sites,) tensor of per-site decoder norms.
        """
        return self.W_dec[:, feature_idx].norm(dim=-1)


class CrosscoderTrainer:
    """Trainer for crosscoder models.

    Simple training loop that accepts lists of paired activations from
    each site and optimizes the crosscoder to reconstruct all sites
    simultaneously using shared features.

    Args:
        crosscoder: The crosscoder to train.
    """

    def __init__(self, crosscoder: Crosscoder) -> None:
        self.crosscoder = crosscoder
        self.cfg = crosscoder.cfg
        self.optimizer = torch.optim.Adam(
            crosscoder.parameters(), lr=crosscoder.cfg.lr
        )

    def train_step(self, activations: List[Tensor]) -> Dict[str, float]:
        """Run a single training step.

        Args:
            activations: List of n_sites activation tensors (same batch size).

        Returns:
            Dict of loss values.
        """
        self.crosscoder.train()
        _, _, loss_dict = self.crosscoder(activations)
        self.optimizer.zero_grad()
        loss_dict["total_loss"].backward()
        self.optimizer.step()
        if self.cfg.normalize_decoder:
            self.crosscoder._normalize_decoders()
        return {k: v.item() for k, v in loss_dict.items()}

    def train(
        self,
        activation_pairs: List[List[Tensor]],
        n_steps: Optional[int] = None,
        verbose: bool = False,
    ) -> List[Dict[str, float]]:
        """Train on a list of activation batches.

        Args:
            activation_pairs: List of activation lists (one list per batch).
                Each inner list has n_sites tensors.
            n_steps: Optional cap on number of training steps.
            verbose: Print progress.

        Returns:
            List of per-step loss dictionaries.
        """
        losses = []
        steps = n_steps or len(activation_pairs)
        for step in range(min(steps, len(activation_pairs))):
            batch = activation_pairs[step]
            loss_dict = self.train_step(batch)
            losses.append(loss_dict)
            if verbose and step % 100 == 0:
                logger.info(
                    "step=%d total_loss=%.6f l0=%.2f",
                    step, loss_dict["total_loss"], loss_dict["l0"],
                )
        return losses
