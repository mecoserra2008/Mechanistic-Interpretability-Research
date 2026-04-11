"""Contrastive Predictive Coding (CPC) for financial time series.

Pretraining via CPC builds a representation by predicting future
windows from past context. The objective is contrastive: given a
context, distinguish the true future from random negatives.

    max E[log(f(future, context) / sum f(negative, context))]

For low-label finance problems (e.g., predicting rare events), CPC
pretraining on unlabeled historical data can give a substantial
boost in downstream sample efficiency.

Reference:
    van den Oord et al., "Representation Learning with Contrastive
    Predictive Coding" (2018) - https://arxiv.org/abs/1807.03748
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class CPCConfig:
    """Configuration for Contrastive Predictive Coding.

    Attributes:
        input_size: Input feature dimension.
        encoder_dim: Dimension of the per-step encoding.
        context_dim: Dimension of the context autoregressive state.
        n_predict: Number of future steps to predict.
        n_negatives: Number of negative samples per positive.
    """

    input_size: int = 4
    encoder_dim: int = 16
    context_dim: int = 16
    n_predict: int = 4
    n_negatives: int = 8


class ContrastivePredictiveCoding(nn.Module):
    """CPC model for financial time series pretraining.

    Args:
        cfg: CPCConfig.
    """

    def __init__(self, cfg: CPCConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Per-step encoder
        self.encoder = nn.Sequential(
            nn.Linear(cfg.input_size, cfg.encoder_dim),
            nn.GELU(),
            nn.Linear(cfg.encoder_dim, cfg.encoder_dim),
        )
        # Autoregressive context network
        self.context = nn.GRU(
            cfg.encoder_dim, cfg.context_dim, batch_first=True,
        )
        # Prediction heads: one per future step
        self.predictors = nn.ModuleList([
            nn.Linear(cfg.context_dim, cfg.encoder_dim)
            for _ in range(cfg.n_predict)
        ])

    def encode(self, x: Tensor) -> Tensor:
        """Encode each time step independently.

        Args:
            x: (batch, seq_len, input_size) input.

        Returns:
            (batch, seq_len, encoder_dim) encodings.
        """
        return self.encoder(x)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass producing encodings and contexts.

        Args:
            x: (batch, seq_len, input_size) input.

        Returns:
            Tuple of (encodings, contexts), each (batch, seq_len, dim).
        """
        z = self.encode(x)
        c, _ = self.context(z)
        return z, c

    def compute_loss(self, x: Tensor) -> Tensor:
        """Compute the InfoNCE contrastive loss.

        For each position t, predict z_{t+k} from c_t and score against
        random negatives sampled from the same batch.

        Args:
            x: (batch, seq_len, input_size) input sequence. Must be
                longer than cfg.n_predict.

        Returns:
            Scalar InfoNCE loss.
        """
        batch, seq, _ = x.shape
        if seq <= self.cfg.n_predict + 1:
            return torch.tensor(0.0, device=x.device)

        z, c = self(x)  # both (batch, seq, dim)

        total_loss = torch.zeros(1, device=x.device)
        n_terms = 0
        for k in range(1, self.cfg.n_predict + 1):
            predictor = self.predictors[k - 1]
            # For each valid context position t, predict z_{t+k}
            c_t = c[:, : seq - k, :]  # (batch, seq-k, context_dim)
            z_target = z[:, k:, :]  # (batch, seq-k, encoder_dim)
            pred = predictor(c_t)  # (batch, seq-k, encoder_dim)

            # Positive similarity
            pos_sim = (pred * z_target).sum(dim=-1)  # (batch, seq-k)

            # Negatives: shuffle within batch
            neg_idx = torch.randint(
                0, batch, (batch, seq - k, self.cfg.n_negatives),
                device=x.device,
            )
            z_flat = z_target  # (batch, seq-k, enc)
            # Gather negatives: (batch, seq-k, n_neg, enc)
            z_neg = z_flat[neg_idx, torch.arange(seq - k).unsqueeze(0).unsqueeze(-1).expand_as(neg_idx)]
            neg_sim = (pred.unsqueeze(-2) * z_neg).sum(dim=-1)  # (batch, seq-k, n_neg)

            # InfoNCE: log softmax
            all_sim = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)
            log_prob = F.log_softmax(all_sim, dim=-1)
            nce_loss = -log_prob[..., 0].mean()
            total_loss = total_loss + nce_loss
            n_terms += 1

        return total_loss / max(n_terms, 1)
