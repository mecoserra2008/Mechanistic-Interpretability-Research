"""Mixture of Experts with regime-detecting gates.

Markets have discrete regimes (bull, bear, sideways, crisis, low-vol,
high-vol) and a single model that tries to handle all of them
generally underfits in each. Mixture of Experts splits the task across
specialized sub-networks with a learned gate that routes each input
to the appropriate expert.

The key interpretability insight: when the gate's entropy is high, the
model is in a "regime transition" state and should have higher
uncertainty. When one expert dominates, the model has classified the
regime. This provides a natural interpretability signal without any
extra machinery.

Architecture:
    gate(x) = softmax(W_g x)   # (n_experts,)
    output  = sum_i gate_i * expert_i(x)

Entropy regularization on the gate forces specialization, avoiding
the degenerate solution where all experts receive equal weight.

Reference:
    Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-
    Gated Mixture-of-Experts Layer" (ICLR 2017)
    Jordan & Jacobs, "Hierarchical Mixtures of Experts and the EM
    Algorithm" (1994) - original HME framework
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class RegimeMoEConfig:
    """Configuration for a regime-switching MoE.

    Attributes:
        input_size: Input feature dimension.
        hidden_size: Hidden dimension within each expert.
        output_size: Final output dimension.
        n_experts: Number of expert networks (regimes).
        expert_depth: Number of layers per expert.
        gate_temperature: Softmax temperature for the gate (lower =
            sharper).
        gate_entropy_weight: Weight of the entropy penalty (negative
            entropy encourages specialization).
        load_balance_weight: Weight of the load-balance loss.
    """

    input_size: int = 4
    hidden_size: int = 16
    output_size: int = 1
    n_experts: int = 4
    expert_depth: int = 2
    gate_temperature: float = 1.0
    gate_entropy_weight: float = 0.0
    load_balance_weight: float = 0.01


@dataclass
class RegimeExpertReport:
    """Report on expert specialization and regime assignments.

    Attributes:
        n_experts: Number of experts.
        expert_usage: (n_experts,) fraction of inputs routed to each expert.
        gate_entropy: Mean gate entropy (lower = more specialized).
        dominant_expert: For each input, the most-activated expert.
        load_balance_score: 1 - std(usage) / mean(usage) (higher = balanced).
    """

    n_experts: int
    expert_usage: Tensor
    gate_entropy: float
    dominant_expert: Tensor
    load_balance_score: float


class _ExpertMLP(nn.Module):
    """Simple MLP expert."""

    def __init__(
        self, in_dim: int, hidden: int, out_dim: int, depth: int,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.GELU())
            prev = hidden
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class RegimeMoE(nn.Module):
    """Mixture of Experts with interpretable regime-detecting gates.

    Args:
        cfg: RegimeMoEConfig.
    """

    def __init__(self, cfg: RegimeMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.gate = nn.Linear(cfg.input_size, cfg.n_experts)
        self.experts = nn.ModuleList([
            _ExpertMLP(
                cfg.input_size, cfg.hidden_size, cfg.output_size, cfg.expert_depth,
            )
            for _ in range(cfg.n_experts)
        ])

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass with soft gating.

        Args:
            x: (batch, input_size) input.

        Returns:
            Tuple of (output, gate_probs):
                - output: (batch, output_size)
                - gate_probs: (batch, n_experts)
        """
        gate_logits = self.gate(x) / self.cfg.gate_temperature
        gate_probs = F.softmax(gate_logits, dim=-1)

        expert_outputs = torch.stack(
            [exp(x) for exp in self.experts], dim=1,
        )  # (batch, n_experts, out)

        output = (gate_probs.unsqueeze(-1) * expert_outputs).sum(dim=1)
        return output, gate_probs

    def compute_auxiliary_loss(self, gate_probs: Tensor) -> Tensor:
        """Gate regularization to prevent collapse.

        - Load-balance loss: encourages uniform expert usage over batch
        - Entropy penalty: encourages sharp per-example decisions

        Args:
            gate_probs: (batch, n_experts) gate outputs.

        Returns:
            Scalar auxiliary loss.
        """
        # Load balance: penalize variance of mean usage
        usage = gate_probs.mean(dim=0)  # (n_experts,)
        target = torch.ones_like(usage) / self.cfg.n_experts
        load_balance = ((usage - target) ** 2).sum()

        # Per-example entropy (should be low for specialization)
        entropy = -(gate_probs * (gate_probs + 1e-10).log()).sum(dim=-1).mean()

        aux = (
            self.cfg.load_balance_weight * load_balance
            + self.cfg.gate_entropy_weight * entropy
        )
        return aux

    @torch.no_grad()
    def analyze_regimes(self, x: Tensor) -> RegimeExpertReport:
        """Analyze expert specialization on a dataset.

        Args:
            x: (batch, input_size) evaluation inputs.

        Returns:
            RegimeExpertReport with usage, entropy, and dominance.
        """
        _, gate_probs = self(x)
        usage = gate_probs.mean(dim=0)
        entropy = -(gate_probs * (gate_probs + 1e-10).log()).sum(dim=-1).mean().item()
        dominant = gate_probs.argmax(dim=-1)

        mean_usage = usage.mean().item()
        std_usage = usage.std().item()
        load_balance = 1.0 - std_usage / (mean_usage + 1e-8)

        return RegimeExpertReport(
            n_experts=self.cfg.n_experts,
            expert_usage=usage.detach(),
            gate_entropy=entropy,
            dominant_expert=dominant.detach(),
            load_balance_score=load_balance,
        )
