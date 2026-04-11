"""Invariant Risk Minimization (IRM).

IRM is a training paradigm that finds features whose optimal classifier
is the *same across different environments*. In trading terms,
"environments" are different market regimes, and the goal is to learn
features that predict the target equally well in every regime ---
these are the causal features that will generalize, while
correlational features will shift with the regime and fail OOS.

Objective:
    L = sum_e ERM_e + lambda * sum_e |grad_{w=1.0} L_e|^2

The second term penalizes how much a dummy classifier w (scalar, fixed
to 1) would want to change the feature function. When the gradient is
zero, the feature function is already optimal for the classifier,
meaning it's environment-invariant.

Reference:
    Arjovsky et al., "Invariant Risk Minimization" (2019)
    https://arxiv.org/abs/1907.02893
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class IRMConfig:
    """Configuration for Invariant Risk Minimization.

    Attributes:
        input_size: Input feature dimension.
        hidden_size: Hidden dimension.
        output_size: Output dimension.
        depth: Network depth.
        lambda_irm: Penalty weight on the IRM term.
        warmup_steps: ERM-only training steps before IRM is enabled.
    """

    input_size: int = 8
    hidden_size: int = 32
    output_size: int = 1
    depth: int = 2
    lambda_irm: float = 1.0
    warmup_steps: int = 100


@dataclass
class IRMEnvironment:
    """A single training environment for IRM.

    Attributes:
        name: Identifier for the environment.
        x: (n, input_size) inputs.
        y: (n, output_size) targets.
    """

    name: str
    x: Tensor
    y: Tensor


class InvariantRiskMinimization(nn.Module):
    """Invariant Risk Minimization training wrapper.

    Trains a shared feature extractor + linear classifier across
    multiple environments, penalizing the gradient of a dummy
    classifier variable. The result is a feature extractor whose
    representation is environment-invariant.

    Args:
        cfg: IRMConfig.
    """

    def __init__(self, cfg: IRMConfig) -> None:
        super().__init__()
        self.cfg = cfg

        layers: List[nn.Module] = [
            nn.Linear(cfg.input_size, cfg.hidden_size),
            nn.GELU(),
        ]
        for _ in range(cfg.depth - 1):
            layers += [nn.Linear(cfg.hidden_size, cfg.hidden_size), nn.GELU()]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(cfg.hidden_size, cfg.output_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(x))

    @staticmethod
    def _irm_penalty(logits: Tensor, targets: Tensor) -> Tensor:
        """IRM penalty term from Arjovsky et al.

        Computes the squared gradient of the loss w.r.t. a dummy
        scalar classifier weight.

        Args:
            logits: (n, d) environment outputs.
            targets: (n, d) environment targets.

        Returns:
            Scalar IRM penalty.
        """
        dummy_w = torch.tensor(1.0, requires_grad=True, device=logits.device)
        loss = F.mse_loss(logits * dummy_w, targets)
        grad = torch.autograd.grad(loss, dummy_w, create_graph=True)[0]
        return grad.pow(2).sum()

    def compute_loss(
        self,
        environments: List[IRMEnvironment],
        step: int = 0,
    ) -> Tuple[Tensor, float]:
        """Compute the IRM loss across environments.

        Args:
            environments: List of IRM environments.
            step: Current training step (for warmup scheduling).

        Returns:
            Tuple of (total loss, average ERM loss across environments).
        """
        total_erm = 0.0
        total_penalty = torch.zeros(1, device=next(self.parameters()).device)

        for env in environments:
            logits = self(env.x)
            erm = F.mse_loss(logits, env.y)
            penalty = self._irm_penalty(logits, env.y)
            total_erm = total_erm + erm
            total_penalty = total_penalty + penalty

        n_env = len(environments)
        avg_erm = total_erm / n_env
        avg_penalty = total_penalty / n_env

        lam = self.cfg.lambda_irm if step >= self.cfg.warmup_steps else 0.0
        total_loss = avg_erm + lam * avg_penalty
        return total_loss, avg_erm.item()
