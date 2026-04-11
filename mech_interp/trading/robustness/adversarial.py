"""Adversarial training for distribution shift robustness.

Financial time series are inherently adversarial: market participants
adapt their strategies to counter yours. A model trained only on
historical data can fail catastrophically when the distribution
shifts. Adversarial training augments the loss with a max-over-
perturbations term, forcing the model to be robust within a ball
around each training point.

This module provides FGSM and PGD adversarial attacks and a trainer
that applies them. These methods were designed for image classifiers
but work equally well on tabular financial features.

Reference:
    Goodfellow et al., "Explaining and Harnessing Adversarial Examples"
    (ICLR 2015) - FGSM
    Madry et al., "Towards Deep Learning Models Resistant to
    Adversarial Attacks" (ICLR 2018) - PGD
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def fgsm_perturbation(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    epsilon: float = 0.01,
) -> Tensor:
    """Generate a single-step FGSM adversarial perturbation.

    Args:
        model: Model under attack.
        x: (batch, input_size) inputs.
        y: (batch,) or (batch, d) targets.
        loss_fn: Loss function (higher = worse).
        epsilon: L-infinity perturbation budget.

    Returns:
        (batch, input_size) perturbed inputs.
    """
    x_adv = x.detach().clone().requires_grad_(True)
    output = model(x_adv)
    loss = loss_fn(output, y)
    loss.backward()
    grad_sign = x_adv.grad.sign()
    return (x_adv + epsilon * grad_sign).detach()


def pgd_perturbation(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    epsilon: float = 0.01,
    alpha: float = 0.002,
    n_steps: int = 5,
) -> Tensor:
    """Generate a multi-step PGD adversarial perturbation.

    Args:
        model: Model under attack.
        x: (batch, input_size) inputs.
        y: Targets.
        loss_fn: Loss function.
        epsilon: L-infinity budget.
        alpha: Step size.
        n_steps: Number of PGD iterations.

    Returns:
        Perturbed inputs.
    """
    x_orig = x.detach().clone()
    x_adv = x.detach().clone() + (
        torch.empty_like(x).uniform_(-epsilon, epsilon)
    )
    x_adv = torch.clamp(x_adv, x_orig - epsilon, x_orig + epsilon)

    for _ in range(n_steps):
        x_adv.requires_grad_(True)
        output = model(x_adv)
        loss = loss_fn(output, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = torch.clamp(x_adv, x_orig - epsilon, x_orig + epsilon)
    return x_adv.detach()


class AdversarialTrainer:
    """Adversarial training wrapper.

    Alternates between clean and adversarial training steps, or blends
    them with a convex combination.

    Args:
        model: Model to train.
        loss_fn: Training loss.
        optimizer: PyTorch optimizer.
        attack: Either 'fgsm' or 'pgd'.
        epsilon: Perturbation budget.
        alpha: PGD step size.
        pgd_steps: Number of PGD iterations.
        adv_weight: Weight of adversarial loss (0 = clean only,
            1 = fully adversarial).
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        optimizer: torch.optim.Optimizer,
        attack: str = "fgsm",
        epsilon: float = 0.01,
        alpha: float = 0.002,
        pgd_steps: int = 5,
        adv_weight: float = 0.5,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.attack = attack
        self.epsilon = epsilon
        self.alpha = alpha
        self.pgd_steps = pgd_steps
        self.adv_weight = adv_weight

    def train_step(self, x: Tensor, y: Tensor) -> float:
        """One step of adversarial training.

        Args:
            x: Inputs.
            y: Targets.

        Returns:
            Scalar loss (clean + adversarial contribution).
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Clean loss
        clean_out = self.model(x)
        clean_loss = self.loss_fn(clean_out, y)

        # Adversarial loss
        if self.attack == "fgsm":
            x_adv = fgsm_perturbation(
                self.model, x, y, self.loss_fn, self.epsilon,
            )
        else:
            x_adv = pgd_perturbation(
                self.model, x, y, self.loss_fn,
                self.epsilon, self.alpha, self.pgd_steps,
            )
        adv_out = self.model(x_adv)
        adv_loss = self.loss_fn(adv_out, y)

        loss = (1.0 - self.adv_weight) * clean_loss + self.adv_weight * adv_loss
        loss.backward()
        self.optimizer.step()
        return loss.item()
