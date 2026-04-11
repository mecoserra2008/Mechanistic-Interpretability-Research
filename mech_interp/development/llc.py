"""Local Learning Coefficient (LLC) from Singular Learning Theory.

The Local Learning Coefficient is a complexity measure derived from
Watanabe's Singular Learning Theory that quantifies the "degeneracy"
or "effective dimensionality" of the loss landscape near a minimum.
Unlike simple parameter counts, LLC captures how much the loss changes
as you move along the singular directions of the loss surface.

Timaeus Research has shown that LLC tracks phase transitions during
training: it drops sharply when the model enters a simpler solution
regime (e.g., learning a symmetry) and plateaus during incremental
refinement.

Estimation is performed via Stochastic Gradient Langevin Dynamics
(SGLD):
    1. Sample noisy perturbations of the model weights around the
       current minimum.
    2. Compute the average loss at those perturbations.
    3. LLC_hat = n * (avg_perturbed_loss - loss_at_minimum) / log(n)

References:
    Lau et al., "The Local Learning Coefficient: A Singularity-Aware
    Complexity Measure" (2023) - Timaeus Research
    https://arxiv.org/abs/2308.12108
    Chen et al., "Dynamical versus Bayesian Phase Transitions in a
    Toy Model of Superposition" (2023)
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, List

import logging
import math

import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)

LossFn = Callable[[nn.Module], Tensor]


@dataclass
class LLCResult:
    """Result of Local Learning Coefficient estimation.

    Attributes:
        llc_estimate: Scalar LLC_hat estimate.
        loss_at_minimum: Loss at the initial (un-perturbed) weights.
        mean_perturbed_loss: Average loss over SGLD samples.
        n_samples: Number of SGLD samples used.
        loss_trajectory: Per-step loss during SGLD sampling.
    """

    llc_estimate: float
    loss_at_minimum: float
    mean_perturbed_loss: float
    n_samples: int
    loss_trajectory: List[float]


class LocalLearningCoefficient:
    """Estimate the Local Learning Coefficient via SGLD.

    Perturbs model weights with stochastic gradient Langevin dynamics
    around the current minimum, estimates the average loss under the
    Gibbs distribution, and computes the LLC from the gap between that
    average and the minimum.

    Args:
        n_samples: Number of SGLD iterations.
        step_size: SGLD step size (epsilon).
        temperature: Inverse temperature beta. Use 1/log(n) for the
            standard LLC definition.
        localization: Strength of the quadratic penalty pulling weights
            back to the initial values (controls locality).
    """

    def __init__(
        self,
        n_samples: int = 100,
        step_size: float = 1e-4,
        temperature: float = 1.0,
        localization: float = 1.0,
    ) -> None:
        self.n_samples = n_samples
        self.step_size = step_size
        self.temperature = temperature
        self.localization = localization

    def estimate(
        self,
        model: nn.Module,
        loss_fn: LossFn,
    ) -> LLCResult:
        """Estimate the LLC for a trained model.

        Args:
            model: nn.Module whose weights are at a (local) minimum.
            loss_fn: Callable returning a scalar loss tensor when
                called on the model (e.g., evaluates on a data batch).

        Returns:
            LLCResult with the LLC estimate and diagnostics.
        """
        # Snapshot initial weights
        initial_state = deepcopy(model.state_dict())
        initial_params = [p.detach().clone() for p in model.parameters()]

        # Loss at minimum
        with torch.no_grad():
            loss_at_min = loss_fn(model).item()

        trajectory: List[float] = []
        loss_sum = 0.0

        for step in range(self.n_samples):
            model.zero_grad()
            loss = loss_fn(model)
            loss.backward()

            # SGLD update: grad + localization + noise
            with torch.no_grad():
                for param, init in zip(model.parameters(), initial_params):
                    if param.grad is None:
                        continue
                    # Localization pull toward initial weights
                    local_pull = self.localization * (param.data - init)
                    # Gaussian noise scaled by sqrt(2 * step_size / beta)
                    noise_scale = math.sqrt(
                        2.0 * self.step_size / max(self.temperature, 1e-8)
                    )
                    noise = noise_scale * torch.randn_like(param.data)
                    param.data = (
                        param.data
                        - self.step_size * (param.grad.data + local_pull)
                        + noise
                    )

            # Record loss at the perturbed point
            with torch.no_grad():
                perturbed_loss = loss_fn(model).item()
            trajectory.append(perturbed_loss)
            loss_sum += perturbed_loss

        # Restore original weights
        model.load_state_dict(initial_state)

        mean_perturbed = loss_sum / max(self.n_samples, 1)

        # LLC_hat = n * beta * (E[L_perturbed] - L_min) / something
        # For the basic estimator:
        #   LLC ~ (E[L_perturbed] - L_min) * n_effective
        # where n_effective depends on data size. Here we use a
        # simplified version: scale by temperature to report a
        # comparable value across models.
        llc_hat = max(mean_perturbed - loss_at_min, 0.0) * self.temperature

        logger.info(
            "LLC estimate: %.6f (min_loss=%.6f, mean_pert=%.6f)",
            llc_hat, loss_at_min, mean_perturbed,
        )

        return LLCResult(
            llc_estimate=llc_hat,
            loss_at_minimum=loss_at_min,
            mean_perturbed_loss=mean_perturbed,
            n_samples=self.n_samples,
            loss_trajectory=trajectory,
        )

    def track_across_training(
        self,
        checkpoints: List[nn.Module],
        loss_fn: LossFn,
    ) -> List[float]:
        """Estimate LLC at each of a sequence of training checkpoints.

        Useful for tracking developmental phase transitions: the LLC
        will show characteristic plateaus and drops at each phase
        change.

        Args:
            checkpoints: List of model checkpoints in training order.
            loss_fn: Loss function (must work on all checkpoints).

        Returns:
            List of LLC estimates, one per checkpoint.
        """
        estimates = []
        for i, cp in enumerate(checkpoints):
            logger.info("Estimating LLC at checkpoint %d/%d", i + 1, len(checkpoints))
            result = self.estimate(cp, loss_fn)
            estimates.append(result.llc_estimate)
        return estimates
