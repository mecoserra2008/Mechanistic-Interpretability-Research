"""Concrete Dropout: learnable dropout rates for calibrated uncertainty.

Standard dropout uses a fixed rate. Concrete Dropout uses the Concrete
(Gumbel-Softmax) relaxation to make the dropout rate a learnable
parameter, optimized jointly with the model weights. This gives
calibrated uncertainty estimates via MC-dropout at inference time.

Reference:
    Gal, Hron, Kendall, "Concrete Dropout" (NeurIPS 2017)
    https://arxiv.org/abs/1705.07832
"""

from __future__ import annotations

from typing import Optional

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ConcreteDropout(nn.Module):
    """Dropout with a learnable rate via the Concrete relaxation.

    Args:
        weight_regularizer: Prior precision for weights.
        dropout_regularizer: Prior precision for dropout probability.
        init_min: Lower bound on initial dropout rate.
        init_max: Upper bound on initial dropout rate.
        temperature: Concrete distribution temperature.
    """

    def __init__(
        self,
        weight_regularizer: float = 1e-6,
        dropout_regularizer: float = 1e-5,
        init_min: float = 0.1,
        init_max: float = 0.1,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.weight_regularizer = weight_regularizer
        self.dropout_regularizer = dropout_regularizer
        self.temperature = temperature

        init_min = math.log(init_min) - math.log(1.0 - init_min)
        init_max = math.log(init_max) - math.log(1.0 - init_max)
        self.p_logit = nn.Parameter(
            torch.empty(1).uniform_(init_min, init_max),
        )

    def _concrete_mask(self, shape, device: torch.device) -> Tensor:
        """Sample a Concrete-relaxed Bernoulli dropout mask."""
        eps = 1e-7
        unif = torch.rand(shape, device=device)
        drop_prob = torch.sigmoid(self.p_logit)
        logits = (
            (drop_prob + eps).log()
            - (1.0 - drop_prob + eps).log()
            + (unif + eps).log()
            - (1.0 - unif + eps).log()
        )
        return 1.0 - torch.sigmoid(logits / self.temperature)

    def forward(
        self, x: Tensor, layer: Optional[nn.Module] = None,
    ) -> Tensor:
        """Apply concrete dropout to x (or to a layer's output).

        Args:
            x: (batch, ..., features) input.
            layer: Optional nn.Module to apply after dropout.

        Returns:
            Dropout-scaled tensor.
        """
        p = torch.sigmoid(self.p_logit)
        retain_prob = 1.0 - p
        mask = self._concrete_mask(x.shape, x.device)
        x_dropped = x * mask / retain_prob
        if layer is not None:
            return layer(x_dropped)
        return x_dropped

    def regularization(self, layer: nn.Module) -> Tensor:
        """Concrete dropout regularization contribution.

        This should be added to the training loss to jointly optimize
        the dropout rate along with the weights.

        Args:
            layer: The layer whose weights are affected by this dropout.

        Returns:
            Scalar regularization loss.
        """
        p = torch.sigmoid(self.p_logit)
        eps = 1e-7

        weight_sum = sum(
            param.pow(2).sum() for param in layer.parameters()
        )
        weight_reg = self.weight_regularizer * weight_sum / (1.0 - p + eps)

        dropout_reg = (
            self.dropout_regularizer
            * (p * (p + eps).log() + (1.0 - p) * (1.0 - p + eps).log())
        )
        n_inputs = sum(
            param.numel() for param in layer.parameters()
            if param.requires_grad
        )
        dropout_reg = dropout_reg * n_inputs
        return weight_reg + dropout_reg
