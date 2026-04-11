"""Information-theoretic probing with Minimum Description Length (MDL).

Standard probing classifiers report accuracy, which conflates two very
different phenomena: (1) the representation genuinely encodes the target
property, and (2) the probe has enough capacity to memorize the labels.

MDL probing replaces accuracy with *description length* - the number of
bits required to transmit the labels given the representations. If the
representations encode the property, a good probe can compress the labels
significantly below the uniform-label baseline; if they don't, even a
powerful probe gains little.

Two MDL estimation methods are implemented:

1. **Online (prequential) code**: Train the probe on prefixes of the
   dataset of exponentially-growing size (2^0, 2^1, 2^2, ...) and compute
   the cumulative log-loss on the next block. The total codelength is
   the sum of these prequential losses plus a uniform baseline for the
   first example.

2. **Variational code**: Use a KL-regularized probe (a simple Bayesian
   neural network) whose description length is the sum of the cross-entropy
   loss and the KL divergence between the learned posterior and a
   prior.

The **compression ratio** is:
    compression = uniform_codelength / probe_codelength
and is the key interpretable metric: > 1 means the representation helps.

Reference:
    Voita & Titov, "Information-Theoretic Probing with Minimum
    Description Length" (EMNLP 2020) - https://arxiv.org/abs/2003.12298
    Pimentel et al., "Information-Theoretic Probing for Linguistic
    Structure" (ACL 2020) - https://arxiv.org/abs/2004.03061
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass
class MDLReport:
    """Report from an MDL probing experiment.

    Attributes:
        uniform_codelength: Codelength of the uniform-label baseline (bits).
        probe_codelength: Total codelength under the probe (bits).
        compression_ratio: uniform_codelength / probe_codelength; > 1 means
            the representation encodes the property.
        prequential_losses: Per-block prequential losses (online MDL).
        block_sizes: Dataset prefix sizes used for online MDL.
        accuracy: Final accuracy of the probe for reference.
        codelength_reduction_bits: How many bits were saved vs uniform.
    """

    uniform_codelength: float
    probe_codelength: float
    compression_ratio: float
    prequential_losses: List[float] = field(default_factory=list)
    block_sizes: List[int] = field(default_factory=list)
    accuracy: float = 0.0
    codelength_reduction_bits: float = 0.0


class MDLProbe:
    """Minimum description length probing.

    Computes online (prequential) and variational codelengths for a
    linear probe trained on activations. This distinguishes genuine
    representation-encoded information from probe memorization.

    Args:
        d_model: Activation dimension.
        n_classes: Number of target classes.
        lr: Learning rate.
        device: Torch device.
    """

    def __init__(
        self,
        d_model: int,
        n_classes: int,
        lr: float = 1e-2,
        device: str = "cpu",
    ) -> None:
        self.d_model = d_model
        self.n_classes = n_classes
        self.lr = lr
        self.device = device

    def online_code(
        self,
        activations: Tensor,
        labels: Tensor,
        block_fraction: float = 2.0,
        min_block: int = 10,
        epochs_per_block: int = 30,
    ) -> MDLReport:
        """Compute the online / prequential codelength.

        The prequential code trains the probe on progressively larger
        prefixes of the dataset and uses each trained probe to encode the
        next block. The cumulative codelength is the sum of per-block
        log-losses (converted to bits).

        Args:
            activations: (n_samples, d_model) activation tensor.
            labels: (n_samples,) integer labels.
            block_fraction: Geometric factor for prefix sizes (default 2x).
            min_block: Minimum initial block size.
            epochs_per_block: Training epochs for each block's probe.

        Returns:
            MDLReport with prequential codelength and compression ratio.
        """
        activations = activations.to(self.device)
        labels = labels.to(self.device)
        n = activations.size(0)

        # Shuffle for a fair stream order
        perm = torch.randperm(n, device=self.device)
        activations = activations[perm]
        labels = labels[perm]

        # Uniform baseline: each label costs log2(n_classes) bits
        uniform_code = n * math.log2(max(self.n_classes, 2))

        # Build prefix block boundaries: min_block, min_block*block_fraction, ...
        block_bounds: List[int] = []
        current = min_block
        while current < n:
            block_bounds.append(int(current))
            current = int(current * block_fraction) if block_fraction > 1 else current + min_block
            if current <= block_bounds[-1]:
                break
        if not block_bounds or block_bounds[-1] < n:
            block_bounds.append(n)

        total_bits = math.log2(max(self.n_classes, 2)) * min(min_block, n)
        prequential_losses: List[float] = []
        block_sizes: List[int] = []
        final_probe: Optional[nn.Linear] = None

        prev_bound = min(min_block, n)
        for bound in block_bounds:
            if bound <= prev_bound:
                continue

            # Train a fresh probe on the prefix [:prev_bound]
            probe = nn.Linear(self.d_model, self.n_classes).to(self.device)
            optimizer = torch.optim.Adam(probe.parameters(), lr=self.lr)
            probe.train()
            for _ in range(epochs_per_block):
                optimizer.zero_grad()
                logits = probe(activations[:prev_bound])
                loss = F.cross_entropy(logits, labels[:prev_bound])
                loss.backward()
                optimizer.step()

            # Evaluate on the next block [prev_bound:bound]
            probe.eval()
            with torch.no_grad():
                block_logits = probe(activations[prev_bound:bound])
                block_loss = F.cross_entropy(
                    block_logits,
                    labels[prev_bound:bound],
                    reduction="sum",
                ).item()
            # Convert nats -> bits
            block_bits = block_loss / math.log(2)
            total_bits += block_bits
            prequential_losses.append(block_bits)
            block_sizes.append(bound - prev_bound)

            prev_bound = bound
            final_probe = probe

        # Final accuracy
        accuracy = 0.0
        if final_probe is not None:
            final_probe.eval()
            with torch.no_grad():
                preds = final_probe(activations).argmax(dim=-1)
                accuracy = (preds == labels).float().mean().item()

        compression = uniform_code / max(total_bits, 1e-8)
        return MDLReport(
            uniform_codelength=uniform_code,
            probe_codelength=total_bits,
            compression_ratio=compression,
            prequential_losses=prequential_losses,
            block_sizes=block_sizes,
            accuracy=accuracy,
            codelength_reduction_bits=uniform_code - total_bits,
        )

    def variational_code(
        self,
        activations: Tensor,
        labels: Tensor,
        epochs: int = 100,
        beta: float = 1.0,
    ) -> MDLReport:
        """Compute the variational codelength using a Bayesian probe.

        The variational code is:
            L = H(p(y|x)) + beta * KL(q(w) || p(w))
        where q(w) is a learned Gaussian posterior over probe weights
        and p(w) is a standard-normal prior.

        Args:
            activations: (n_samples, d_model) activation tensor.
            labels: (n_samples,) integer labels.
            epochs: Number of training epochs.
            beta: KL regularization strength.

        Returns:
            MDLReport with variational codelength and compression ratio.
        """
        activations = activations.to(self.device)
        labels = labels.to(self.device)
        n = activations.size(0)

        uniform_code = n * math.log2(max(self.n_classes, 2))

        probe = _VariationalLinearProbe(
            self.d_model, self.n_classes
        ).to(self.device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=self.lr)

        probe.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits, kl = probe(activations)
            ce = F.cross_entropy(logits, labels, reduction="sum")
            loss = ce + beta * kl
            loss.backward()
            optimizer.step()

        # Final codelength: CE (in bits) + KL (in bits)
        probe.eval()
        with torch.no_grad():
            logits, kl = probe(activations)
            ce_nats = F.cross_entropy(logits, labels, reduction="sum").item()
            kl_nats = kl.item()
            total_bits = (ce_nats + kl_nats) / math.log(2)
            accuracy = (logits.argmax(dim=-1) == labels).float().mean().item()

        compression = uniform_code / max(total_bits, 1e-8)
        return MDLReport(
            uniform_codelength=uniform_code,
            probe_codelength=total_bits,
            compression_ratio=compression,
            prequential_losses=[],
            block_sizes=[n],
            accuracy=accuracy,
            codelength_reduction_bits=uniform_code - total_bits,
        )


class _VariationalLinearProbe(nn.Module):
    """Bayesian linear probe with a diagonal Gaussian posterior.

    Used internally by MDLProbe.variational_code. Implements the
    reparameterization trick for a mean-field Gaussian posterior over
    the linear layer's weights, with a standard-normal prior.
    """

    def __init__(self, d_model: int, n_classes: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes
        self.weight_mu = nn.Parameter(torch.randn(n_classes, d_model) * 0.01)
        self.weight_log_sigma = nn.Parameter(torch.full((n_classes, d_model), -3.0))
        self.bias_mu = nn.Parameter(torch.zeros(n_classes))
        self.bias_log_sigma = nn.Parameter(torch.full((n_classes,), -3.0))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Sample weights and return logits plus KL to the prior.

        Args:
            x: (batch, d_model) input activations.

        Returns:
            Tuple of (logits, kl_divergence_nats).
        """
        w_sigma = self.weight_log_sigma.exp()
        b_sigma = self.bias_log_sigma.exp()
        w_eps = torch.randn_like(self.weight_mu)
        b_eps = torch.randn_like(self.bias_mu)
        w = self.weight_mu + w_sigma * w_eps
        b = self.bias_mu + b_sigma * b_eps

        logits = x @ w.T + b

        # KL(N(mu, sigma^2) || N(0, 1)) = 0.5 * (mu^2 + sigma^2 - 1 - 2 log sigma)
        kl_w = 0.5 * (
            self.weight_mu.pow(2)
            + w_sigma.pow(2)
            - 1.0
            - 2.0 * self.weight_log_sigma
        ).sum()
        kl_b = 0.5 * (
            self.bias_mu.pow(2)
            + b_sigma.pow(2)
            - 1.0
            - 2.0 * self.bias_log_sigma
        ).sum()

        return logits, kl_w + kl_b
