"""SAE training pipeline.

Handles the end-to-end training of sparse autoencoders on model activations,
including activation collection, optimization, decoder normalization, and
metric tracking.

Reference:
    Training methodology follows "Towards Monosemanticity" (Anthropic, 2023)
    and SAELens (Bloom et al., 2024).
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm

from mech_interp.sae.config import SAEConfig
from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE


SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


class SAETrainer:
    """Training pipeline for Sparse Autoencoders.

    Supports training StandardSAE, TopKSAE, and JumpReLUSAE variants with
    configurable optimization, learning rate scheduling, and metric tracking.

    Example:
        sae = StandardSAE(sae_cfg)
        trainer = SAETrainer(sae, sae_cfg)
        metrics = trainer.train(activation_iterator, n_steps=10000)
    """

    def __init__(
        self,
        sae: SAEModel,
        cfg: SAEConfig,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        self.sae = sae
        self.cfg = cfg
        self.optimizer = optimizer or torch.optim.Adam(
            sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999)
        )
        self.step = 0
        self.metrics_history: List[Dict[str, float]] = []

    def train_step(self, activations: Tensor) -> Dict[str, float]:
        """Perform a single training step.

        Args:
            activations: (batch, d_model) tensor of model activations.

        Returns:
            Dictionary of training metrics for this step.
        """
        self.sae.train()
        self.optimizer.zero_grad()

        x_hat, features, loss_dict = self.sae(activations)

        loss_dict["total_loss"].backward()

        # Remove parallel component of decoder gradient (keeps decoder normalized)
        if hasattr(self.sae, "remove_parallel_decoder_grad"):
            self.sae.remove_parallel_decoder_grad()

        self.optimizer.step()

        # Normalize decoder columns after step
        if self.cfg.normalize_decoder and hasattr(self.sae, "_normalize_decoder"):
            self.sae._normalize_decoder()

        self.step += 1

        # Convert to plain floats for logging
        metrics = {k: v.item() for k, v in loss_dict.items()}
        metrics["step"] = self.step
        self.metrics_history.append(metrics)

        return metrics

    def train(
        self,
        activation_source: Iterator[Tensor],
        n_steps: int = 10000,
        log_every: int = 100,
        verbose: bool = True,
    ) -> List[Dict[str, float]]:
        """Train the SAE for a specified number of steps.

        Args:
            activation_source: Iterator yielding (batch, d_model) activation tensors.
            n_steps: Number of training steps.
            log_every: Log metrics every N steps.
            verbose: Whether to show progress bar.

        Returns:
            List of metric dictionaries, one per step.
        """
        iterator = tqdm(range(n_steps), desc="Training SAE", disable=not verbose)

        for step_idx in iterator:
            try:
                batch = next(activation_source)
            except StopIteration:
                break

            batch = batch.to(self.cfg.device)
            if batch.dim() > 2:
                # Flatten sequence dimension: (batch, seq, d_model) -> (batch*seq, d_model)
                batch = batch.reshape(-1, batch.size(-1))

            metrics = self.train_step(batch)

            if verbose and step_idx % log_every == 0:
                iterator.set_postfix(
                    loss=f"{metrics['total_loss']:.4f}",
                    l0=f"{metrics['l0']:.1f}",
                    mse=f"{metrics['mse_loss']:.4f}",
                )

        return self.metrics_history

    @staticmethod
    def collect_activations(
        model: nn.Module,
        tokens: Tensor,
        hook_name: str,
    ) -> Tensor:
        """Collect activations from a specific hook point in a model.

        Args:
            model: A HookedTransformer or similar model.
            tokens: Input token IDs.
            hook_name: Name of the hook point to collect from.

        Returns:
            Activation tensor from the specified hook point.
        """
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )
        return cache[hook_name]
