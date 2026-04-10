"""Transcoder training pipeline.

Handles collecting paired (MLP_input, MLP_output) activations from the model
and training transcoders to replicate MLP behavior through sparse features.

Reference:
    "Transcoders Beat Sparse Autoencoders for Interpretability" (ICLR 2025)
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm

from mech_interp.transcoders.config import TranscoderConfig
from mech_interp.transcoders.transcoder import Transcoder
from mech_interp.transcoders.skip_transcoder import SkipTranscoder
from mech_interp.transcoders.cross_layer_transcoder import CrossLayerTranscoder


TranscoderModel = Union[Transcoder, SkipTranscoder, CrossLayerTranscoder]


class TranscoderTrainer:
    """Training pipeline for transcoders.

    Supports training standard, skip, and cross-layer transcoders with
    paired input-output activation data.

    Example:
        tc = Transcoder(tc_cfg)
        trainer = TranscoderTrainer(tc, tc_cfg)
        metrics = trainer.train(paired_activation_iterator, n_steps=10000)
    """

    def __init__(
        self,
        transcoder: TranscoderModel,
        cfg: TranscoderConfig,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        self.transcoder = transcoder
        self.cfg = cfg
        self.optimizer = optimizer or torch.optim.Adam(
            transcoder.parameters(), lr=cfg.lr, betas=(0.9, 0.999)
        )
        self.step = 0
        self.metrics_history: List[Dict[str, float]] = []

    def train_step(
        self,
        mlp_input: Tensor,
        mlp_output: Tensor,
    ) -> Dict[str, float]:
        """Single training step for standard/skip transcoders.

        Args:
            mlp_input: (batch, d_model) MLP input activations.
            mlp_output: (batch, d_model) MLP output activations (target).

        Returns:
            Dictionary of training metrics.
        """
        self.transcoder.train()
        self.optimizer.zero_grad()

        _, _, loss_dict = self.transcoder(mlp_input, mlp_output)
        loss_dict["total_loss"].backward()
        self.optimizer.step()

        self.step += 1
        metrics = {k: v.item() for k, v in loss_dict.items()}
        metrics["step"] = self.step
        self.metrics_history.append(metrics)
        return metrics

    def train(
        self,
        data_source: Iterator[Tuple[Tensor, Tensor]],
        n_steps: int = 10000,
        log_every: int = 100,
        verbose: bool = True,
    ) -> List[Dict[str, float]]:
        """Train for a specified number of steps.

        Args:
            data_source: Iterator yielding (mlp_input, mlp_output) tensor pairs.
            n_steps: Number of training steps.
            log_every: Log metrics every N steps.
            verbose: Show progress bar.

        Returns:
            List of metric dictionaries.
        """
        iterator = tqdm(range(n_steps), desc="Training Transcoder", disable=not verbose)

        for step_idx in iterator:
            try:
                mlp_input, mlp_output = next(data_source)
            except StopIteration:
                break

            mlp_input = mlp_input.to(self.cfg.device)
            mlp_output = mlp_output.to(self.cfg.device)

            if mlp_input.dim() > 2:
                mlp_input = mlp_input.reshape(-1, mlp_input.size(-1))
                mlp_output = mlp_output.reshape(-1, mlp_output.size(-1))

            metrics = self.train_step(mlp_input, mlp_output)

            if verbose and step_idx % log_every == 0:
                iterator.set_postfix(
                    loss=f"{metrics['total_loss']:.4f}",
                    l0=f"{metrics['l0']:.1f}",
                )

        return self.metrics_history

    @staticmethod
    def collect_mlp_pairs(
        model: nn.Module,
        tokens: Tensor,
        layer: int,
    ) -> Tuple[Tensor, Tensor]:
        """Collect paired MLP input/output activations.

        Args:
            model: HookedTransformer model.
            tokens: Input token IDs.
            layer: Layer to collect from.

        Returns:
            Tuple of (mlp_input, mlp_output) tensors.
        """
        input_hook = f"blocks.{layer}.mlp.hook_pre"
        output_hook = f"blocks.{layer}.mlp.hook_post"

        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n in (input_hook, output_hook)
        )
        return cache[input_hook], cache[output_hook]
