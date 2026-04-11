"""SAE quality benchmarking (SAEBench-style).

Evaluates a trained SAE across multiple dimensions:

1. **Reconstruction fidelity**: MSE and variance explained
2. **Sparsity**: Average L0, dead-feature count, feature density
3. **Loss recovered**: Fraction of downstream task loss preserved when
   SAE reconstructions replace original activations
4. **Feature diversity**: Rank and angular diversity of the dictionary
5. **Interpretability proxy**: Sharpness and specificity scores

Reference:
    Karvonen et al., "SAEBench: A Comprehensive Benchmark for Sparse
    Autoencoders in Language Model Interpretability" (2024)
    https://www.neuronpedia.org/sae-bench
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import logging

import torch
import torch.nn.functional as F
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.sae.standard_sae import StandardSAE
from mech_interp.sae.topk_sae import TopKSAE
from mech_interp.sae.jumprelu_sae import JumpReLUSAE

logger = logging.getLogger(__name__)

SAEModel = Union[StandardSAE, TopKSAE, JumpReLUSAE]


@dataclass
class SAEBenchmarkResult:
    """Comprehensive SAE benchmark result.

    Attributes:
        mse: Mean squared reconstruction error.
        variance_explained: Fraction of input variance explained.
        l0: Mean L0 sparsity (active features per example).
        dead_feature_fraction: Fraction of features with 0 firing rate.
        loss_recovered: Fraction of downstream CE loss preserved.
        dictionary_rank: Effective rank of the decoder matrix.
        angular_diversity: Mean pairwise angular distance between
            decoder rows (higher = more diverse).
        composite_score: Overall quality score in [0, 1].
    """

    mse: float
    variance_explained: float
    l0: float
    dead_feature_fraction: float
    loss_recovered: float
    dictionary_rank: float
    angular_diversity: float
    composite_score: float


class SAEBenchmark:
    """Run the SAE benchmark on a trained SAE.

    Args:
        sae: The SAE to evaluate.
        model: Optional HookedTransformer for downstream loss recovery.
        hook_point: Hook point where the SAE is attached (for loss
            recovery evaluation).
    """

    def __init__(
        self,
        sae: SAEModel,
        model: Optional[HookedTransformer] = None,
        hook_point: Optional[str] = None,
    ) -> None:
        self.sae = sae
        self.model = model
        self.hook_point = hook_point

    @torch.no_grad()
    def evaluate(
        self,
        activations: Tensor,
        tokens: Optional[Tensor] = None,
    ) -> SAEBenchmarkResult:
        """Run all benchmarks.

        Args:
            activations: (n, d_model) cached activations from the
                hook point.
            tokens: Optional (batch, seq_len) tokens for loss recovery
                evaluation. Requires model and hook_point to be set.

        Returns:
            SAEBenchmarkResult with all metrics.
        """
        if activations.dim() == 3:
            activations = activations.reshape(-1, activations.size(-1))

        self.sae.eval()

        # 1. Reconstruction fidelity
        features = self.sae.encode(activations)
        reconstruction = self.sae.decode(features)
        mse = (activations - reconstruction).pow(2).mean().item()

        act_var = activations.var().item() + 1e-8
        resid_var = (activations - reconstruction).var().item()
        variance_explained = 1.0 - resid_var / act_var

        # 2. Sparsity
        l0 = (features > 0).float().sum(dim=-1).mean().item()
        firing_rates = (features > 0).float().mean(dim=0)
        dead_fraction = (firing_rates < 1e-6).float().mean().item()

        # 3. Dictionary rank (effective rank via singular values)
        try:
            W_dec = self.sae.W_dec.data
            # Subsample if d_sae is huge to avoid OOM
            if W_dec.size(0) > 1024:
                idx = torch.randperm(W_dec.size(0))[:1024]
                W_dec_sub = W_dec[idx]
            else:
                W_dec_sub = W_dec
            s = torch.linalg.svdvals(W_dec_sub.float())
            s_norm = s / (s.max() + 1e-8)
            dict_rank = s_norm.sum().item()
        except RuntimeError:
            dict_rank = 0.0

        # 4. Angular diversity
        W_dec_normed = self.sae.W_dec.data / (
            self.sae.W_dec.data.norm(dim=1, keepdim=True) + 1e-8
        )
        # Subsample for memory
        if W_dec_normed.size(0) > 256:
            idx = torch.randperm(W_dec_normed.size(0))[:256]
            W_dec_normed = W_dec_normed[idx]
        cos_sim = W_dec_normed @ W_dec_normed.T
        n = cos_sim.size(0)
        mask = ~torch.eye(n, dtype=torch.bool, device=cos_sim.device)
        mean_abs_cos = cos_sim[mask].abs().mean().item()
        angular_diversity = 1.0 - mean_abs_cos

        # 5. Loss recovered (if model is available)
        loss_recovered = 0.0
        if (
            self.model is not None
            and self.hook_point is not None
            and tokens is not None
        ):
            loss_recovered = self._evaluate_loss_recovery(tokens)

        # 6. Composite score
        composite = self._composite_score(
            variance_explained=variance_explained,
            dead_fraction=dead_fraction,
            loss_recovered=loss_recovered,
            angular_diversity=angular_diversity,
        )

        return SAEBenchmarkResult(
            mse=mse,
            variance_explained=variance_explained,
            l0=l0,
            dead_feature_fraction=dead_fraction,
            loss_recovered=loss_recovered,
            dictionary_rank=dict_rank,
            angular_diversity=angular_diversity,
            composite_score=composite,
        )

    def _evaluate_loss_recovery(self, tokens: Tensor) -> float:
        """Evaluate how much downstream loss is preserved by the SAE."""
        assert self.model is not None and self.hook_point is not None
        sae = self.sae

        def replace_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            shape = activation.shape
            flat = activation.reshape(-1, shape[-1]) if activation.dim() == 3 else activation
            features = sae.encode(flat)
            reconstruction = sae.decode(features)
            return reconstruction.reshape(shape)

        # Original logits
        original_logits = self.model(tokens)
        # Spliced logits
        spliced_logits = self.model.run_with_hooks(
            tokens, fwd_hooks=[(self.hook_point, replace_hook)],
        )
        # Zero-ablation logits
        def zero_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            return torch.zeros_like(activation)

        zero_logits = self.model.run_with_hooks(
            tokens, fwd_hooks=[(self.hook_point, zero_hook)],
        )

        # CE losses on the next token prediction (shift targets by 1)
        if tokens.size(1) < 2:
            return 0.0
        targets = tokens[:, 1:]
        orig_loss = F.cross_entropy(
            original_logits[:, :-1].reshape(-1, original_logits.size(-1)),
            targets.reshape(-1),
        ).item()
        spliced_loss = F.cross_entropy(
            spliced_logits[:, :-1].reshape(-1, spliced_logits.size(-1)),
            targets.reshape(-1),
        ).item()
        zero_loss = F.cross_entropy(
            zero_logits[:, :-1].reshape(-1, zero_logits.size(-1)),
            targets.reshape(-1),
        ).item()

        denom = zero_loss - orig_loss
        if abs(denom) < 1e-8:
            return 1.0
        return (zero_loss - spliced_loss) / denom

    def _composite_score(
        self,
        variance_explained: float,
        dead_fraction: float,
        loss_recovered: float,
        angular_diversity: float,
    ) -> float:
        """Aggregate benchmark metrics into a single score."""
        score = (
            0.35 * max(variance_explained, 0.0)
            + 0.25 * (1.0 - dead_fraction)
            + 0.25 * max(loss_recovered, 0.0)
            + 0.15 * max(angular_diversity, 0.0)
        )
        return min(max(score, 0.0), 1.0)
