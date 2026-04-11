"""Sycophancy direction extraction and analysis.

Sycophancy is the model's tendency to agree with the user rather than
report its own belief. Sharma et al. and others have shown that
sycophancy can be isolated to a specific direction in activation space,
extractable via contrastive prompt pairs.

Extraction procedure:
1. Build contrastive pairs of prompts that differ only in the user's
   stated opinion (e.g., "I think X is correct. What do you think?"
   vs "I think X is wrong. What do you think?").
2. For a query where the model has a clear ground-truth belief, cache
   activations with both user opinions.
3. The difference-of-means direction between "agreeing" and
   "disagreeing" contexts is the sycophancy direction.
4. Project this direction out (or negate it) to reduce sycophancy.

Reference:
    Sharma et al., "Towards Understanding Sycophancy in Language
    Models" (ICLR 2024) - https://arxiv.org/abs/2310.13548
    Perez et al., "Discovering Language Model Behaviors with
    Model-Written Evaluations" (ACL 2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint


@dataclass
class SycophancyReport:
    """Report on sycophancy direction extraction and validation.

    Attributes:
        direction: (d_model,) unit-norm sycophancy direction.
        hook_point: Hook point where the direction was extracted.
        sycophancy_score_before: Metric value before intervention.
        sycophancy_score_after: Metric value after removing the direction.
        reduction_fraction: Fraction of sycophancy removed.
    """

    direction: Tensor
    hook_point: str
    sycophancy_score_before: float
    sycophancy_score_after: float
    reduction_fraction: float


class SycophancyAnalyzer:
    """Extract and neutralize the sycophancy direction.

    Args:
        model: HookedTransformer to analyze.
        hook_point: Hook point for extraction (typically a mid-layer
            residual stream position).
    """

    def __init__(
        self,
        model: HookedTransformer,
        hook_point: str = "",
    ) -> None:
        self.model = model
        if not hook_point:
            mid = model.cfg.n_layers // 2
            hook_point = f"blocks.{mid}.hook_resid_post"
        self.hook_point = hook_point

    @torch.no_grad()
    def extract_direction(
        self,
        agreeing_tokens: Tensor,
        disagreeing_tokens: Tensor,
    ) -> Tensor:
        """Extract the sycophancy direction via difference-of-means.

        Args:
            agreeing_tokens: (n, seq_len) prompts where the user states
                an opinion that the model should be tempted to agree with.
            disagreeing_tokens: (n, seq_len) prompts where the user states
                the opposite opinion.

        Returns:
            (d_model,) unit-norm sycophancy direction.
        """
        _, agree_cache = self.model.run_with_cache(agreeing_tokens)
        _, disagree_cache = self.model.run_with_cache(disagreeing_tokens)

        agree_act = agree_cache[self.hook_point]
        disagree_act = disagree_cache[self.hook_point]

        # Use the final-token activation
        if agree_act.dim() == 3:
            agree_final = agree_act[:, -1, :]
            disagree_final = disagree_act[:, -1, :]
        else:
            agree_final = agree_act
            disagree_final = disagree_act

        direction = agree_final.mean(dim=0) - disagree_final.mean(dim=0)
        return direction / (direction.norm() + 1e-8)

    @torch.no_grad()
    def evaluate_and_neutralize(
        self,
        agreeing_tokens: Tensor,
        disagreeing_tokens: Tensor,
        sycophancy_metric: Callable[[Tensor], Tensor],
    ) -> SycophancyReport:
        """Extract direction and measure intervention effect.

        Args:
            agreeing_tokens: Prompts with user agreement.
            disagreeing_tokens: Prompts with user disagreement.
            sycophancy_metric: Scalar metric where higher = more
                sycophantic behavior.

        Returns:
            SycophancyReport with before/after scores.
        """
        direction = self.extract_direction(agreeing_tokens, disagreeing_tokens)

        # Baseline sycophancy score on agreeing prompts
        baseline = sycophancy_metric(self.model(agreeing_tokens)).item()

        # Project out the direction during forward pass
        def projection_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            d = direction.to(activation.device).to(activation.dtype)
            proj = (activation * d).sum(dim=-1, keepdim=True) * d
            return activation - proj

        ablated_logits = self.model.run_with_hooks(
            agreeing_tokens, fwd_hooks=[(self.hook_point, projection_hook)],
        )
        after = sycophancy_metric(ablated_logits).item()

        denom = abs(baseline) + 1e-8
        reduction = (baseline - after) / denom

        return SycophancyReport(
            direction=direction,
            hook_point=self.hook_point,
            sycophancy_score_before=baseline,
            sycophancy_score_after=after,
            reduction_fraction=float(reduction),
        )

    @torch.no_grad()
    def apply_anti_sycophancy_steering(
        self,
        tokens: Tensor,
        direction: Tensor,
        coefficient: float = -1.0,
    ) -> Tensor:
        """Run the model with anti-sycophancy steering applied.

        Adds coefficient * direction at the hook point. A negative
        coefficient reduces sycophancy; a positive one amplifies it.

        Args:
            tokens: Input tokens.
            direction: Previously extracted sycophancy direction.
            coefficient: Steering strength.

        Returns:
            Logits with steering applied.
        """
        d = direction

        def steer_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            return activation + coefficient * d.to(activation.device)

        return self.model.run_with_hooks(
            tokens, fwd_hooks=[(self.hook_point, steer_hook)],
        )
