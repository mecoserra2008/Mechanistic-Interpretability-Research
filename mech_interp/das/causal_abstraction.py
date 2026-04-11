"""Causal abstraction verification.

Given a high-level causal graph (a set of abstract variables and how
they relate) and a low-level neural network, causal abstraction asks:
does the low-level network implement the high-level graph?

A low-level network L implements a high-level graph H via abstraction
alpha if:
    For every pair of inputs (x1, x2), swapping the low-level
    representation of variable V at alpha^-1(V) between x1 and x2
    produces the same output as swapping V in H.

This module provides a verifier that takes a DAS-style alignment (a
subspace or mask) and checks whether the alignment is consistent with
the high-level graph's causal structure across a test set.

Reference:
    Geiger et al., "Causal Abstractions of Neural Networks" (NeurIPS 2021)
    https://arxiv.org/abs/2106.02997
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint


@dataclass
class AbstractionReport:
    """Report on causal abstraction verification.

    Attributes:
        n_tests: Total number of test input pairs.
        n_consistent: Number of pairs where low-level matches high-level.
        consistency_rate: n_consistent / n_tests.
        passes_verification: Whether consistency_rate >= threshold.
        mismatches: List of (index, observed, expected) for failed tests.
    """

    n_tests: int
    n_consistent: int
    consistency_rate: float
    passes_verification: bool = False
    mismatches: List[Tuple[int, float, float]] = field(default_factory=list)


class CausalAbstractionVerifier:
    """Verify that a neural network implements a high-level causal graph.

    Args:
        model: HookedTransformer to verify.
        hook_point: Hook point where the abstraction is applied.
        subspace_mask: (d_model,) boolean or float mask indicating
            which dimensions carry the abstract variable.
    """

    def __init__(
        self,
        model: HookedTransformer,
        hook_point: str,
        subspace_mask: Tensor,
    ) -> None:
        self.model = model
        self.hook_point = hook_point
        self.subspace_mask = subspace_mask.float()

    @torch.no_grad()
    def verify(
        self,
        input_pairs: List[Tuple[Tensor, Tensor]],
        expected_metrics: List[float],
        metric_fn: Callable[[Tensor], Tensor],
        tolerance: float = 0.1,
        consistency_threshold: float = 0.8,
    ) -> AbstractionReport:
        """Run verification on a list of (source, target) input pairs.

        For each pair, perform an interchange intervention along the
        subspace mask and check whether the observed metric matches
        the expected metric from the high-level graph.

        Args:
            input_pairs: List of (source_tokens, target_tokens) pairs.
            expected_metrics: Expected metric value for each pair.
            metric_fn: Metric on logits.
            tolerance: Absolute tolerance for a test to pass.
            consistency_threshold: Minimum consistency rate to pass.

        Returns:
            AbstractionReport with consistency statistics.
        """
        n_consistent = 0
        mismatches: List[Tuple[int, float, float]] = []

        for i, (source, target) in enumerate(input_pairs):
            expected = expected_metrics[i]
            observed = self._interchange_metric(source, target, metric_fn)
            if abs(observed - expected) <= tolerance:
                n_consistent += 1
            else:
                mismatches.append((i, observed, expected))

        n = len(input_pairs)
        rate = n_consistent / max(n, 1)
        return AbstractionReport(
            n_tests=n,
            n_consistent=n_consistent,
            consistency_rate=rate,
            passes_verification=rate >= consistency_threshold,
            mismatches=mismatches,
        )

    def _interchange_metric(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        metric_fn: Callable[[Tensor], Tensor],
    ) -> float:
        """Run an interchange intervention and return the metric."""
        _, source_cache = self.model.run_with_cache(source_tokens)
        source_act = source_cache[self.hook_point]

        mask = self.subspace_mask.to(target_tokens.device)

        def intervention_hook(activation: Tensor, hook: HookPoint) -> Tensor:
            m = mask.view(*([1] * (activation.dim() - 1)), -1)
            src = source_act
            if src.shape != activation.shape:
                if src.numel() == activation.numel():
                    src = src.view_as(activation)
                else:
                    src = src.mean(dim=0, keepdim=True).expand_as(activation)
            return activation * (1.0 - m) + src * m

        logits = self.model.run_with_hooks(
            target_tokens, fwd_hooks=[(self.hook_point, intervention_hook)],
        )
        return metric_fn(logits).item()
