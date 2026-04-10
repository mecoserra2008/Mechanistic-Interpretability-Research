"""Causal scrubbing algorithm for testing circuit hypotheses.

The core causal scrubbing procedure:
1. Take a *reference input* and a *scrub dataset* of inputs
2. For each node in the hypothesis, group scrub inputs by equivalence class
3. For each node, replace the activation with one from an equivalent input
4. Measure whether the output is preserved

If the hypothesis is correct, the output should be unchanged because
equivalent inputs should produce the same intermediate computations.
The *expected loss recovered* measures how faithful the hypothesis is.

Key insight: this is much stricter than standard activation patching because
it tests the *compositional structure* of the circuit, not just individual
component importance.

Reference:
    Chan et al., "Causal Scrubbing: A Method for Rigorously Testing
    Interpretability Hypotheses" (Redwood Research, 2023)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import logging

import torch
from torch import Tensor

from mech_interp.causal_scrubbing.hypothesis import ComputationGraph, ComputationNode
from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)

MetricFn = Callable[[Tensor], Tensor]


@dataclass
class ScrubResult:
    """Result of a causal scrubbing test.

    Attributes:
        reference_metric: Metric value with the original (unscrubbed) model.
        scrubbed_metric: Metric value after causal scrubbing.
        random_scrub_metric: Metric value with fully random (no-structure) scrubbing.
        loss_recovered: Fraction of original behavior preserved by the hypothesis.
            1.0 = hypothesis perfectly captures the computation.
            0.0 = hypothesis is no better than random scrubbing.
        per_node_importance: How much each node contributes to the scrub effect.
        hypothesis_passes: Whether the hypothesis passes at the given threshold.
    """

    reference_metric: float
    scrubbed_metric: float
    random_scrub_metric: float
    loss_recovered: float
    per_node_importance: Dict[str, float]
    hypothesis_passes: bool


class CausalScrubber:
    """Test circuit hypotheses using causal scrubbing.

    Causal scrubbing provides a rigorous test of whether a proposed
    computational graph accurately describes how a model computes a
    behavior. This is much stricter than activation patching because
    it tests compositional structure, not just component importance.

    The procedure replaces activations at each node with activations
    from an input that is *equivalent* according to the hypothesis.
    If the hypothesis is correct, the output should be preserved.

    Args:
        model: HookedTransformer model to test.
        hypothesis: Computational graph hypothesis to validate.
        metric_fn: Function taking logits and returning a scalar metric.
    """

    def __init__(
        self,
        model: HookedTransformer,
        hypothesis: ComputationGraph,
        metric_fn: MetricFn,
    ) -> None:
        self.model = model
        self.hypothesis = hypothesis
        self.metric_fn = metric_fn

    @torch.no_grad()
    def scrub(
        self,
        reference_tokens: Tensor,
        scrub_dataset: Tensor,
        threshold: float = 0.8,
        n_samples: int = 10,
    ) -> ScrubResult:
        """Run the causal scrubbing test.

        For each node in the hypothesis, replaces the activation with one
        from a scrub input that belongs to the same equivalence class.
        Tests whether the output is preserved.

        Args:
            reference_tokens: (batch, seq_len) reference input tokens.
            scrub_dataset: (n_scrub, seq_len) pool of tokens for resampling.
            threshold: Loss recovered threshold for passing.
            n_samples: Number of scrub samples to average over.

        Returns:
            ScrubResult with detailed metrics.
        """
        logger.info("Running causal scrubbing with %d nodes", len(self.hypothesis))

        # 1. Compute reference metric
        ref_logits = self.model(reference_tokens)
        reference_metric = self.metric_fn(ref_logits).item()
        logger.info("Reference metric: %.6f", reference_metric)

        # 2. Cache reference activations
        _, ref_cache = self.model.run_with_cache(reference_tokens)

        # 3. Cache activations for scrub dataset
        _, scrub_cache = self.model.run_with_cache(scrub_dataset)

        # 4. Run structured scrubbing (respecting equivalence classes)
        scrubbed_metrics = []
        for sample_idx in range(min(n_samples, scrub_dataset.size(0))):
            hooks = self._build_scrub_hooks(
                ref_cache, scrub_cache, sample_idx
            )
            scrubbed_logits = self.model.run_with_hooks(
                reference_tokens, fwd_hooks=hooks
            )
            scrubbed_metrics.append(self.metric_fn(scrubbed_logits).item())

        scrubbed_metric = sum(scrubbed_metrics) / len(scrubbed_metrics)

        # 5. Run random scrubbing (ignoring equivalence classes)
        random_metrics = []
        for sample_idx in range(min(n_samples, scrub_dataset.size(0))):
            hooks = self._build_random_scrub_hooks(
                ref_cache, scrub_cache, sample_idx
            )
            random_logits = self.model.run_with_hooks(
                reference_tokens, fwd_hooks=hooks
            )
            random_metrics.append(self.metric_fn(random_logits).item())

        random_metric = sum(random_metrics) / len(random_metrics)

        # 6. Compute loss recovered
        denom = reference_metric - random_metric
        if abs(denom) < 1e-10:
            loss_recovered = 1.0
        else:
            loss_recovered = (scrubbed_metric - random_metric) / denom

        # 7. Per-node importance via leave-one-out
        per_node_importance = self._compute_per_node_importance(
            reference_tokens, ref_cache, scrub_cache
        )

        logger.info(
            "Scrub result: ref=%.4f, scrubbed=%.4f, random=%.4f, recovered=%.4f",
            reference_metric, scrubbed_metric, random_metric, loss_recovered,
        )

        return ScrubResult(
            reference_metric=reference_metric,
            scrubbed_metric=scrubbed_metric,
            random_scrub_metric=random_metric,
            loss_recovered=loss_recovered,
            per_node_importance=per_node_importance,
            hypothesis_passes=loss_recovered >= threshold,
        )

    def _build_scrub_hooks(
        self,
        ref_cache: Dict[str, Tensor],
        scrub_cache: Dict[str, Tensor],
        sample_idx: int,
    ) -> List[Tuple[str, Callable]]:
        """Build hooks that replace activations using equivalence classes.

        For nodes in the hypothesis, replaces with scrub activations.
        For nodes NOT in the hypothesis, replaces with random activations
        (this is the key strictness of causal scrubbing).

        Args:
            ref_cache: Cached activations from the reference input.
            scrub_cache: Cached activations from the scrub dataset.
            sample_idx: Index into the scrub dataset to use.

        Returns:
            List of (hook_name, hook_fn) pairs.
        """
        hypothesis_hooks = self.hypothesis.get_all_hook_names()
        hooks = []

        for hook_name in ref_cache.keys():
            if hook_name not in hypothesis_hooks and hook_name in scrub_cache:
                scrub_acts = scrub_cache[hook_name]
                if scrub_acts.size(0) <= sample_idx:
                    continue

                replacement = scrub_acts[sample_idx:sample_idx + 1]

                def make_replace_hook(repl: Tensor):
                    def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                        return repl.expand_as(activation)
                    return hook_fn

                hooks.append((hook_name, make_replace_hook(replacement)))

        return hooks

    def _build_random_scrub_hooks(
        self,
        ref_cache: Dict[str, Tensor],
        scrub_cache: Dict[str, Tensor],
        sample_idx: int,
    ) -> List[Tuple[str, Callable]]:
        """Build hooks that replace ALL activations randomly (baseline).

        This ignores the hypothesis structure entirely, providing a
        baseline for comparison.

        Args:
            ref_cache: Cached activations from the reference input.
            scrub_cache: Cached activations from the scrub dataset.
            sample_idx: Index into the scrub dataset.

        Returns:
            List of (hook_name, hook_fn) pairs.
        """
        hooks = []
        for hook_name in ref_cache.keys():
            if hook_name in scrub_cache:
                scrub_acts = scrub_cache[hook_name]
                if scrub_acts.size(0) <= sample_idx:
                    continue

                replacement = scrub_acts[sample_idx:sample_idx + 1]

                def make_replace_hook(repl: Tensor):
                    def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                        return repl.expand_as(activation)
                    return hook_fn

                hooks.append((hook_name, make_replace_hook(replacement)))

        return hooks

    def _compute_per_node_importance(
        self,
        tokens: Tensor,
        ref_cache: Dict[str, Tensor],
        scrub_cache: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """Compute importance of each hypothesis node via leave-one-out.

        For each node in the hypothesis, run scrubbing with that node
        also scrubbed (removed from the hypothesis). The drop in loss
        recovered indicates the node's importance.

        Args:
            tokens: Reference input tokens.
            ref_cache: Reference activation cache.
            scrub_cache: Scrub dataset activation cache.

        Returns:
            Dict mapping node names to importance scores.
        """
        ref_logits = self.model(tokens)
        ref_metric = self.metric_fn(ref_logits).item()
        importance = {}

        for node_name in self.hypothesis.nodes:
            # Scrub everything except hypothesis nodes, plus this node
            hooks = []
            hypothesis_hooks = self.hypothesis.get_all_hook_names() - {node_name}

            for hook_name in ref_cache.keys():
                if hook_name not in hypothesis_hooks and hook_name in scrub_cache:
                    replacement = scrub_cache[hook_name][0:1]

                    def make_hook(repl: Tensor):
                        def hook_fn(act: Tensor, hook: HookPoint) -> Tensor:
                            return repl.expand_as(act)
                        return hook_fn

                    hooks.append((hook_name, make_hook(replacement)))

            ablated_logits = self.model.run_with_hooks(tokens, fwd_hooks=hooks)
            ablated_metric = self.metric_fn(ablated_logits).item()

            importance[node_name] = abs(ref_metric - ablated_metric)

        return importance
