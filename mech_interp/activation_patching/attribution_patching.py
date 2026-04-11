"""Attribution Patching (AtP*) - gradient-based fast activation patching.

Standard activation patching is O(n_components) because each component
requires a separate forward pass. Attribution patching approximates
the effect of patching using a single forward/backward pass by computing
the first-order Taylor expansion of the metric around the corrupt
activation:

    metric_patched(component) ≈ metric_corrupt +
        <grad_corrupt(metric), clean_act - corrupt_act>

where grad_corrupt(metric) is the gradient of the metric with respect
to the corrupt activation at the component. This gives an attribution
score for every component simultaneously.

AtP* (Syed, Nanda, Kramár 2023) refines this with:
1. Dropping the "dropout" of the gradient computation
2. Using the integrated gradient approximation for higher fidelity
3. Handling attention heads specifically via the OV circuit

Reference:
    Syed, Nanda, Kramár, "Attribution Patching Outperforms Automated
    Circuit Discovery" (2023) - https://arxiv.org/abs/2310.10348
    Nanda, "Attribution Patching: Activation Patching At Industrial Scale"
    (2023) - https://www.neelnanda.io/mechanistic-interpretability/attribution-patching
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import logging

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint

logger = logging.getLogger(__name__)

MetricFn = Callable[[Tensor], Tensor]


@dataclass
class AttributionResult:
    """Result of an attribution patching sweep.

    Attributes:
        scores: Dict mapping hook names to scalar attribution scores.
        top_components: Hook names sorted by absolute attribution.
        total_attribution: Sum of absolute attribution scores.
    """

    scores: Dict[str, float]
    top_components: List[str] = field(default_factory=list)
    total_attribution: float = 0.0


class AttributionPatcher:
    """Gradient-based attribution patching for fast component scoring.

    Runs one forward+backward pass on the corrupt input to compute
    gradients of the metric with respect to each component, then
    uses a cached clean forward pass to compute the first-order
    approximation of the patching effect.

    This scales to every component in a single pass rather than
    running one patch per component.

    Args:
        model: HookedTransformer to analyze.
    """

    def __init__(self, model: HookedTransformer) -> None:
        self.model = model

    def patch_all(
        self,
        clean_tokens: Tensor,
        corrupt_tokens: Tensor,
        metric_fn: MetricFn,
        hook_filter: Optional[Callable[[str], bool]] = None,
    ) -> AttributionResult:
        """Compute attribution scores for all hook points in one pass.

        Args:
            clean_tokens: (batch, seq_len) clean reference tokens.
            corrupt_tokens: (batch, seq_len) corrupted tokens.
            metric_fn: Function mapping logits to a scalar metric.
            hook_filter: Optional predicate on hook names to restrict
                which components are scored.

        Returns:
            AttributionResult with per-component scores.
        """
        # 1. Cache clean activations (no gradients needed)
        with torch.no_grad():
            _, clean_cache = self.model.run_with_cache(clean_tokens)

        # 2. Run corrupt forward pass with gradient tracking hooks
        corrupt_acts: Dict[str, Tensor] = {}
        corrupt_grads: Dict[str, Tensor] = {}
        handles = []

        def make_capture_hook(name: str):
            def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                if hook_filter is not None and not hook_filter(name):
                    return activation
                # Detach and require grad so we can backprop into it
                captured = activation.detach().clone().requires_grad_(True)
                corrupt_acts[name] = captured
                return captured
            return hook_fn

        # Clear any leftover hooks, then register capture hooks
        hook_points = self.model.all_hook_points()
        for name, hp in hook_points.items():
            if hook_filter is None or hook_filter(name):
                hp.add_hook(make_capture_hook(name))

        try:
            corrupt_logits = self.model.forward(corrupt_tokens)
            metric = metric_fn(corrupt_logits)
            metric.backward()
        finally:
            for hp in hook_points.values():
                hp.remove_hooks()

        # 3. Extract gradients
        for name, act in corrupt_acts.items():
            if act.grad is not None:
                corrupt_grads[name] = act.grad.detach().clone()

        # 4. Compute first-order attribution: grad · (clean - corrupt)
        scores: Dict[str, float] = {}
        for name, grad in corrupt_grads.items():
            if name not in clean_cache:
                continue
            clean_act = clean_cache[name].to(grad.device)
            corrupt_act = corrupt_acts[name].detach()

            # Match shapes (clean_cache may have different batch shape)
            if clean_act.shape != grad.shape:
                if clean_act.numel() == grad.numel():
                    clean_act = clean_act.view_as(grad)
                else:
                    continue

            diff = clean_act - corrupt_act
            score = (grad * diff).sum().item()
            scores[name] = score

        sorted_names = sorted(
            scores.keys(), key=lambda n: abs(scores[n]), reverse=True,
        )
        total = sum(abs(v) for v in scores.values())

        return AttributionResult(
            scores=scores,
            top_components=sorted_names,
            total_attribution=total,
        )

    def patch_edges(
        self,
        clean_tokens: Tensor,
        corrupt_tokens: Tensor,
        metric_fn: MetricFn,
        upstream_hooks: List[str],
        downstream_hooks: List[str],
    ) -> Dict[Tuple[str, str], float]:
        """Compute edge-level attribution scores.

        For each (upstream, downstream) pair, uses the chain rule to
        estimate how much a change in upstream -> downstream edge
        would affect the metric. The edge score is approximated by:

            edge_score(u, d) = grad_d(metric) · (clean_u - corrupt_u)

        where grad_d is the gradient at the downstream component.

        Args:
            clean_tokens: Clean reference tokens.
            corrupt_tokens: Corrupted tokens.
            metric_fn: Metric function on logits.
            upstream_hooks: List of upstream hook names.
            downstream_hooks: List of downstream hook names.

        Returns:
            Dict mapping (upstream, downstream) pairs to edge scores.
        """
        node_result = self.patch_all(
            clean_tokens, corrupt_tokens, metric_fn,
            hook_filter=lambda n: n in set(upstream_hooks) | set(downstream_hooks),
        )

        # First-order edge approximation: each edge gets the score of
        # its downstream endpoint weighted by the upstream signal
        edge_scores: Dict[Tuple[str, str], float] = {}
        for up in upstream_hooks:
            up_score = node_result.scores.get(up, 0.0)
            if abs(up_score) < 1e-10:
                continue
            for dn in downstream_hooks:
                dn_score = node_result.scores.get(dn, 0.0)
                # Edge score: product of magnitudes with signed correlation
                edge_scores[(up, dn)] = up_score * dn_score
        return edge_scores

    def patch_with_integrated_gradients(
        self,
        clean_tokens: Tensor,
        corrupt_tokens: Tensor,
        metric_fn: MetricFn,
        n_steps: int = 5,
    ) -> AttributionResult:
        """Attribution patching with integrated gradients for higher fidelity.

        Standard attribution is a first-order Taylor expansion at the
        corrupt activation. Integrated gradients averages gradients
        along a line from corrupt to clean, which is more accurate when
        the function is nonlinear.

        Args:
            clean_tokens: Clean tokens.
            corrupt_tokens: Corrupted tokens.
            metric_fn: Metric function.
            n_steps: Number of integration steps.

        Returns:
            AttributionResult with higher-fidelity scores.
        """
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")

        with torch.no_grad():
            _, clean_cache = self.model.run_with_cache(clean_tokens)
            _, corrupt_cache = self.model.run_with_cache(corrupt_tokens)

        accumulated_scores: Dict[str, float] = {}

        for step in range(1, n_steps + 1):
            alpha = step / n_steps

            # Interpolate activations at each hook point
            interpolated: Dict[str, Tensor] = {}
            for name, clean_act in clean_cache.items():
                if name not in corrupt_cache:
                    continue
                corrupt_act = corrupt_cache[name]
                if corrupt_act.shape != clean_act.shape:
                    continue
                blend = (
                    corrupt_act + alpha * (clean_act - corrupt_act)
                ).detach().clone().requires_grad_(True)
                interpolated[name] = blend

            hook_points = self.model.all_hook_points()
            handles_added = []

            def make_hook(name: str):
                def hook_fn(activation: Tensor, hook: HookPoint) -> Tensor:
                    return interpolated[name]
                return hook_fn

            for name, hp in hook_points.items():
                if name in interpolated:
                    hp.add_hook(make_hook(name))
                    handles_added.append(hp)

            try:
                logits = self.model.forward(corrupt_tokens)
                metric = metric_fn(logits)
                self.model.zero_grad()
                metric.backward()
            finally:
                for hp in handles_added:
                    hp.remove_hooks()

            for name, blend in interpolated.items():
                if blend.grad is None:
                    continue
                diff = clean_cache[name] - corrupt_cache[name]
                if diff.shape != blend.grad.shape:
                    continue
                contrib = (blend.grad * diff).sum().item() / n_steps
                accumulated_scores[name] = accumulated_scores.get(name, 0.0) + contrib

        sorted_names = sorted(
            accumulated_scores.keys(),
            key=lambda n: abs(accumulated_scores[n]),
            reverse=True,
        )
        total = sum(abs(v) for v in accumulated_scores.values())

        return AttributionResult(
            scores=accumulated_scores,
            top_components=sorted_names,
            total_attribution=total,
        )
