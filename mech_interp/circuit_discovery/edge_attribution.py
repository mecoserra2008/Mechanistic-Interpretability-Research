"""Edge attribution scoring for computation graph edges.

Provides methods for scoring edges by their attribution to the model output.
Both gradient-based and patching-based approaches are supported:

* **Gradient-based attribution** computes the gradient of a scalar metric
  with respect to each intermediate activation, then aggregates by edge to
  quantify how sensitive the output is to each connection.

* **Patching-based attribution** performs activation patching along each
  edge (replacing the upstream component's contribution with its value from
  a corrupt baseline) and measures the resulting metric change.

Key references:
    - Conmy et al., "Towards Automated Circuit Discovery for Mechanistic
      Interpretability" (2023) - https://arxiv.org/abs/2304.14997
    - Syed et al., "Attribution Patching" (2023)
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Set, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.utils.activations import ActivationCache

logger = logging.getLogger(__name__)

# Type alias for metric functions: logits -> scalar
MetricFn = Callable[[Tensor], Tensor]


class EdgeAttribution:
    """Score edges by their attribution to the model output.

    This class provides two complementary methods for scoring every edge
    in the model's computation graph:

    * :meth:`score_edges_gradient` -- fast, approximate, gradient-based.
    * :meth:`score_edges_patching` -- slower, exact, patching-based.

    Both methods return a dictionary mapping ``(src_hook, dst_hook)`` edge
    tuples to scalar attribution scores.

    Example::

        attr = EdgeAttribution()
        grad_scores = attr.score_edges_gradient(model, tokens, metric_fn)
        patch_scores = attr.score_edges_patching(
            model, clean_tokens, corrupt_tokens, metric_fn
        )
    """

    # ------------------------------------------------------------------
    # Gradient-based attribution
    # ------------------------------------------------------------------

    def score_edges_gradient(
        self,
        model: HookedTransformer,
        tokens: Tensor,
        metric_fn: MetricFn,
    ) -> Dict[Tuple[str, str], float]:
        """Score edges using gradient-based attribution.

        The procedure:
            1. Run a forward pass caching all intermediate activations while
               retaining the computation graph (``requires_grad``).
            2. Compute the scalar metric on the output logits.
            3. Back-propagate to obtain the gradient of the metric with
               respect to every cached activation.
            4. For each edge ``(src, dst)``, the attribution score is the
               L2 norm of the element-wise product of the source activation
               and the gradient at the destination (an approximation of how
               much the source's contribution through this edge affects the
               metric).

        Args:
            model: A :class:`HookedTransformer` instance.
            tokens: Input token IDs of shape ``(batch, seq_len)``.
            metric_fn: Callable that takes logits of shape
                ``(batch, seq_len, d_vocab)`` and returns a **differentiable**
                scalar metric tensor.

        Returns:
            Dictionary mapping ``(src_hook_name, dst_hook_name)`` tuples
            to scalar attribution scores (higher = more important).
        """
        # Collect activations that track gradients
        activation_store: Dict[str, Tensor] = {}

        def make_grad_cache_hook(hook_name: str):
            """Return a forward hook that stores the activation with grad."""
            def hook_fn(activation: Tensor, hook_point: HookPoint) -> None:
                # Keep the tensor in the graph so we can differentiate later
                activation.requires_grad_(True)
                activation.retain_grad()
                activation_store[hook_name] = activation
            return hook_fn

        hook_names = model.hook_point_names()
        fwd_hooks = [(name, make_grad_cache_hook(name)) for name in hook_names]

        # Forward pass (with grad tracking)
        logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
        metric = metric_fn(logits)

        # Backward pass
        metric.backward()

        # Build the adjacency structure from the model's architecture
        adjacency = self._get_model_adjacency(model)

        # Score each edge
        edge_scores: Dict[Tuple[str, str], float] = {}
        for src, dst in adjacency:
            src_act = activation_store.get(src)
            dst_act = activation_store.get(dst)

            if src_act is None or dst_act is None:
                continue
            if dst_act.grad is None:
                continue

            # Attribution: ||src_act * grad_dst||_2  (summed over all dims)
            # This approximates how the source's value, flowing through this
            # edge, contributes to the metric change at the destination.
            try:
                # Broadcast-safe element-wise product; flatten and take norm
                attribution = (src_act.detach() * dst_act.grad.detach()).float()
                score = attribution.norm().item()
            except RuntimeError:
                # Shape mismatch (different activation shapes) -- fall back
                # to product of individual norms as a looser approximation.
                score = (
                    src_act.detach().float().norm().item()
                    * dst_act.grad.detach().float().norm().item()
                )

            edge_scores[(src, dst)] = score

        logger.info("Scored %d edges via gradient attribution", len(edge_scores))
        return edge_scores

    # ------------------------------------------------------------------
    # Patching-based attribution
    # ------------------------------------------------------------------

    def score_edges_patching(
        self,
        model: HookedTransformer,
        clean_tokens: Tensor,
        corrupt_tokens: Tensor,
        metric_fn: MetricFn,
    ) -> Dict[Tuple[str, str], float]:
        """Score edges using activation patching.

        For each edge ``(src, dst)`` the upstream component's activation at
        *src* is replaced with the corresponding corrupt-run activation,
        and the metric change is recorded. Larger changes indicate more
        important edges.

        This is equivalent to a one-at-a-time ablation study over edges.

        Args:
            model: A :class:`HookedTransformer` instance.
            clean_tokens: Token IDs for the clean (reference) input.
                Shape ``(batch, seq_len)``.
            corrupt_tokens: Token IDs for the corrupt (baseline) input.
                Shape ``(batch, seq_len)``.
            metric_fn: Callable that takes logits and returns a scalar
                metric.

        Returns:
            Dictionary mapping ``(src_hook_name, dst_hook_name)`` tuples
            to absolute metric-change scores (higher = more important).
        """
        # Cache activations
        with torch.no_grad():
            clean_logits, clean_cache = model.run_with_cache(clean_tokens)
            _corrupt_logits, corrupt_cache = model.run_with_cache(corrupt_tokens)

        clean_metric = metric_fn(clean_logits).item()

        # Build adjacency list
        adjacency = self._get_model_adjacency(model)

        edge_scores: Dict[Tuple[str, str], float] = {}

        for src, dst in adjacency:
            if src not in corrupt_cache:
                continue

            corrupt_activation = corrupt_cache[src]

            # Create a hook that patches the src node with its corrupt value
            def make_patch_hook(cached_corrupt: Tensor):
                def hook_fn(activation: Tensor, hook_point: HookPoint) -> Tensor:
                    return cached_corrupt
                return hook_fn

            # Run the model with only this one edge "corrupted"
            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    clean_tokens,
                    fwd_hooks=[(src, make_patch_hook(corrupt_activation))],
                )

            patched_metric = metric_fn(patched_logits).item()
            edge_scores[(src, dst)] = abs(clean_metric - patched_metric)

        logger.info("Scored %d edges via activation patching", len(edge_scores))
        return edge_scores

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_model_adjacency(
        model: HookedTransformer,
    ) -> List[Tuple[str, str]]:
        """Derive the edge list from the model architecture.

        Follows the same connectivity conventions as
        :meth:`ACDCCircuitFinder._build_computation_graph`.

        Args:
            model: A :class:`HookedTransformer` instance.

        Returns:
            List of ``(src, dst)`` edge tuples.
        """
        n_layers = model.cfg.n_layers
        edges: List[Tuple[str, str]] = []

        # Embedding -> first residual stream
        edges.append(("hook_embed", "blocks.0.hook_resid_pre"))
        edges.append(("hook_pos_embed", "blocks.0.hook_resid_pre"))

        for layer in range(n_layers):
            p = f"blocks.{layer}"

            # resid_pre -> Q, K, V
            edges.append((f"{p}.hook_resid_pre", f"{p}.attn.hook_q"))
            edges.append((f"{p}.hook_resid_pre", f"{p}.attn.hook_k"))
            edges.append((f"{p}.hook_resid_pre", f"{p}.attn.hook_v"))

            # Q, K -> attn_scores -> pattern
            edges.append((f"{p}.attn.hook_q", f"{p}.attn.hook_attn_scores"))
            edges.append((f"{p}.attn.hook_k", f"{p}.attn.hook_attn_scores"))
            edges.append((f"{p}.attn.hook_attn_scores", f"{p}.attn.hook_pattern"))

            # pattern + V -> result
            edges.append((f"{p}.attn.hook_pattern", f"{p}.attn.hook_result"))
            edges.append((f"{p}.attn.hook_v", f"{p}.attn.hook_result"))

            # attention result + skip -> resid_mid
            edges.append((f"{p}.attn.hook_result", f"{p}.hook_resid_mid"))
            edges.append((f"{p}.hook_resid_pre", f"{p}.hook_resid_mid"))

            # MLP path
            if not model.cfg.attn_only:
                edges.append((f"{p}.hook_resid_mid", f"{p}.mlp.hook_pre"))
                edges.append((f"{p}.mlp.hook_pre", f"{p}.mlp.hook_post"))
                edges.append((f"{p}.mlp.hook_post", f"{p}.hook_resid_post"))
                edges.append((f"{p}.hook_resid_mid", f"{p}.hook_resid_post"))
            else:
                edges.append((f"{p}.hook_resid_mid", f"{p}.hook_resid_post"))

            # Connect to next layer
            if layer < n_layers - 1:
                edges.append((
                    f"{p}.hook_resid_post",
                    f"blocks.{layer + 1}.hook_resid_pre",
                ))

        return edges
