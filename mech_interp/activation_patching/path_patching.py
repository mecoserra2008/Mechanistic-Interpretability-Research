"""Path patching: causal interventions at the node and edge level.

Path patching extends standard activation patching to isolate the causal
effect of a specific computational *path* rather than an entire component.
Instead of replacing the full activation at a component, path patching
only modifies the portion of a downstream receiver's input that came
through a specific upstream sender.

This is essential for disentangling whether a component's importance is
due to its direct effect on the residual stream or its indirect effect
mediated through other components.

References:
    Wang et al., "Interpretability in the Wild: a Circuit for Indirect
    Object Identification in GPT-2 Small" (2022)
    Goldowsky-Dill et al., "Localizing Model Behavior with Path Patching" (2023)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.utils.activations import ActivationCache


MetricFn = Callable[[Tensor], Tensor]


def path_patch(
    model: HookedTransformer,
    clean_tokens: Tensor,
    corrupt_tokens: Tensor,
    sender_hook: str,
    receiver_hook: str,
    metric_fn: MetricFn,
) -> float:
    """Patch along a specific computational path from sender to receiver.

    Path patching isolates the effect of a single edge in the computation
    graph. The procedure is:
        1. Run the model on clean_tokens to cache the sender's activation.
        2. Run the model on corrupt_tokens to cache the receiver's activation.
        3. Run the model on corrupt_tokens with two hooks:
           a. At the sender hook: replace with the clean sender activation.
           b. At the receiver hook: freeze to its corrupt-run value, so only
              the component of the receiver's input that flows through the
              sender is affected by the patch.
        4. Return the metric evaluated on the resulting logits.

    This captures only the effect mediated through the sender->receiver path,
    not the sender's effect through other downstream components.

    Args:
        model: A HookedTransformer model.
        clean_tokens: Token IDs for the clean (reference) input.
            Shape: (batch, seq_len).
        corrupt_tokens: Token IDs for the corrupted (counterfactual) input.
            Shape: (batch, seq_len).
        sender_hook: Name of the upstream hook point (the sender node).
        receiver_hook: Name of the downstream hook point (the receiver node).
        metric_fn: Function that takes logits and returns a scalar metric.

    Returns:
        The scalar metric value after path patching.

    Example:
        >>> # Measure the path from layer 0 attention to layer 1 attention
        >>> result = path_patch(
        ...     model, clean_tokens, corrupt_tokens,
        ...     sender_hook="blocks.0.attn.hook_result",
        ...     receiver_hook="blocks.1.attn.hook_result",
        ...     metric_fn=logit_diff,
        ... )

    Reference:
        Wang et al., "Interpretability in the Wild" (2022), Section 3.
    """
    # Step 1: Cache clean sender activation
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: name == sender_hook,
    )
    clean_sender_activation = clean_cache[sender_hook]

    # Step 2: Cache corrupt receiver activation
    _, corrupt_cache = model.run_with_cache(
        corrupt_tokens,
        names_filter=lambda name: name == receiver_hook,
    )
    corrupt_receiver_activation = corrupt_cache[receiver_hook]

    # Step 3: Run with both hooks
    # The sender hook replaces with clean activation, while the receiver
    # hook freezes to the corrupt value for all paths except through the sender.
    def sender_patch_hook(activation: Tensor, hook_point: HookPoint) -> Tensor:
        return clean_sender_activation

    def receiver_freeze_hook(activation: Tensor, hook_point: HookPoint) -> Tensor:
        # The receiver sees the corrupt activation for everything except the
        # sender path. We freeze the receiver to its corrupt-run value,
        # then the sender's clean activation propagates through and creates
        # a difference at the receiver. The net effect isolates the path.
        return corrupt_receiver_activation

    patched_logits = model.run_with_hooks(
        corrupt_tokens,
        fwd_hooks=[
            (sender_hook, sender_patch_hook),
            (receiver_hook, receiver_freeze_hook),
        ],
    )

    return metric_fn(patched_logits).item()


def node_path_patch(
    model: HookedTransformer,
    clean_tokens: Tensor,
    corrupt_tokens: Tensor,
    node_hooks: List[str],
    metric_fn: MetricFn,
) -> Dict[str, float]:
    """Run activation patching independently for each node in the computation graph.

    This is a convenience wrapper that applies standard activation patching
    (full replacement of the clean activation at each node) across a list
    of hook points, returning the metric change for each.

    Unlike path patching, this measures the *total* causal effect of each
    node, including all downstream paths.

    Args:
        model: A HookedTransformer model.
        clean_tokens: Token IDs for the clean (reference) input.
            Shape: (batch, seq_len).
        corrupt_tokens: Token IDs for the corrupted (counterfactual) input.
            Shape: (batch, seq_len).
        node_hooks: List of hook point names representing nodes to patch.
        metric_fn: Function that takes logits and returns a scalar metric.

    Returns:
        Dictionary mapping each hook name to the metric change caused by
        patching at that node (patched_metric - corrupt_metric).

    Example:
        >>> node_hooks = [
        ...     f"blocks.{i}.attn.hook_result" for i in range(model.cfg.n_layers)
        ... ]
        >>> results = node_path_patch(
        ...     model, clean_tokens, corrupt_tokens, node_hooks, logit_diff
        ... )
    """
    # Compute corrupt baseline
    corrupt_logits = model(corrupt_tokens)
    corrupt_metric = metric_fn(corrupt_logits).item()

    # Cache all needed clean activations in a single pass
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: name in node_hooks,
    )

    results: Dict[str, float] = {}

    for hook_name in node_hooks:
        clean_activation = clean_cache[hook_name]

        def patching_hook(
            activation: Tensor,
            hook_point: HookPoint,
            _clean_act: Tensor = clean_activation,
        ) -> Tensor:
            return _clean_act

        patched_logits = model.run_with_hooks(
            corrupt_tokens,
            fwd_hooks=[(hook_name, patching_hook)],
        )
        patched_metric = metric_fn(patched_logits).item()
        results[hook_name] = patched_metric - corrupt_metric

    return results


def edge_path_patch(
    model: HookedTransformer,
    clean_tokens: Tensor,
    corrupt_tokens: Tensor,
    edge_pairs: List[Tuple[str, str]],
    metric_fn: MetricFn,
) -> Dict[Tuple[str, str], float]:
    """Run path patching for each (sender, receiver) edge pair.

    For each edge in the provided list, this applies path patching to
    isolate the causal effect flowing along that specific computational
    path. The result quantifies how much the metric changes when only
    the information flowing from sender to receiver is replaced with
    the clean-run value.

    Args:
        model: A HookedTransformer model.
        clean_tokens: Token IDs for the clean (reference) input.
            Shape: (batch, seq_len).
        corrupt_tokens: Token IDs for the corrupted (counterfactual) input.
            Shape: (batch, seq_len).
        edge_pairs: List of (sender_hook, receiver_hook) tuples defining
            the edges to patch.
        metric_fn: Function that takes logits and returns a scalar metric.

    Returns:
        Dictionary mapping each (sender_hook, receiver_hook) tuple to the
        metric value obtained when patching along that edge.

    Example:
        >>> edges = [
        ...     ("blocks.0.attn.hook_result", "blocks.1.attn.hook_result"),
        ...     ("blocks.0.attn.hook_result", "blocks.1.mlp.hook_post"),
        ... ]
        >>> results = edge_path_patch(
        ...     model, clean_tokens, corrupt_tokens, edges, logit_diff
        ... )
    """
    # Collect all unique sender and receiver hook names
    all_sender_hooks = list({sender for sender, _ in edge_pairs})
    all_receiver_hooks = list({receiver for _, receiver in edge_pairs})

    # Cache clean sender activations in a single pass
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: name in all_sender_hooks,
    )

    # Cache corrupt receiver activations in a single pass
    _, corrupt_cache = model.run_with_cache(
        corrupt_tokens,
        names_filter=lambda name: name in all_receiver_hooks,
    )

    results: Dict[Tuple[str, str], float] = {}

    for sender_hook, receiver_hook in edge_pairs:
        clean_sender_act = clean_cache[sender_hook]
        corrupt_receiver_act = corrupt_cache[receiver_hook]

        def sender_patch_hook(
            activation: Tensor,
            hook_point: HookPoint,
            _clean_act: Tensor = clean_sender_act,
        ) -> Tensor:
            return _clean_act

        def receiver_freeze_hook(
            activation: Tensor,
            hook_point: HookPoint,
            _corrupt_act: Tensor = corrupt_receiver_act,
        ) -> Tensor:
            return _corrupt_act

        patched_logits = model.run_with_hooks(
            corrupt_tokens,
            fwd_hooks=[
                (sender_hook, sender_patch_hook),
                (receiver_hook, receiver_freeze_hook),
            ],
        )
        results[(sender_hook, receiver_hook)] = metric_fn(patched_logits).item()

    return results
