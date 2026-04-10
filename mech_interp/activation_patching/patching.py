"""Core activation patching (interchange intervention).

Activation patching replaces the activation at a specific hook point during
a corrupted forward pass with the corresponding activation from a clean
forward pass. By measuring how much this restoration changes the model output,
we can quantify the causal importance of each component.

This is the most fundamental causal intervention technique in mechanistic
interpretability, sometimes called "interchange intervention" or
"causal mediation analysis."

References:
    Vig et al., "Causal Mediation Analysis for Interpreting Neural NLP" (2020)
    Geiger et al., "Causal Abstractions of Neural Networks" (2021)
    Meng et al., "Locating and Editing Factual Associations in GPT" (2022)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

from mech_interp.models.hooked_transformer import HookedTransformer
from mech_interp.models.hook_points import HookPoint
from mech_interp.utils.activations import ActivationCache


# Type alias for metric functions: take logits and return a scalar
MetricFn = Callable[[Tensor], Tensor]

# Type alias for custom patch functions: take (clean_activation, corrupt_activation)
# and return the patched activation
PatchFn = Callable[[Tensor, Tensor], Tensor]


def activation_patch(
    model: HookedTransformer,
    clean_tokens: Tensor,
    corrupt_tokens: Tensor,
    hook_name: str,
    metric_fn: Optional[MetricFn] = None,
    patch_fn: Optional[PatchFn] = None,
) -> Union[Tensor, float]:
    """Replace activation at hook_name during corrupt run with clean run value.

    This implements the core activation patching (interchange intervention)
    procedure:
        1. Run the model on clean_tokens and cache the activation at hook_name.
        2. Run the model on corrupt_tokens with a forward hook that replaces
           the activation at hook_name with the cached clean activation.
        3. If metric_fn is provided, return the scalar metric evaluated on
           the patched logits. Otherwise, return the patched logits directly.

    The custom patch_fn allows more flexible interventions beyond simple
    replacement (e.g., patching only certain positions or heads).

    Args:
        model: A HookedTransformer model.
        clean_tokens: Token IDs for the clean (reference) input.
            Shape: (batch, seq_len).
        corrupt_tokens: Token IDs for the corrupted (counterfactual) input.
            Shape: (batch, seq_len).
        hook_name: Name of the hook point at which to perform the patch.
            Must match one of model.hook_point_names().
        metric_fn: Optional function that takes logits of shape
            (batch, seq_len, d_vocab) and returns a scalar metric.
            If None, the raw patched logits are returned.
        patch_fn: Optional function that takes (clean_activation,
            corrupt_activation) and returns the patched activation.
            If None, the clean activation fully replaces the corrupt one.

    Returns:
        If metric_fn is provided: a scalar Tensor with the metric value.
        Otherwise: the patched logits Tensor of shape (batch, seq_len, d_vocab).

    Example:
        >>> def logit_diff(logits):
        ...     # Difference in logits between correct and incorrect token
        ...     return (logits[0, -1, correct_tok] - logits[0, -1, incorrect_tok])
        >>> result = activation_patch(
        ...     model, clean_tokens, corrupt_tokens,
        ...     hook_name="blocks.0.attn.hook_result",
        ...     metric_fn=logit_diff,
        ... )
    """
    # Step 1: Run clean forward pass and cache the target activation
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: name == hook_name,
    )
    clean_activation = clean_cache[hook_name]

    # Step 2: Define the patching hook
    def patching_hook(activation: Tensor, hook_point: HookPoint) -> Tensor:
        if patch_fn is not None:
            return patch_fn(clean_activation, activation)
        return clean_activation

    # Step 3: Run corrupt forward pass with the patching hook applied
    patched_logits = model.run_with_hooks(
        corrupt_tokens,
        fwd_hooks=[(hook_name, patching_hook)],
    )

    # Step 4: Apply metric or return raw logits
    if metric_fn is not None:
        return metric_fn(patched_logits)
    return patched_logits


def get_activation_patch_results(
    model: HookedTransformer,
    clean_tokens: Tensor,
    corrupt_tokens: Tensor,
    hook_names: List[str],
    metric_fn: MetricFn,
) -> Dict[str, float]:
    """Run activation patching across all specified hook names.

    For each hook name, this computes the change in metric caused by patching
    the clean activation into the corrupt forward pass at that hook point.
    Results are reported as the metric difference relative to the unpatched
    corrupt baseline.

    Args:
        model: A HookedTransformer model.
        clean_tokens: Token IDs for the clean (reference) input.
            Shape: (batch, seq_len).
        corrupt_tokens: Token IDs for the corrupted (counterfactual) input.
            Shape: (batch, seq_len).
        hook_names: List of hook point names to patch. Each name must match
            one of model.hook_point_names().
        metric_fn: Function that takes logits of shape
            (batch, seq_len, d_vocab) and returns a scalar metric.

    Returns:
        Dictionary mapping hook_name to the metric change (patched - corrupt)
        caused by patching at that hook point. Positive values indicate that
        patching in the clean activation moved the metric toward the clean
        direction.

    Example:
        >>> hook_names = [f"blocks.{i}.attn.hook_result" for i in range(n_layers)]
        >>> results = get_activation_patch_results(
        ...     model, clean_tokens, corrupt_tokens, hook_names, logit_diff
        ... )
        >>> # results["blocks.0.attn.hook_result"] = metric change from patching layer 0 attn
    """
    # Get baseline corrupt metric
    corrupt_logits = model(corrupt_tokens)
    corrupt_metric = metric_fn(corrupt_logits).item()

    # Cache all needed clean activations in a single forward pass
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        names_filter=lambda name: name in hook_names,
    )

    results: Dict[str, float] = {}

    for hook_name in hook_names:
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
